"""Independent CPU quantile heads. One frozen encoder per family, one head per signal."""
from pathlib import Path
import torch

H = 10
CONTEXT = 768
LEVELS = (.1, .25, .5, .75, .9)
REPOS = {'toto': 'Datadog/Toto-2.0-22m', 'chronos': 'amazon/chronos-3-mini'}


class Family:
    def __init__(self, name, directory):
        self.name = name
        folder = str(Path(directory) / REPOS[name])
        if name == 'toto':
            from toto2 import Toto2Model
            m = Toto2Model.from_pretrained(folder)
            self.head = m.output_head
            self.levels = m.output_head.knots
        else:
            from chronos.chronos3 import Chronos3Model
            m = Chronos3Model.from_pretrained(folder, local_files_only=True, dtype=torch.float32)
            self.head = m.output_patch_embedding
            self.levels = m.quantiles.tolist()
        self.model = m.float().eval().requires_grad_(False)
        self.head.requires_grad_(True)
        self.base = self.snapshot()

    def snapshot(self):
        return {k: v.detach().clone() for k, v in self.head.state_dict().items()}

    def predict(self, x, *, signed=False):
        # x [batch, time]. Each sample has its own attention group.
        if self.name == 'toto':
            t = x[:, None, :]
            inputs = dict(target=t.nan_to_num(), target_mask=t.isfinite(),
                          series_ids=torch.zeros_like(t[..., 0], dtype=torch.long))
            # Pinned toto-2 2.0.0 wraps forecast in no_grad. Only the head
            # requires gradients. Use its original single-patch computation.
            q = self.model.forecast.__wrapped__(self.model, inputs, horizon=H,
                                                has_missing_values=bool(t.isnan().any()))[:, :, 0].transpose(0, 1)
        else:
            q = self.model(context=x, num_output_patches=1).quantile_preds[..., :H]
        levels = torch.tensor(self.levels)
        # Linear interpolation for Toto's 25th and 75th percentiles.
        out = []
        for p in LEVELS:
            j = min(len(levels)-1, max(1, int(torch.searchsorted(levels, p))))
            w = ((p-levels[j-1]) / (levels[j]-levels[j-1])).clamp(0, 1)
            out.append(torch.lerp(q[:, j-1], q[:, j], w))
        result = torch.stack(out, 1).sort(1).values
        if not signed:
            result = result.clamp_min(0)
        if not torch.isfinite(result).all():
            raise ValueError('Nonfinite model output')
        return result

    def _losses(self, windows, *, fitting=False, protected=None):
        x, y = windows[:, :CONTEXT], windows[:, None, CONTEXT:]
        predictions = self.predict(x)
        # Balance low and high volume hours using the local level known at origin.
        scale = x[:, -30:].nanmedian(dim=1).values.clamp_min(1)
        measured = torch.isfinite(y)
        err = torch.where(measured, y - predictions, 0.) / scale[:,None,None]
        if fitting:
            # Per-target multipliers are computed at the fit partition cutoff.
            if protected is not None:
                weights = protected[:, None, :]
                if weights.dtype == torch.bool:
                    weights = torch.where(weights, .02, 1.)
                err = err * weights
        levels = torch.tensor(LEVELS)[None, :, None]
        quantile = torch.maximum(levels*err, (levels-1)*err).mean(dim=1)
        # Keep all ten horizons and give the operational two-minute horizon
        # more weight in both fitting and model selection.
        count = measured[:, 0].sum(dim=1).clamp_min(1)
        mean_loss = quantile.sum(dim=1)/count
        first = measured[:, 0, 0]
        loss = torch.where(first, .65*mean_loss + .35*quantile[:, 0], mean_loss)
        return loss, err[first, 2, 0].abs()

    @torch.no_grad()
    def _quality(self, valid):
        # Keep peak CPU memory bounded when the validation window grows.
        parts = [self._losses(batch) for batch in valid.split(4)]
        loss, one_step = (torch.cat(values) for values in zip(*parts))
        return float(loss.mean()), float(one_step.mean()) if one_step.numel() else None

    def train_head(self, windows, reserve, protected=None, *, fresh=None):
        train, valid = windows[:-reserve], windows[-reserve:]
        previous = self.snapshot()
        # Inner chronological block for early stopping. The newest reserve
        # is used only to choose between frozen candidates after fitting.
        stop_n = min(16, max(2,len(train)//6))
        fit, stop = train[:-stop_n], train[-stop_n:]
        if fresh is not None:
            # Keep the entire reserve out of fitting even if only its tail is new.
            valid = valid[-fresh:]
            keep = fit[:, CONTEXT:].isfinite().any(1)
            if protected is not None:
                protected = protected[:len(fit)][keep]
            fit = fit[keep]
            stop = stop[stop[:, CONTEXT:].isfinite().any(1)]
            valid = valid[valid[:, CONTEXT:].isfinite().any(1)]
            if len(fit) < 4 or len(stop) < 2 or len(valid) < 8:
                raise ValueError("Insufficient measured targets for chronological selection")
        start_loss = self._quality(stop)[0]
        self.head.load_state_dict(self.base)
        if start_loss <= self._quality(stop)[0]:
            self.head.load_state_dict(previous)
        opt = torch.optim.AdamW(self.head.parameters(), lr=1e-5, weight_decay=0)
        best, best_loss, best_epoch = None, float("inf"), 0
        for epoch in range(3):
            for group in opt.param_groups:
                group['lr'] = 1e-5 * (.5 ** epoch)
            for j,batch in enumerate(fit.split(4)):
                opt.zero_grad(set_to_none=True)
                loss, _ = self._losses(batch, fitting=True, protected=None if protected is None else protected[4*j:4*j+len(batch)])
                loss.mean().backward()
                torch.nn.utils.clip_grad_norm_(self.head.parameters(), 1., error_if_nonfinite=True)
                opt.step()
            current = self._quality(stop)[0]
            if current >= best_loss:
                break
            best, best_loss, best_epoch = self.snapshot(), current, epoch+1
        if best is None:
            raise ValueError("Nonfinite head calibration loss")
        candidates = {"previous": previous, "base": self.base, "trained": best}
        scores = {}
        for key, state in candidates.items():
            self.head.load_state_dict(state)
            scores[key] = self._quality(valid)
        old = scores["previous"]
        # Sparse WAN windows may have no measured first step. Require a
        # larger aggregate gain and audit how much first-step evidence exists.
        margin = .02 if fresh is not None else .005
        accepted = [k for k,pair in scores.items()
                    if pair[0]<(1-margin)*old[0] and (old[1] is None or pair[1]<=1.01*old[1])]
        chosen = min(accepted,key=lambda k:scores[k][0]) if accepted else "previous"
        self.head.load_state_dict(candidates[chosen])
        return dict(selected=chosen, candidate_loss=scores["trained"][0], previous_loss=old[0],
                    base_loss=scores["base"][0], one_step_error={k:v[1] for k,v in scores.items()},
                    train_windows=len(fit), validation_windows=len(valid),
                     early_stop_windows=len(stop), best_epoch=best_epoch, selection_margin=margin,
                     one_step_validation_n=int(valid[:, CONTEXT].isfinite().sum()),
                     train_targets_by_step=fit[:, CONTEXT:].isfinite().sum(0).tolist(),
                     validation_targets_by_step=valid[:, CONTEXT:].isfinite().sum(0).tolist())
