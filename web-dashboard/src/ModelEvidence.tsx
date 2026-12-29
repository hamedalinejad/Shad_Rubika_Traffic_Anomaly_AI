import "./ModelEvidence.css";

export const modelNames:Record<string,string> = {
  lightgbm:"LightGBM", catboost:"CatBoost", toto:"Toto", chronos:"Chronos",
};
export const modelKeys = Object.keys(modelNames);
export const modelColors:Record<string,string> = {
  lightgbm:"#07849e", catboost:"#c47400", toto:"#ce387c", chronos:"#128245",
};
export const classes:Record<string,[string,string]> = {
  NORMAL:["عادی","#087754"], EXPECTED_TREND:["روند هفتگی مورد انتظار","#0277b5"],
  WATCH:["نیازمند بررسی","#a26a00"], UNEXPECTED_CHANGE:["تغییر غیرمنتظره","#c25208"],
  ABNORMAL_INCREASE:["افزایش غیرعادی","#cf234c"], ABNORMAL_DROP:["افت غیرعادی","#7c3aed"],
  DATA_GAP:["وقفهٔ داده","#64748b"], REFERENCE_UNCERTAIN:["مرجع نامطمئن","#a26a00"],
};
export const guards:Record<string,string> = {
  NORMAL:"عادی", EXPECTED_TREND:"روند هفتگی", RECOVERY:"بازگشت", SUSPECTED_SHOCK:"شوک مشکوک",
  POSSIBLE_INCIDENT:"احتمال اختلال", DATA_GAP:"وقفهٔ داده", SUSTAINED_CHANGE:"تغییر پایدار",
  REFERENCE_UNCERTAIN:"مرجع نامطمئن",
};
export type Guard = {guard_state:string; guard_age_slots:number; weekly_confidence:number; weekly_source?:string; reference_source?:string};
export type ModelBand = {
  mid:number; normal?:number; lower?:number; upper?:number; side?:number; n?:number; pending?:boolean; published?:boolean;
  classification?:string; returned?:boolean; anomaly_reason?:string; origin_context?:Guard;
};
export type Scores = Record<string,{n:number; wape?:number|null; coverage?:number|null;
  forecast_n?:number; forecast_wape?:number|null;
  persistence_comparison?:{n:number; model_wape:number; naive_wape:number; improvement_pct:number|null}}>;
export type SeriesSelection = Record<string,boolean>;
export const selectModels = (id:string) => Object.fromEntries(modelKeys.map(k=>[k,id==="all" || k===id]));

const reasons:Record<string,string> = {
  eligible:"مجاز", deferred:"در صف تأیید", guard:"محافظ فعال", impulse:"تغییر سریع", model_exit:"خروج مدل",
  syncing:"همگام‌سازی تاریخچه", no_forecast:"فاقد پیش‌بینی یک‌گام", failed:"خطای یادگیری",
  learned:"یادگیری ثبت شد", excluded:"کنار گذاشته شد",
  archive_unavailable:"در انتظار بازیابی آرشیو", missing_evidence:"فاقد مدرک صدور",
  uncertain_reference:"مرجع نامطمئن",
};
const pc = (v?:number|null) => v == null || !Number.isFinite(v) ? "—" : `${v.toFixed(2)}%`;

type Props = {
  bands?:Record<string,ModelBand>; value?:number|null; scores?:Scores; format:(v:number)=>string;
  unavailable?:string[]; stale?:boolean; eligibility?:Record<string,string>; errors?:Record<string,string>;
  selection?:SeriesSelection; onSelect?:(selection:SeriesSelection)=>void;
  onFocus?:(key:string)=>void; active?:string; title:string;
};

/** Every row belongs to one family. Missing evidence is never a normal result. */
export function ModelEvidence({bands,value,scores,format,unavailable,stale,eligibility,errors,
  selection,onSelect,onFocus,active,title}:Props) {
  const metric = (v?:number) => v == null ? "—" : format(v);
  const compare = Object.values(scores??{}).some(s=>s.persistence_comparison);
  return <section className="model-evidence" dir="rtl" aria-label={title}>
    <div className="model-tools">
      <strong>{title}</strong>
      {value!=null && <span>واقعی <bdi dir="ltr">{format(value)}</bdi></span>}
      {stale && <strong role="status">داده به‌روز نیست</strong>}
      {onSelect && <>
        <button type="button" onClick={()=>onSelect(selectModels("all"))}>همهٔ باندها</button>
        <button type="button" onClick={()=>onSelect({})}>پنهان کردن باندها</button>
      </>}
    </div>
    <div className="model-scroll"><table>
      <thead><tr><th>مدل</th><th>وضعیت رخداد</th><th>پیش‌بینی</th><th>خطای نقطه</th>
        <th>پایین</th><th>مرجع عادی</th><th>بالا</th>
        <th title="تعداد خطاهای معتبر در زمان صدور؛ کمتر از ۳۶۰ نمونه یعنی کالیبراسیون اولیه">کالیبراسیون</th>
        <th>محافظ هنگام صدور</th><th>اعتبار هفتگی</th>
        {scores && <><th>پیش‌بینی معتبر</th><th>WAPE پیش‌بینی</th><th>نمونهٔ باند</th><th>پوشش باند</th></>}
        {compare && <th>مقایسه با آخرین مقدار</th>}
        {eligibility && <th>River · نمونهٔ آخر</th>}
      </tr></thead>
      <tbody>{modelKeys.map(k=>{
        const b=bands?.[k], info=b?.origin_context, score=scores?.[k];
        const benchmark=score?.persistence_comparison;
        const category=classes[b?.classification??""];
        const error=errors?.[k];
        const valid=b?.lower!=null && b.upper!=null && (b.side!=null || b.pending);
        const label=unavailable?.includes(k) ? "خطای آرشیو" :
          b?.anomaly_reason==="legacy_reference" ? "مرجع قدیمی منقضی" :
          b?.pending && valid ? "منتظر مقدار واقعی" :
          b?.returned ? "بازگشت" : category?.[0] ?? (valid ? (b.side===0?"داخل باند":b.side===1?"بالای باند":"پایین باند") :
          b ? "بدون باند معتبر" : "بدون پیش‌بینی ثبت‌شده");
        return <tr key={k} data-active={active===k}>
          <th scope="row"><div>
            {onSelect && <input type="checkbox" aria-label={`باند رخداد ${modelNames[k]}`}
              checked={!!selection?.[k]} onChange={e=>onSelect({...selection,[k]:e.target.checked})}/>}
            <i style={{background:modelColors[k]}}/>
            {onFocus ? <button type="button" aria-pressed={active===k} title="تمرکز روی این مدل"
              onClick={()=>onFocus(k)}>{modelNames[k]}</button> : <bdi>{modelNames[k]}</bdi>}
          </div></th>
          <td style={{color:stale?undefined:category?.[1]}}>{label}
            {error && <details className="model-error"><summary>بررسی وضعیت مدل</summary><bdi>{error}</bdi></details>}
          </td>
          <td dir="ltr">{metric(b?.mid)}</td>
          <td dir="ltr">{b && value!=null && value>0 ? pc(100*(b.mid-value)/value) : "—"}</td>
          <td dir="ltr">{metric(valid?b.lower:undefined)}</td>
          <td dir="ltr">{metric(valid?b.normal??b.mid:undefined)}</td>
          <td dir="ltr">{metric(valid?b.upper:undefined)}</td>
          <td>{valid && b.n!=null ? `${b.n<360?"اولیه · ":""}${b.n}` : "—"}</td>
          <td>{info?.guard_state ? `${guards[info.guard_state]??info.guard_state}${info.guard_age_slots?` · ${info.guard_age_slots*2} دقیقه`:""}` : "—"}</td>
          <td dir="ltr">{info?.weekly_confidence==null?"—":pc(info.weekly_confidence*100)}</td>
          {scores && <><td>{score?.forecast_n??"—"}</td><td dir="ltr">{pc(score?.forecast_wape)}</td>
            <td>{score?.n??0}</td>
            <td dir="ltr">{pc(score?.coverage==null?null:score.coverage*100)}</td></>}
          {compare && <td>{benchmark ? <details>
            <summary>{benchmark.improvement_pct==null ? "خطای مبنا صفر است" :
              benchmark.improvement_pct===0 ? "برابر" :
              `${pc(Math.abs(benchmark.improvement_pct))} خطای ${benchmark.improvement_pct>0?"کمتر":"بیشتر"}`}</summary>
            {benchmark.n} زمان مشترک · WAPE مدل {pc(benchmark.model_wape)} · مبنا {pc(benchmark.naive_wape)}
          </details> : "—"}</td>}
          {eligibility && <td>{reasons[eligibility[k]]??"—"}</td>}
        </tr>;
      })}</tbody>
    </table></div>
  </section>;
}
