import { useEffect, useRef } from "react";

type Props = {
  phase: "idle" | "listening" | "speaking" | "thinking";
  alarm: boolean;
  sample: string;
};

const tau = Math.PI * 2;
const { sin, cos } = Math;

export default function SynapseCore(props: Props) {
  const ref = useRef<HTMLCanvasElement>(null);
  const state = useRef(props);
  const pulse = useRef(0);
  const redraw = useRef(() => {});
  const { phase, alarm, sample } = props;
  useEffect(() => {
    if (sample && sample !== state.current.sample) pulse.current = 1;
    state.current = { phase, alarm, sample };
    redraw.current();
  }, [phase, alarm, sample]);

  useEffect(() => {
    const canvas = ref.current;
    const c = canvas?.getContext("2d");
    if (!canvas || !c) return;
    const reduce = matchMedia("(prefers-reduced-motion: reduce)");
    let frame = 0, last = 0, t = 0, intensity = 0;
    let x = 0, y = 0, dx = 0, dy = 0;
    const aim = (e: PointerEvent) => {
      const box = canvas.getBoundingClientRect();
      dx = (e.clientX - box.left) / box.width - .5;
      dy = (e.clientY - box.top) / box.height - .5;
    };
    const reset = () => { dx = dy = 0; };
    const draw = (now: number) => {
      const dt = last ? Math.min(.05, (now - last) / 1000) : 0;
      last = now;
      const { phase, alarm } = state.current;
      const target = { idle: 0, thinking: .55, listening: .8, speaking: 1 }[phase];
      intensity += (target - intensity) * dt * 6;
      t += dt * (.65 + intensity * 1.45 + Number(alarm) * .55);
      x += (dx - x) * dt * 5;
      y += (dy - y) * dt * 5;
      pulse.current = Math.max(0, pulse.current - dt * .7);
      c.setTransform(2, 0, 0, 2, 600, 350);
      c.clearRect(-300, -175, 600, 350);
      const colors = alarm ? ["#ff8800","#ed234b","#bc197b"]
        : phase === "listening" ? ["#00b699","#0084d7","#134dd8"]
        : phase === "speaking" ? ["#0075ef","#7826ed","#ea34ae"]
        : ["#00bfc4","#2447f4","#9222f4"];
      const ink = c.createLinearGradient(-115, -65, 110, 75);
      colors.forEach((color, i) => ink.addColorStop(i / 2, color));
      c.strokeStyle = c.fillStyle = ink;
      c.lineWidth = 1;
      // Parallel filaments converge at the voice control and fan out to both edges.
      for (let j = -15; j <= 15; j++) {
        c.globalAlpha = .15;
        c.beginPath();
        for (let u = -300; u <= 300; u += 3) {
          const a = u / 52;
          c.lineTo(u, (sin(a + t + j * .08) * (22 + intensity * 15) + j * 2.4) * sin(a * .55));
        }
        c.stroke();
      }
      c.translate(x * 23, y * 18);
      // Three folded ribbons. Each strand shares the same phase along its closed loop.
      for (let layer = 0; layer < 3; layer++) {
        c.save();
        c.rotate(layer * tau / 3 + t * (phase === "thinking" ? .75 : .13));
        for (let j = 0; j < 42; j++) {
          const v = j / 41;
          c.globalAlpha = .19 + .43 * v ** 3;
          c.lineWidth = j === 41 ? 1.6 : .82;
          c.beginPath();
          for (let i = 0; i <= 144; i++) {
            const a = tau * i / 144;
            const w = sin(2 * a + t + v * 2 + layer * .45);
            const r = 62 + 46 * v + 16 * w + 9 * sin(3 * a - t)
              + 5 * sin(t * 2) + intensity * 10 * cos(7 * a + t * 3);
            c.lineTo(r * cos(a) * (1.03 + x * .14), r * sin(a) * (.84 + y * .21) + 13 * w);
          }
          c.closePath();
          c.stroke();
        }
        c.restore();
      }
      for (let i = 0; i < 145; i++) {
        const a = i * 2.4 + t * (.1 + (i % 5) * .06);
        const r = 108 + (i * 37 % 47) + 7 * sin(t + i);
        c.globalAlpha = .48 + .38 * sin(i + t * 2);
        c.beginPath();
        c.arc(r * cos(a), r * sin(a), i % 17 ? 1 : 2.6, 0, tau);
        c.fill();
      }
      if (pulse.current && !reduce.matches) {
        c.globalAlpha = pulse.current;
        c.beginPath();
        c.arc(0, 0, 164 - 122 * pulse.current, 0, tau);
        c.stroke();
      }
      if (!reduce.matches) frame = requestAnimationFrame(draw);
    };
    const sync = () => {
      cancelAnimationFrame(frame);
      last = 0;
      if (!document.hidden) draw(performance.now());
    };
    redraw.current = sync;
    canvas.addEventListener("pointermove", aim);
    canvas.addEventListener("pointerleave", reset);
    document.addEventListener("visibilitychange", sync);
    reduce.addEventListener("change", sync);
    sync();
    return () => {
      cancelAnimationFrame(frame);
      canvas.removeEventListener("pointermove", aim);
      canvas.removeEventListener("pointerleave", reset);
      document.removeEventListener("visibilitychange", sync);
      reduce.removeEventListener("change", sync);
    };
  }, []);
  return <canvas aria-hidden="true" ref={ref} width={1200} height={700} />;
}
