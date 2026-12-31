import { useEffect, useRef } from "react";

type Props = {
  phase: "idle" | "listening" | "speaking" | "thinking";
  alarm: boolean;
  sample: string;
};

const tau = Math.PI * 2;
const { sin, cos } = Math;

export default function SentraCore(props: Props) {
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
      if (!reduce.matches && last && now-last < 32) {
        frame = requestAnimationFrame(draw);
        return;
      }
      const dt = last ? Math.min(.05, (now - last) / 1000) : 0;
      last = now;
      const { phase, alarm, sample } = state.current;
      const target = { idle: 0, thinking: .55, listening: .8, speaking: 1 }[phase];
      intensity += (target - intensity) * dt * 6;
      t += dt * (.65 + intensity * 1.45 + Number(alarm) * .55);
      x += (dx - x) * dt * 5;
      y += (dy - y) * dt * 5;
      pulse.current = Math.max(0, pulse.current - dt * .7);
      c.setTransform(2, 0, 0, 2, 600, 350);
      c.clearRect(-300, -175, 600, 350);
      const colors = alarm ? ["#ef8e20","#e23d3d","#cb205b"]
        : phase === "listening" ? ["#00a477","#008eab","#2583df"]
        : phase === "speaking" ? ["#008fce","#7654e8","#dc3b9d"]
        : phase === "thinking" ? ["#ce7810","#168cee","#7753dc"]
        : sample ? ["#00a68a","#1278d9","#7057d9"] : ["#6989a4","#49779f","#6685aa"];
      const ink = c.createLinearGradient(-115, -65, 110, 75);
      colors.forEach((color, i) => ink.addColorStop(i / 2, color));
      c.strokeStyle = c.fillStyle = ink;
      c.lineWidth = 1;
      // Data paths converge towards the core on both sides.
      for (let j = -4; j <= 4; j++) {
        const pathY = (u:number) => j * (4+Math.abs(u)*.058) + sin(u/38+t+j*.45)*(7+intensity*14);
        c.globalAlpha = .21;
        c.beginPath();
        for (let u = -300; u <= 300; u += 4) c.lineTo(u,pathY(u));
        c.stroke();
        if (sample || phase!=="idle") {
          const offset = 300 - ((t*125 + (j+4)*79)%220);
          c.globalAlpha=.85;
          for (const u of [-offset,offset]) {
            c.beginPath();
            c.arc(u,pathY(u),1.8+pulse.current,0,tau);
            c.fill();
          }
        }
      }
      c.translate(x * 23, y * 18);
      // Clock ticks and opposing scan arcs around the voice control.
      c.save();
      c.rotate(t*.24);
      for (let i=0; i<96; i++) {
        c.rotate(tau/96);
        c.globalAlpha = i%8 ? .28 : .85;
        c.fillRect(0, 157, 1.4, i%8 ? 3 : 8);
      }
      c.rotate(-t*(1.3+intensity));
      for (const start of [0, Math.PI]) {
        c.beginPath();
        c.globalAlpha = .88;
        c.lineWidth = 2.5;
        c.arc(0,0,148,start,start+.48+intensity*.75);
        c.stroke();
      }
      c.restore();
      // Three folded ribbons. Each strand shares the same phase along its closed loop.
      for (let layer = 0; layer < 3; layer++) {
        c.save();
        c.rotate(layer * tau / 3 + t * (phase === "thinking" ? .75 : .13));
        for (let j = 1; j < 42; j+=2) {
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
      // Project a rotating mesh. Front-facing nodes carry the light pulses.
      const radius = 124+4*sin(t*2)+pulse.current*9;
      c.save();
      c.rotate(-.32+x*.45);
      for(let ring=1;ring<16;ring++){
        const latitude = Math.PI*ring/16;
        const width = radius*sin(latitude);
        const height = radius*cos(latitude);
        c.beginPath();
        c.ellipse(0,height*.96,width,width*.23,0,0,tau);
        c.globalAlpha=.14;
        c.lineWidth=.8;
        c.stroke();
        for(let n=0;n<24;n++){
          const a=t*.58+tau*n/24+ring*.11;
          const z=sin(a);
          const hot=Math.max(0,cos(a*3+latitude*5-t*5))**12;
          c.globalAlpha=(.44+.27*z+.28*hot);
          c.beginPath();
          c.arc(width*cos(a),height*.96+width*z*.23,1.25+.42*z+hot*1.55,0,tau);
          c.fill();
        }
      }
      c.restore();
      if (pulse.current && !reduce.matches) {
        c.lineWidth = 3;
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
