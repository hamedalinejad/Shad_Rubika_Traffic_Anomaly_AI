import { useCallback, useEffect, useId, useRef, useState } from "react";
import {
  Activity, AudioLines, BellRing, Bot, Clock3, Download, Info, MessagesSquare, Mic, Play, Send,
  ShieldCheck, Siren, Sparkles, Square, Trash2, Users, Volume2, VolumeX, WifiOff,
} from "lucide-react";
import type { Snapshot } from "./NetworkMonitor";
import { fetchJson } from "./api/client";
import SentraCore from "./SentraCore";
import { shadSignals } from "./monitoredSeries";
import "./Sentra.css";

type Feed = Snapshot["items"][number];
type Role = "user" | "sentra" | "alert" | "log";
type Entry = { time: number; role: Role; text: string; eventId?: string; kind?: "above" | "below" | "returned" | "missing" | "restored" };

type RecognitionResult = { isFinal: boolean; 0?: { transcript?: string } };
type Recognition = {
  lang: string; interimResults: boolean; continuous: boolean;
  start(): void; abort(): void;
  onresult: ((event: { results: ArrayLike<RecognitionResult> }) => void) | null;
  onerror: ((event: { error: string }) => void) | null;
  onend: (() => void) | null;
};
type Recognizer = new () => Recognition;

const browser = window as Window & { SpeechRecognition?: Recognizer; webkitSpeechRecognition?: Recognizer };
const Recognize = browser.SpeechRecognition ?? browser.webkitSpeechRecognition;
const clock = new Intl.DateTimeFormat("en-GB", {
  timeZone: "Asia/Tehran", hour: "2-digit", minute: "2-digit", second: "2-digit", hourCycle: "h23",
});
const STORAGE_SESSION = "trafficwatch.sentra.session.v1";
const STORAGE_VOICE = "trafficwatch.sentra.voice.v1";
const MAX_ENTRIES = 200;
const MAX_SPEECH_QUEUE = 6;
const GREETING = "سلام، من سنترا هستم. می‌خواهی تغییرات شبکه را مرور کنیم یا آخرین هشدارها را بشنوی؟";
const PROMPTS = ["وضعیت شبکه", "ترافیک", "سشن‌ها", "هشدارهای یک ساعت اخیر", "پیش‌بینی بعدی", "کیفیت داده"];
const STATE_TEXT: Record<string, string> = {
  above: "بالاتر از باند", below: "پایین‌تر از باند", inside: "داخل باند",
  warmup: "در حال آماده‌سازی مرجع", missing: "بدون نمونه", forecast: "پیش‌بینی",
};
const SIDE_TEXT: Record<string, string> = { above: "خروج به بالای باند", below: "خروج به پایین باند" };
const SPEECH_ERRORS: Record<string, string> = {
  "not-allowed": "اجازهٔ دسترسی به میکروفون داده نشد.",
  "service-not-allowed": "دسترسی به سرویس تشخیص گفتار ممکن نیست.",
  "no-speech": "صدایی شنیده نشد؛ دوباره تلاش کنید.",
  "audio-capture": "میکروفونی پیدا نشد.",
  "network": "سرویس تشخیص گفتار مرورگر در دسترس نیست.",
  "language-not-supported": "زبان فارسی برای تشخیص گفتار پشتیبانی نمی‌شود.",
};

const traffic = (f: Feed) => f.semantic ? /traffic|bandwidth/i.test(f.semantic) : f.unit === "bps" ? true : /traffic|bandwidth/i.test(f.graph_name || f.id);
const name = (f: Feed) => f.graph_name || (traffic(f) ? "ترافیک" : "سشن");
const format = (f: Feed, n: number | null | undefined) =>
  n == null ? "—" : traffic(f) ? `${(n / 1e9).toFixed(2)} Gbps` : Math.round(n).toLocaleString("en-US");
const toFa = (n: number) => n.toLocaleString("fa-IR");
const current = (f: Feed) => {
  const p = ["current", "waiting"].includes(f.status) ? f.points.find((pt) => pt.t === f.latest && pt.value != null) : undefined;
  return p;
};

function summary(f: Feed, detail = false) {
  const p = current(f);
  if (!p) return `${name(f)}: نمونهٔ تازه‌ای در دسترس نیست.`;
  const band = detail && p.lo != null && p.hi != null ? ` بازهٔ مرجع از ${format(f, p.lo)} تا ${format(f, p.hi)} است.` : "";
  return `${name(f)} در ${clock.format(p.raw ?? p.t)}: ${format(f, p.value)}، ${STATE_TEXT[p.state] ?? p.state}.${band}`;
}

function change(feed: Feed, step: number) {
  const point = current(feed);
  if (!point || point.value == null) return summary(feed);
  const prev = feed.points.find(p => p.t === point.t - step && !p.step);
  if (!prev?.value) return summary(feed);
  const delta = 100 * (point.value / prev.value - 1);
  const magnitude = Math.abs(delta).toLocaleString("fa-IR", { maximumFractionDigits: 2 });
  const trend = delta === 0 ? "بدون تغییر" : `${Math.abs(delta) < .01 ? "کمتر از ۰٫۰۱" : magnitude}٪ ${delta > 0 ? "افزایش" : "کاهش"}`;
  return `${name(feed)}: ${trend} نسبت به ${clock.format(prev.raw ?? prev.t)} · ${STATE_TEXT[point.state]}`;
}

// Read-only conversational adapter over real monitoring data. No fabricated answers.
function answer(question: string, s: Snapshot | null) {
  const q = question.toLowerCase().replaceAll("ي", "ی").replaceAll("ك", "ک");
  if (/راهنما|کمک|بلدی|چیکار|چه کار/.test(q)) {
    return `این گزارش‌ها را از دادهٔ زندهٔ پایش می‌خوانم:\n${PROMPTS.join("، ")}\nبرای پرسش آزاد هنوز مدل زبانی به من متصل نشده است.`;
  }
  if (!s?.items.length) return "هنوز دادهٔ قابل اتکایی از پایش دریافت نکرده‌ام. اتصال و وضعیت منبع را بررسی می‌کنم؛ چند لحظه بعد دوباره بپرسید.";
  const tr = /ترافیک|پهنای باند|traffic/.test(q);
  const se = /سشن|نشست|session/.test(q);
  const feeds = s.items.filter((f) => tr === se || (traffic(f) ? tr : se));
  if (!feeds.length) return "دادهٔ این سیگنال در پاسخ پایش وجود ندارد.";
  if (/تغییر|روند/.test(q)) return feeds.map(f => change(f, s.step)).join("\n");
  if (/کیفیت|پوشش|دقت|خطا|wape|coverage/.test(q)) {
    return feeds.map((f) => {
      const m = f.metrics;
      const coverage = m.coverage != null ? `${m.coverage.toFixed(1)}٪` : "—";
      const wape = m.wape != null ? `${m.wape.toFixed(1)}٪` : "—";
      return `${name(f)}: پوشش داخل باند ${coverage}، خطای WAPE ${wape}، ${m.outside} اسلات خارج از باند از ${m.scored} نمونهٔ ارزیابی‌شده.`;
    }).join("\n");
  }
  if (/هشدار|رخداد|آلارم|الارم|alarm|alert/.test(q)) {
    return feeds.map((f) => {
      const last = f.events.reduce<Feed["events"][number] | undefined>((a, b) => (!a || a.start < b.start ? b : a), undefined);
      if (!current(f)) return summary(f);
      if (!f.metrics.scored) return `${name(f)}: دادهٔ ارزیابی‌شدهٔ کافی برای گزارش هشدار ندارم.`;
      const tail = last
        ? ` آخرین مورد: ${SIDE_TEXT[last.side]} در ${clock.format(last.start)}${last.end === "open" ? " که هنوز باز است" : last.returned != null ? ` و بازگشت در ${clock.format(last.returned)}` : ""}.`
        : "";
      return `${name(f)}: ${f.events.length} رخداد در بازهٔ یک‌ساعته.${tail}`;
    }).join("\n");
  }
  if (/پیش.?بینی|آینده|forecast/.test(q)) {
    return feeds.map((f) => {
      const p = f.points.find((pt) => pt.state === "forecast" && pt.mid != null && pt.t > s.now);
      return p && current(f)
        ? `${name(f)} برای ${clock.format(p.t)}: ${format(f, p.mid)} (برآورد پایش)`
        : `${name(f)}: پیش‌بینی آینده در دسترس نیست.`;
    }).join("\n");
  }
  if (tr || se || /شبکه|خلاصه|وضعیت|گزارش|status|network/.test(q)) return feeds.map((f) => summary(f, tr || se)).join("\n");
  if (/سلام|درود|hello|سنترا|sentra/.test(q)) return GREETING;
  return "در حالت گزارش‌گیری هستم و برای پرسش آزاد هنوز مدل زبانی به من متصل نشده است. یکی از پرسش‌های پیشنهادی پایین را انتخاب کنید یا مستقیم دربارهٔ ترافیک، سشن‌ها، هشدارها، کیفیت داده و پیش‌بینی بپرسید.";
}

function episodeText(feed: Feed, ev: Feed["events"][number]) {
  const end = ev.end === "open"
    ? "هنوز باز است."
    : ev.returned != null
      ? `بازگشت در ${clock.format(ev.returned)}.`
      : ev.end === "gap" ? "به دلیل وقفه در داده بسته شد." : "عبور به سمت دیگر باند.";
  return `${name(feed)}: ${SIDE_TEXT[ev.side]} در ${clock.format(ev.start)}. ${end} اوج ${format(feed, ev.peak)}.`;
}

function restore(): Entry[] {
  try {
    const saved = JSON.parse(sessionStorage.getItem(STORAGE_SESSION) ?? "[]");
    if (Array.isArray(saved)) {
      return saved.filter((e): e is Entry =>
        Boolean(e) && typeof e.text === "string" && ["user", "sentra", "alert", "log"].includes(e.role) &&
        Number.isFinite(e.time) && Math.abs(e.time) < 8e15,
      ).slice(-MAX_ENTRIES);
    }
  } catch { /* Storage may be disabled. */ }
  return [];
}

function readVoice() {
  try { return localStorage.getItem(STORAGE_VOICE) !== "off"; } catch { return true; }
}

type Spark = { line: string; area: string };
function sparkPaths(samples: Feed["points"]): Spark {
  const values = samples.flatMap((p) => (p.value == null ? [] : [p.value]));
  if (values.length < 2) return { line: "", area: "" };
  const low = Math.min(...values), span = Math.max(...values) - low || 1;
  const n = samples.length;
  let line = "", area = "";
  let run: [number, number][] = [];
  const flush = () => {
    if (run.length > 1) {
      const pts = run.map(([x, y]) => `${x.toFixed(2)} ${y.toFixed(2)}`).join(" L");
      line += ` M${pts}`;
      area += ` M${run[0][0].toFixed(2)} 32 L${pts} L${run[run.length - 1][0].toFixed(2)} 32 Z`;
    }
    run = [];
  };
  samples.forEach((p, i) => {
    if (p.value == null) { flush(); return; }
    run.push([n > 1 ? (100 * i) / (n - 1) : 50, 28 - 24 * ((p.value - low) / span)]);
  });
  flush();
  return { line: line.trim(), area: area.trim() };
}

function StationClock({schedule, offline}: {schedule:{due:number; delay:number} | null; offline:boolean}) {
  const [time, setTime] = useState(Date.now);
  useEffect(() => {
    const id = window.setInterval(() => { if (!document.hidden) setTime(Date.now()); }, 1000);
    return () => window.clearInterval(id);
  }, []);
  const remaining = schedule ? clamp(schedule.due-time,0,schedule.delay) : 0;
  return <>
    <span dir="ltr">TEHRAN · {clock.format(time)}</span>
    <div className="sentra-cycle" dir="rtl">
      <span>{remaining ? `${offline ? "تلاش مجدد" : "بررسی بعدی"} در ${toFa(Math.ceil(remaining/1000))} ثانیه` : "در حال دریافت…"}</span>
      <div aria-hidden="true"><i style={{transform:`scaleX(${schedule ? 1-remaining/schedule.delay : 0})`}}/></div>
    </div>
  </>;
}

function Signal({ feed }: { feed: Feed }) {
  const gradientId = `sentra-g-${useId().replace(/[^a-zA-Z0-9]/g, "")}`;
  const p = current(feed);
  const isTraffic = traffic(feed);
  const accent = isTraffic ? "#0284c7" : "#7c3aed";
  const { line, area } = sparkPaths(feed.points.filter((pt) => pt.state !== "forecast"));
  const warn = Boolean(p && (p.state === "above" || p.state === "below"));
  const hasBand = Boolean(p && p.lo != null && p.hi != null && p.hi > p.lo && p.value != null);
  const bandPos = hasBand && p && p.lo != null && p.hi != null && p.value != null
    ? clamp(((p.value - p.lo) / (p.hi - p.lo)) * 100, 0, 100)
    : null;
  return (
    <article className={"sentra-signal" + (warn ? " is-warn" : "")}>
      <div className="sentra-signal-head">
        <span className="sentra-signal-icon">{isTraffic ? <Activity size={16} /> : <Users size={16} />}</span>
        <small>{isTraffic ? "پهنای باند" : "تعداد سشن"}</small>
        <span className={"sentra-pill" + (warn ? " is-warn" : "")}>{p ? STATE_TEXT[p.state] ?? p.state : "بدون داده"}</span>
      </div>
      <strong key={p?.t} className="sentra-signal-value" dir="ltr">{format(feed, p?.value)}</strong>
      <div className="sentra-history" dir="ltr" aria-label="وضعیت نمونه‌های ساعت اخیر، از قدیم به جدید">
        {feed.points.filter(pt=>pt.state!=="forecast").slice(-30).map(pt=>
          <i key={pt.t} data-state={pt.state} title={`${clock.format(pt.t)} · ${STATE_TEXT[pt.state] ?? pt.state} · ${format(feed,pt.value)}`} />)}
      </div>
      <div className="sentra-spark">
        {line ? (
          <svg viewBox="0 0 100 32" preserveAspectRatio="none" aria-hidden="true">
            <defs>
              <linearGradient id={gradientId} x1="0" y1="0" x2="0" y2="1">
                <stop offset="0" stopColor={accent} stopOpacity="0.3" />
                <stop offset="1" stopColor={accent} stopOpacity="0" />
              </linearGradient>
            </defs>
            <path d={area} fill={`url(#${gradientId})`} />
            <path d={line} fill="none" stroke={accent} strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" vectorEffect="non-scaling-stroke" />
          </svg>
        ) : <span className="sentra-nospark">هنوز نمودار کوتاه‌مدتی برای نمایش نیست</span>}
      </div>
      <div className="sentra-signal-foot">
        <span><Clock3 size={13} />{p ? <bdi>{clock.format(p.raw ?? p.t)}</bdi> : "—"}</span>
        <span>{hasBand && p ? <>باند مرجع <bdi dir="ltr">{format(feed, p.lo)} – {format(feed, p.hi)}</bdi></> : "باند مرجع در دسترس نیست"}</span>
      </div>
      {bandPos != null && (
        <div className="sentra-band" aria-hidden="true">
          <span className="sentra-band-track"><i className={warn ? "is-warn" : ""} style={{ left: `${bandPos}%` }} /></span>
        </div>
      )}
    </article>
  );
}

function clamp(v: number, a: number, b: number) { return Math.min(b, Math.max(a, v)); }

const eventTitles = { above:"افزایش بالاتر از باند", below:"افت پایین‌تر از باند", returned:"بازگشت به باند", missing:"وقفه در داده", restored:"دریافت مجدد داده" };

function ChatMessage({ entry, canVoice, onSpeak }: { entry: Entry; canVoice: boolean; onSpeak: () => void }) {
  if (entry.role === "alert") {
    return (
      <div className="sentra-msg is-alert" data-kind={entry.kind}>
        <div className="sentra-alert-bubble">
          <div className="sentra-msg-meta">{entry.kind==="returned" || entry.kind==="restored" ? <ShieldCheck size={15}/> : <Siren size={15} />}<span>{entry.kind ? eventTitles[entry.kind] : "هشدار پایش شبکه"}</span><bdi>{clock.format(entry.time)}</bdi></div>
          <p>{entry.text}</p>
          {canVoice && <button type="button" className="sentra-replay" onClick={onSpeak} title="پخش دوبارهٔ صدا"><Volume2 size={14} /> پخش دوباره</button>}
        </div>
      </div>
    );
  }
  const mine = entry.role === "user";
  return (
    <div className={"sentra-msg " + (mine ? "is-user" : "is-sentra")}>
      {!mine && <span className="sentra-msg-avatar" aria-hidden="true"><Sparkles size={14} /></span>}
      <div className="sentra-bubble">
        <div className="sentra-msg-meta">{mine ? "شما" : "سنترا"}<bdi>{clock.format(entry.time)}</bdi></div>
        <p>{entry.text}</p>
        {!mine && canVoice && (
          <button type="button" className="sentra-replay is-quiet" onClick={onSpeak} title="پخش صوتی پاسخ" aria-label="پخش صوتی پاسخ">
            <Volume2 size={13} />
          </button>
        )}
      </div>
    </div>
  );
}

export default function Sentra() {
  const [entries, setEntries] = useState<Entry[]>(restore);
  const [snapshot, setSnapshot] = useState<Snapshot | null>(null);
  const [offline, setOffline] = useState(false);
  const [tab, setTab] = useState<"chat" | "alarms">("alarms");
  const [schedule,setSchedule] = useState<{due:number;delay:number}|null>(null);
  const [filter,setFilter] = useState<"all"|"out"|"back"|"data">("all");
  const [expanded,setExpanded] = useState(false);
  const alarmList = useRef<HTMLDivElement>(null);
  const [away,setAway] = useState(false);
  const [draft, setDraft] = useState("");
  const [voice, setVoice] = useState(readVoice);
  const [listening, setListening] = useState(false);
  const [interim, setInterim] = useState("");
  const [speaking, setSpeaking] = useState(false);
  const [thinking, setThinking] = useState(false);
  const [notice, setNotice] = useState("");
  const [audioLocked, setAudioLocked] = useState(false);

  const recognition = useRef<Recognition | null>(null);
  const messages = useRef<HTMLDivElement>(null);
  const follow = useRef(true);
  const [unread, setUnread] = useState(0);
  const seenEvents = useRef(new Set(entries.flatMap(e=>e.eventId ? [e.eventId] : [])));
  const textInput = useRef<HTMLInputElement>(null);
  const latest = useRef<Snapshot | null>(null);
  const voiceRef = useRef(voice);
  const thinkingRef = useRef(false);
  const timerRef = useRef(0);

  // Speech engine: queued announcements for alarms, interruptible replies for chat.
  const queue = useRef<string[]>([]);
  const activeUtterance = useRef<SpeechSynthesisUtterance | null>(null);
  const speakingRef = useRef(false);
  const pumpRef = useRef<() => void>(() => {});
  const unlocked = useRef(Boolean(
    (navigator as Navigator & { userActivation?: { hasBeenActive?: boolean } }).userActivation?.hasBeenActive,
  ));

  const append = useCallback((...rows: Entry[]) => {
    setEntries((prev) => [...prev, ...rows].slice(-MAX_ENTRIES));
  }, []);

  const finishSpeech = useCallback((utterance: SpeechSynthesisUtterance) => {
    if (activeUtterance.current !== utterance) return;
    activeUtterance.current = null;
    speakingRef.current = false;
    setSpeaking(false);
    pumpRef.current();
  }, []);

  const pump = useCallback(() => {
    if (speakingRef.current || !queue.current.length || !("speechSynthesis" in window)) return;
    const text = queue.current.shift();
    if (!text) return;
    const utterance = new SpeechSynthesisUtterance(text);
    utterance.lang = "fa-IR";
    utterance.rate = 0.98;
    utterance.pitch = 1.03;
    const fa = window.speechSynthesis.getVoices().find((v) => (v.lang ?? "").toLowerCase().startsWith("fa"));
    if (fa) utterance.voice = fa;
    utterance.onend = () => finishSpeech(utterance);
    utterance.onerror = () => finishSpeech(utterance);
    activeUtterance.current = utterance;
    speakingRef.current = true;
    setSpeaking(true);
    window.speechSynthesis.speak(utterance);
  }, [finishSpeech]);

  useEffect(() => { pumpRef.current = pump; }, [pump]);
  useEffect(() => { voiceRef.current = voice; }, [voice]);

  const stopSpeech = useCallback(() => {
    queue.current = [];
    activeUtterance.current = null;
    speakingRef.current = false;
    if ("speechSynthesis" in window) window.speechSynthesis.cancel();
    setSpeaking(false);
  }, []);

  const speak = useCallback((text: string, options?: { force?: boolean; interrupt?: boolean }) => {
    const clean = text.trim();
    if (!clean) return;
    if (!options?.force && !voiceRef.current) return;
    if (!("speechSynthesis" in window)) {
      if (options?.force) setNotice("مرورگر شما از پخش صدای گفتار پشتیبانی نمی‌کند.");
      return;
    }
    if (options?.interrupt) stopSpeech();
    if (queue.current.length >= MAX_SPEECH_QUEUE) queue.current.splice(0, queue.current.length - MAX_SPEECH_QUEUE + 1);
    queue.current.push(clean);
    if (!unlocked.current) {
      setAudioLocked(true);
      if (options?.force) setNotice("برای پخش صدا یک‌بار روی صفحه کلیک کنید.");
      return;
    }
    pump();
  }, [pump, stopSpeech]);

  // First user gesture unlocks browser speech playback and flushes pending alerts.
  useEffect(() => {
    const unlock = () => {
      if (unlocked.current) return;
      unlocked.current = true;
      setAudioLocked(false);
      if (voiceRef.current) pumpRef.current();
    };
    window.addEventListener("pointerdown", unlock);
    window.addEventListener("keydown", unlock);
    return () => {
      window.removeEventListener("pointerdown", unlock);
      window.removeEventListener("keydown", unlock);
    };
  }, []);

  useEffect(() => {
    try { sessionStorage.setItem(STORAGE_SESSION, JSON.stringify(entries)); } catch { /* memory only */ }
  }, [entries]);

  useEffect(() => {
    const el = messages.current;
    if (el && follow.current) el.scrollTop = el.scrollHeight;
  }, [entries, tab, thinking]);

  useEffect(() => {
    if (!notice) return;
    const t = window.setTimeout(() => setNotice(""), 8000);
    return () => window.clearTimeout(t);
  }, [notice]);

  const send = useCallback((text: string) => {
    const q = text.trim().slice(0, 500);
    if (!q || thinkingRef.current) return;
    const time = Date.now();
    follow.current = true;
    setUnread(0);
    append({ time, role: "user", text: q });
    setDraft("");
    setTab("chat");
    setNotice("");
    thinkingRef.current = true;
    setThinking(true);
    stopSpeech();
    window.clearTimeout(timerRef.current);
    timerRef.current = window.setTimeout(() => {
      thinkingRef.current = false;
      setThinking(false);
      const reply = answer(q, latest.current);
      append({ time: Date.now(), role: "sentra", text: reply });
      speak(reply, { interrupt: true });
    }, 480);
  }, [append, speak, stopSpeech]);

  const stopListening = useCallback(() => {
    const r = recognition.current;
    recognition.current = null;
    setListening(false);
    setInterim("");
    r?.abort();
  }, []);

  const listen = useCallback(() => {
    if (recognition.current) { stopListening(); return; }
    if (!window.isSecureContext || !Recognize) {
      setNotice("برای گفتار فارسی به مرورگر سازگار روی HTTPS یا localhost نیاز است.");
      return;
    }
    if (!window.confirm("تشخیص گفتار مرورگر ممکن است صدای شما را برای پردازش به سرویس بیرونی بفرستد. ادامه می‌دهید؟")) return;
    stopSpeech();
    setNotice("");
    unlocked.current = true;
    setAudioLocked(false);
    try {
      const r = new Recognize();
      recognition.current = r;
      r.lang = "fa-IR";
      r.interimResults = true;
      r.continuous = false;
      r.onresult = (event) => {
        if (recognition.current !== r) return;
        let finalText = "", interimText = "";
        for (let i = 0; i < event.results.length; i++) {
          const result = event.results[i];
          const part = result[0]?.transcript ?? "";
          if (result.isFinal) finalText += part; else interimText += part;
        }
        setInterim(interimText.trim());
        if (finalText.trim()) {
          recognition.current = null;
          setListening(false);
          setInterim("");
          try { r.abort(); } catch { /* already stopped */ }
          send(finalText);
        }
      };
      r.onerror = (event) => {
        if (recognition.current !== r) return;
        if (event.error !== "aborted") {
          setNotice(SPEECH_ERRORS[event.error] ?? "گفتار دریافت نشد. مجوز میکروفون و زبان فارسی مرورگر را بررسی کنید.");
        }
      };
      r.onend = () => {
        if (recognition.current !== r) return;
        recognition.current = null;
        setListening(false);
        setInterim("");
      };
      r.start();
      setListening(true);
    } catch {
      recognition.current = null;
      setListening(false);
      setNotice("میکروفون در دسترس نیست.");
    }
  }, [send, stopListening, stopSpeech]);

  // Live monitoring: alerts are detected on state transitions, logged and announced.
  useEffect(() => {
    const controller = new AbortController();
    let timer = 0;
    let failed = false;
    const previous = new Map<string, string>();
    const seen = seenEvents.current;
    let checkedThrough = 0;
    async function poll() {
      try {
        const s = await fetchJson<Snapshot>("/api/network-monitor?hours=1", controller.signal);
        if (controller.signal.aborted) return;
        if (s.example || s.historical || !Array.isArray(s.items)) throw new Error("invalid snapshot");
        const updates: Entry[] = [];
        const time = Date.now();
        if (!latest.current) {
          updates.push({
            time, role: "log",
            text: failed ? "ارتباط با پایش شاد و روبیکا دوباره برقرار شد." : "اتصال به پایش زندهٔ شاد و روبیکا برقرار شد.",
          });
        }
        failed = false;
        for (const f of s.items) {
          const state = current(f)?.state ?? "missing";
          const old = previous.get(f.id);
          previous.set(f.id, state);
          // Reconcile every episode in the overlapping window, including
          // exits that resolved between two successful requests.
          for (const ev of f.events) {
            for (const kind of [ev.side, "returned"] as const) {
              const stamp = kind === "returned" ? ev.returned : ev.start;
              if (stamp == null) continue;
              const eventId = `${f.id}:${kind}:${stamp}`;
              if (seen.has(eventId)) continue;
              const ongoing = stamp<s.start && ev.end==="open" && kind===ev.side;
              const pt = f.points.find(p=>p.t===(ongoing ? ev.last : stamp));
              if (!pt || pt.value == null) continue;
              seen.add(eventId);
              const range = pt.lo != null && pt.hi != null ? ` · باند ${format(f,pt.lo)} تا ${format(f,pt.hi)}` : "";
              updates.push({time:pt.t,role:"alert",eventId,kind,
                text:`${name(f)} · ${format(f,pt.value)}${range}${ongoing ? ` · ادامه از ${clock.format(stamp)}` : ""}`});
            }
          }
          if (old !== state && (state === "missing" || old === "missing")) {
            updates.push({time,role:"alert",kind:state==="missing" ? "missing" : "restored",text:summary(f)});
          } else if (old !== state && state !== "above" && state !== "below") {
            updates.push({ time, role: "log", text: summary(f) });
          }
        }
        updates.sort((a,b)=>a.time-b.time);
        while (seen.size>500) seen.delete(seen.values().next().value!);
        latest.current = s;
        setSnapshot(s);
        setOffline(false);
        if (updates.length) append(...updates);
        const alerts = updates.filter((x) => x.role === "alert");
        if (alerts.length && !follow.current) setUnread(n=>n+alerts.length);
        const fresh = alerts.filter(e=>e.eventId ? (checkedThrough ? e.time>checkedThrough :
          s.items.some(f=>f.latest===e.time && e.eventId===`${f.id}:${e.kind}:${e.time}` && current(f)?.state===e.kind)) : true);
        checkedThrough = Math.max(checkedThrough,s.end-s.step);
        if (fresh.length) speak(fresh.map(e=>`${e.kind ? eventTitles[e.kind] : ""}، ${e.text}`).join(" "));
      } catch {
        if (controller.signal.aborted) return;
        latest.current = null;
        setSnapshot(null);
        setOffline(true);
        if (!failed) append({ time: Date.now(), role: "log", text: "دریافت اطلاعات پایش ناموفق بود. اتصال یا دسترسی API بررسی می‌شود." });
        failed = true;
      } finally {
        if (!controller.signal.aborted) {
          const delay = document.hidden ? 45000 : 15000;
          setSchedule({due: Date.now()+delay,delay});
          timer = window.setTimeout(poll,delay);
        }
      }
    }
    void poll();
    return () => {
      controller.abort();
      window.clearTimeout(timer);
    };
  }, [append, speak]);

  // Release microphone and speech resources when leaving the page.
  useEffect(() => () => {
    queue.current = [];
    activeUtterance.current = null;
    speakingRef.current = false;
    window.clearTimeout(timerRef.current);
    if ("speechSynthesis" in window) window.speechSynthesis.cancel();
    const r = recognition.current;
    recognition.current = null;
    r?.abort();
  }, []);

  function toggleVoice() {
    const next = !voice;
    setVoice(next);
    voiceRef.current = next;
    try { localStorage.setItem(STORAGE_VOICE, next ? "on" : "off"); } catch { /* ignore */ }
    unlocked.current = true;
    setAudioLocked(false);
    setNotice("");
    if (next) {
      stopSpeech();
      if ("speechSynthesis" in window) speak("صدای سنترا فعال شد.", { force: true });
      else setNotice("مرورگر شما از پخش صدای گفتار پشتیبانی نمی‌کند.");
    } else {
      stopSpeech();
    }
  }

  function download() {
    const a = document.createElement("a");
    a.href = URL.createObjectURL(new Blob([entries.map((e) => JSON.stringify(e)).join("\n")], { type: "application/x-ndjson" }));
    a.download = `sentra-${Date.now()}.jsonl`;
    a.click();
    window.setTimeout(() => URL.revokeObjectURL(a.href), 1000);
  }

  function clearAll() {
    if (!window.confirm("تمام پیام‌ها، هشدارها و رویدادهای این نشست پاک شوند؟")) return;
    stopSpeech();
    setEntries([]);
    setUnread(0);
    follow.current=true;
  }

  const activeAlarms = (snapshot?.items ?? []).filter((f) => {
    const state = current(f)?.state;
    return state === "above" || state === "below";
  });
  const alarm = activeAlarms.length > 0;
  const complete = shadSignals.every(id => snapshot?.items.some(f => f.id === id && current(f)?.state === "inside"));
  const sample = snapshot?.items.filter(current).map(f => `${f.id}:${f.latest}`).sort().join() ?? "";
  const phase = listening ? "listening" : speaking ? "speaking" : thinking ? "thinking" : "idle";
  const online = Boolean(snapshot);
  const mode = listening ? "در حال شنیدن صدای شما"
    : speaking ? "در حال اعلام پیام"
    : thinking ? "در حال تحلیل سیگنال‌ها"
    : offline ? "ارتباط با پایش قطع است"
    : alarm ? "هشدار فعال · خروج از باند"
    : complete ? "پایش زنده" : snapshot ? "داده یا مرجع ناقص است"
    : "در انتظار داده از پایش";

  const chatEntries = entries.filter((e) => e.role !== "log");
  const sessionAlerts = entries.filter((e) => e.role === "alert").reverse().sort((a,b)=>b.time-a.time);
  const newest = sessionAlerts[0];
  const filtered = sessionAlerts.filter(e=>filter==="all" ||
    (filter==="out" && (e.kind==="above" || e.kind==="below")) ||
    (filter==="back" && e.kind==="returned") ||
    (filter==="data" && (e.kind==="missing" || e.kind==="restored")));
  const openAlarms = () => {
    setTab("alarms");
    alarmList.current?.scrollTo({top:0});
    setAway(false);
  };
  const logs = entries.filter((e) => e.role === "log").slice().reverse();
  const episodeRows = (snapshot?.items ?? [])
    .flatMap((f) => f.events.map((ev) => ({ feed: f, ev })))
    .sort((a, b) => b.ev.start - a.ev.start);

  const replay = (text: string) => speak(text, { force: true, interrupt: true });

  return (
    <section className={"sentra" + (alarm ? " is-alarm" : "")} data-phase={phase} data-connected={online} lang="fa" aria-label="سنترا، دستیار پایش شبکه">
      <div className="sentra-stage">
        <header className="sentra-top">
          <div className="sentra-brand">
            <span className="sentra-brand-mark"><Bot size={24} /></span>
            <div>
              <small>DATACENTER · AI</small>
              <strong>ربات هوشمند پایش دیتاسنتر</strong>
            </div>
          </div>
          <span className={"sentra-status " + (alarm ? "is-alarm" : complete ? "is-live" : "is-offline")} role="status">
            <i className="sentra-status-dot" />
            {(listening || speaking) && <span className="sentra-eq" aria-hidden="true"><b /><b /><b /><b /></span>}
            <span>{mode}</span>
          </span>
        </header>

        <div className="sentra-console" dir="ltr">
          <StationClock schedule={schedule} offline={offline}/>
          <span dir="rtl">{snapshot ? `آخرین بررسی ${clock.format(snapshot.now)}` : offline ? "قطع ارتباط" : "در حال اتصال"}</span>
        </div>
        <div className="sentra-orb">
          <SentraCore phase={phase} alarm={alarm} sample={sample} />
          <button
            type="button"
            className={"sentra-mic" + (listening ? " is-on" : "")}
            onClick={listen}
            aria-pressed={listening}
            aria-label={listening ? "توقف شنیدن" : "گفت‌وگوی صوتی با سنترا"}
            title={listening ? "توقف شنیدن" : "برای صحبت لمس کنید"}
          >
            {listening ? <Square size={22} /> : <Mic size={26} />}
          </button>
        </div>

        <div className="sentra-ident">
          <h1 dir="ltr">SENTRA</h1>
          <div className="sentra-carrier" aria-hidden="true">{Array.from({length:35},(_,i)=>
            <i key={i} style={{animationDelay:`-${(i*0.13)%1.8}s`,height:`${4+14*Math.sin(i*Math.PI/34)**2}px`}}/>)}</div>
          <p><AudioLines size={17} />{phase === "idle" ? "برای صحبت با سنترا، میکروفون را لمس کنید" : interim || mode}</p>
        </div>

        <div className="sentra-signals">
          {snapshot?.items.map((f) => <Signal key={f.id} feed={f} />)}
          {!snapshot?.items.length && (
            <div className="sentra-signal-empty">
              <WifiOff size={17} />
              <span dir="rtl">{offline ? "پایش در دسترس نیست؛ در حال تلاش مجدد…" : "در انتظار پاسخ پایش شبکه…"}</span>
            </div>
          )}
        </div>

        <div className={"sentra-banner " + (alarm ? "is-alarm" : complete ? "is-ok" : "is-offline")} role="status" aria-live="polite">
          {alarm ? (
            <>
              <span className="sentra-beacon is-alarm"><Siren size={18} /></span>
              <div className="sentra-banner-copy">
                <strong>هشدار فعال · خروج از باند مرجع</strong>
                <p>{activeAlarms.map((f) => summary(f)).join(" | ")}</p>
              </div>
              <button type="button" className="sentra-banner-btn" onClick={openAlarms}>
                <BellRing size={15} /> مرکز هشدار
              </button>
            </>
          ) : offline ? (
            <>
              <span className="sentra-beacon is-offline"><WifiOff size={18} /></span>
              <div className="sentra-banner-copy">
                <strong>ارتباط با پایش قطع است</strong>
                <p>در حال تلاش مجدد برای دریافت داده از سرور…</p>
              </div>
            </>
          ) : !complete ? (
            <><Info size={20}/><strong>{snapshot ? "برای ارزیابی هر دو سیگنال به داده و باند مرجع تازه نیاز است." : "در انتظار نخستین پاسخ پایش"}</strong></>
          ) : (
            <>
              <span className="sentra-beacon is-ok"><ShieldCheck size={18} /></span>
              <div className="sentra-banner-copy">
                <strong>{snapshot ? "همهٔ سیگنال‌ها داخل باند مرجع هستند" : "در انتظار نخستین پاسخ پایش"}</strong>
                <p>پایش ترافیک و سشن شاد و روبیکا · {voice ? "اعلام صوتی روشن است" : "اعلام صوتی خاموش است"}</p>
              </div>
            </>
          )}
        </div>
      </div>

      <section className="sentra-room" dir="rtl">
        <header className="sentra-room-head">
          <div className="sentra-avatar" aria-hidden="true"><Bot size={23} /></div>
          <div className="sentra-who">
            <strong>سنترا <small>· پایش شاد و روبیکا</small></strong>
            <span className={"sentra-conn" + (online ? " is-on" : "")}>
              <i />{online ? "متصل به پایش زندهٔ شبکه" : offline ? "قطع ارتباط با پایش" : "در حال اتصال…"}
            </span>
          </div>
          <button
            type="button"
            className="sentra-sound"
            aria-pressed={voice}
            onClick={toggleVoice}
            title={voice ? "خاموش کردن پخش صوتی" : "روشن کردن پخش صوتی"}
            aria-label={voice ? "خاموش کردن پخش صوتی" : "روشن کردن پخش صوتی"}
          >
            {voice ? <Volume2 size={17} /> : <VolumeX size={17} />}
            <span>{voice ? "صدا روشن" : "صدا خاموش"}</span>
          </button>
        </header>

        <div className="sentra-tabs" role="group" aria-label="بخش‌های سنترا">
          <button type="button" aria-pressed={tab === "alarms"} onClick={openAlarms}>
            <BellRing size={16} /> مرکز هشدار
            {activeAlarms.length > 0 && <span className="sentra-badge">{toFa(activeAlarms.length)}</span>}
          </button>
          <button type="button" aria-pressed={tab === "chat"} onClick={() => {follow.current=true;setUnread(0);setTab("chat");}}>
            <MessagesSquare size={16} /> گفت‌وگو
          </button>
          <div className="sentra-tab-actions">
            <button type="button" title="دریافت گزارش JSONL" aria-label="دریافت گزارش" disabled={!entries.length} onClick={download}><Download size={16} /></button>
            <button type="button" title="پاک کردن تاریخچهٔ این نشست" aria-label="پاک کردن تاریخچه" disabled={!entries.length} onClick={clearAll}><Trash2 size={16} /></button>
          </div>
        </div>

        <section className="sentra-stream" aria-label="آخرین رخدادهای پایش">
          <header><strong><Activity size={15}/> جریان رخدادها</strong>
            <small>{offline ? "ارتباط قطع است" : snapshot ? `یک ساعت اخیر · ${toFa(episodeRows.length)} رخداد` : "در حال اتصال"}</small>
          </header>
          <div aria-live="polite" aria-relevant="additions text">
            {snapshot?.items.map(f=>{
              const ev = f.events.reduce<Feed["events"][number] | undefined>((a,b)=>!a || b.last>a.last ? b : a,undefined);
              const pt = current(f);
              const kind = !pt ? "missing" : ev?.returned===pt.t ? "returned" : pt.state;
              const stamp = pt?.t;
              return <button key={f.id} data-kind={kind} onClick={openAlarms}>
                <b>{traffic(f) ? "ترافیک" : "سشن"}</b>
                <span>{!pt ? "داده در دسترس نیست" : kind==="returned" ? eventTitles.returned : ev?.end==="open" ? `${SIDE_TEXT[ev.side]} · ${toFa(ev.count)} نمونه` : STATE_TEXT[pt.state]}</span>
                <bdi>{stamp ? clock.format(stamp) : "—"}</bdi>
              </button>;
            })}
          </div>
          {tab==="alarms" && away && <button className="sentra-latest" onClick={openAlarms}>
            ↑ آخرین وضعیت {newest?.kind && `· ${eventTitles[newest.kind]} · ${clock.format(newest.time)}`}
          </button>}
        </section>
        {voice && audioLocked && (
          <div className="sentra-unlock" role="status">
            <Volume2 size={15} />
            <span>برای پخش صوتی هشدارها، یک‌بار روی صفحه کلیک کنید.</span>
            <button type="button" onClick={() => { unlocked.current = true; setAudioLocked(false); pumpRef.current(); }}>فعال‌سازی صدا</button>
          </div>
        )}
        {notice && <div className="sentra-notice" role="status"><Info size={15} /><span>{notice}</span></div>}

        {tab === "chat" ? (
          <>
            <div className="sentra-messages" ref={messages} role="log" aria-live="polite" aria-label="گفت‌وگوی شما با سنترا"
              onScroll={e=>{
                const el=e.currentTarget;
                follow.current=el.scrollHeight-el.scrollTop-el.clientHeight<36;
                if(follow.current) setUnread(0);
              }}>
              <div className="sentra-intro">
                <div className="sentra-intro-head">
                  <span className="sentra-intro-avatar"><Sparkles size={16} /></span>
                  <div><strong>از آخرین نمونه چه تغییری کرده؟</strong><small>{snapshot ? `آخرین بررسی · ${clock.format(snapshot.now)} تهران` : offline ? "قطع ارتباط" : "در حال اتصال"}</small></div>
                </div>
                {snapshot?.items.length ? <>
                  {snapshot.items.map(f => <p className="sentra-change" key={f.id}>{change(f, snapshot.step)}</p>)}
                  <button className="sentra-report" onClick={() => replay(answer("تغییرات", snapshot))}><Volume2 size={16}/>شنیدن خلاصه</button>
                </> : <p>{GREETING}</p>}
              </div>
              {chatEntries.map((e, i) => (
                <ChatMessage key={e.eventId ?? `${e.time}-${i}`} entry={e} canVoice={voice} onSpeak={() => replay(e.kind ? `${eventTitles[e.kind]}، ${e.text}` : e.text)} />
              ))}
              {thinking && (
                <div className="sentra-msg is-sentra">
                  <span className="sentra-msg-avatar" aria-hidden="true"><Sparkles size={14} /></span>
                  <div className="sentra-bubble sentra-typing" aria-label="سنترا در حال بررسی داده‌هاست"><i /><i /><i /></div>
                </div>
              )}
            </div>

            {unread>0 && <button className="sentra-unread" onClick={()=>{
              follow.current=true; setUnread(0);
              if(messages.current) messages.current.scrollTop=messages.current.scrollHeight;
            }}>{toFa(unread)} رخداد جدید · رفتن به آخرین پیام ↓</button>}
            {listening && (
              <div className="sentra-live" role="status">
                <span className="sentra-live-dot" />
                <span>در حال شنیدن…</span>
                {interim && <b>«{interim}»</b>}
              </div>
            )}

            <div className="sentra-prompts" aria-label="پرسش‌های پیشنهادی">
              {PROMPTS.map((q) => <button type="button" key={q} disabled={thinking} onClick={() => send(q)}>{q}</button>)}
            </div>

            <form className="sentra-composer" onSubmit={(e) => { e.preventDefault(); send(draft); textInput.current?.focus(); }}>
              <button
                type="button"
                className={"sentra-composer-mic" + (listening ? " is-on" : "")}
                onClick={listen}
                aria-pressed={listening}
                aria-label={listening ? "توقف شنیدن" : "ورودی صوتی"}
                title={listening ? "توقف شنیدن" : "ورودی صوتی"}
              >
                {listening ? <Square size={15} /> : <Mic size={18} />}
              </button>
              <input
                ref={textInput}
                dir="auto"
                value={draft}
                maxLength={500}
                onChange={(e) => setDraft(e.target.value)}
                placeholder={listening ? (interim || "در حال شنیدن صدای شما…") : "بپرسید: وضعیت سشن‌ها چطوره؟"}
                aria-label="پیام شما به سنترا"
              />
              <button type="submit" className="sentra-send" disabled={!draft.trim() || thinking} aria-label="ارسال پیام" title="ارسال">
                <Send size={17} />
              </button>
            </form>
            <p className="sentra-foot">پاسخ‌ها از دادهٔ زندهٔ پایش ساخته می‌شوند · برای پرسش آزاد هنوز مدل زبانی متصل نشده است</p>
          </>
        ) : (
          <div className="sentra-alarms" ref={alarmList} onScroll={e=>setAway(e.currentTarget.scrollTop>150)}
            aria-label="مرکز هشدار سنترا">
            <div className="sentra-stats">
              <div><span>خروج فعال</span><b>{complete || alarm ? toFa(activeAlarms.length) : "—"}</b></div>
              <div><span>بازگشت در ساعت اخیر</span><b>{snapshot?.items.some(f=>f.metrics.scored>0) ? toFa(episodeRows.filter(r=>r.ev.end==="returned").length) : "—"}</b></div>
              <div><span>سیگنال تازه</span><b>{snapshot ? `${toFa(snapshot.items.filter(current).length)} از ${toFa(shadSignals.length)}` : "—"}</b></div>
            </div>
            <section className="sentra-panel">
              <h3>
                <span className="sentra-panel-icon is-coral"><Siren size={15} /></span>
                هشدارهای فعال
                {activeAlarms.length > 0 && <span className="sentra-count">{toFa(activeAlarms.length)}</span>}
              </h3>
              {!snapshot ? (
                <p className="sentra-empty">{offline ? "ارتباط با پایش قطع است؛ به محض برقراری دوباره، وضعیت هشدارها این‌جا به‌روز می‌شود." : "در انتظار پاسخ پایش برای بررسی وضعیت هشدارها…"}</p>
              ) : !alarm && !complete ? (
                <p className="sentra-empty">وضعیت هر دو سیگنال قابل تأیید نیست. داده یا باند مرجع ناقص است.</p>
              ) : activeAlarms.length === 0 ? (
                <div className="sentra-calm">
                  <span className="sentra-calm-icon"><ShieldCheck size={20} /></span>
                  <div>
                    <strong>همهٔ سیگنال‌ها داخل باند مرجع هستند</strong>
                    <p>آخرین نمونهٔ ترافیک و سشن بررسی شد.</p>
                  </div>
                </div>
              ) : activeAlarms.map((f) => {
                const p = current(f);
                if (!p) return null;
                return (
                  <article className="sentra-alarm-card" key={f.id}>
                    <span className="sentra-alarm-icon"><Siren size={18} /></span>
                    <div className="sentra-alarm-body">
                      <strong>{name(f)} · {STATE_TEXT[p.state] ?? p.state}</strong>
                      <p>
                        {format(f, p.value)} در <bdi>{clock.format(p.raw ?? p.t)}</bdi>
                        {p.lo != null && p.hi != null && <> · باند مرجع <bdi dir="ltr">{format(f, p.lo)} – {format(f, p.hi)}</bdi></>}
                      </p>
                    </div>
                    <button type="button" className="sentra-replay" onClick={() => replay(summary(f, true))} title="پخش صوتی هشدار" aria-label="پخش صوتی هشدار"><Volume2 size={15} /></button>
                  </article>
                );
              })}
            </section>

            <section className="sentra-panel">
              <h3>
                <span className="sentra-panel-icon is-blue"><BellRing size={15} /></span>
                 خط زمانی هشدارها
                {sessionAlerts.length > 0 && <span className="sentra-count">{toFa(sessionAlerts.length)}</span>}
              </h3>
              <div className="sentra-filters" role="group" aria-label="فیلتر خط زمانی">
                {([["all","همه"],["out","خروج از باند"],["back","بازگشت"],["data","وضعیت داده"]] as const).map(([key,label])=>
                  <button key={key} aria-pressed={filter===key} onClick={()=>{setFilter(key);setExpanded(false);}}>{label}</button>)}
              </div>
              {filtered.length === 0 ? (
                <p className="sentra-empty">{!snapshot ? "دریافت وضعیت پایش در انتظار اتصال است." : "رخدادی برای این فیلتر ثبت نشده است."}</p>
              ) : filtered.slice(0,expanded ? filtered.length : 8).map((e) => (
                <article className="sentra-log-row is-alert" data-kind={e.kind} key={e.eventId ?? `${e.time}-${e.text}`}>
                  <span className="sentra-log-dot" />
                  <div><strong>{e.kind && eventTitles[e.kind]}<bdi>{clock.format(e.time)}</bdi></strong><small>{e.text}</small></div>
                  <button type="button" className="sentra-replay is-quiet" onClick={() => replay(e.kind ? `${eventTitles[e.kind]}، ${e.text}` : e.text)} title="پخش دوباره" aria-label="پخش دوباره"><Volume2 size={14} /></button>
                </article>
              ))}
              {filtered.length>8 && <button className="sentra-more" aria-expanded={expanded} onClick={()=>setExpanded(!expanded)}>
                {expanded ? "نمایش کمتر" : `نمایش هر ${toFa(filtered.length)} پیام`}</button>}
            </section>

            <section className="sentra-panel">
              <h3><span className="sentra-panel-icon is-violet"><Activity size={15} /></span> رخدادهای ثبت‌شدهٔ پایش · یک ساعت اخیر</h3>
              {episodeRows.length === 0 ? (
                <p className="sentra-empty">{snapshot ? "در بازهٔ یک ساعت اخیر رخداد عبور از باندی ثبت نشده است." : "پس از دریافت داده، رخدادهای ثبت‌شده این‌جا نمایش داده می‌شوند."}</p>
              ) : episodeRows.map(({ feed, ev }, i) => (
                <article className="sentra-episode" key={`${feed.id}-${ev.start}-${i}`}>
                  <span className={"sentra-episode-side is-" + ev.side}>{ev.side === "above" ? "بالا" : "پایین"}</span>
                  <div>
                    <strong>{name(feed)} · {SIDE_TEXT[ev.side]} در <bdi>{clock.format(ev.start)}</bdi></strong>
                    <small>
                      {ev.end === "open" ? "هنوز باز است" : ev.returned != null ? `بازگشت در ${clock.format(ev.returned)}` : ev.end === "gap" ? "با وقفه در داده بسته شد" : "عبور به سمت دیگر باند"}
                      {" · "}{toFa(ev.count)} اسلات · اوج <bdi dir="ltr">{format(feed, ev.peak)}</bdi>
                    </small>
                  </div>
                  <button
                    type="button"
                    className="sentra-replay is-quiet"
                    onClick={() => replay(episodeText(feed, ev))}
                    title="پخش صوتی این رخداد"
                    aria-label="پخش صوتی این رخداد"
                  >
                    <Volume2 size={14} />
                  </button>
                </article>
              ))}
            </section>

            <section className="sentra-panel">
              <h3><span className="sentra-panel-icon is-slate"><Clock3 size={15} /></span> رویدادنگار سیستم</h3>
              {logs.length === 0 ? (
                <p className="sentra-empty">رخدادی در رویدادنگار این نشست ثبت نشده است.</p>
              ) : logs.slice(0, 12).map((e, i) => (
                <article className="sentra-log-row" key={`${e.time}-${i}`}>
                  <span className="sentra-log-dot is-muted" />
                  <div><strong>{e.text}</strong><small><bdi>{clock.format(e.time)}</bdi></small></div>
                </article>
              ))}
            </section>

            <div className="sentra-alarm-tools">
              <button
                type="button"
                className="sentra-test"
                onClick={() => replay("این صدای سنترا است. هشدارهای شبکه با این صدا پخش می‌شوند.")}
              >
                <Play size={14} /> آزمایش پخش صدا
              </button>
              <span>هشدارهای صوتی با صدای فارسی مرورگر پخش می‌شوند{voice ? "" : "؛ در حال حاضر صدا خاموش است"}.</span>
            </div>
          </div>
        )}
      </section>
    </section>
  );
}
