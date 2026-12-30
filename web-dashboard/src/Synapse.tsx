import { useCallback, useEffect, useId, useRef, useState } from "react";
import {
  Activity, AudioLines, BellRing, Clock3, Download, Info, MessagesSquare, Mic, Play, Send,
  ShieldCheck, Siren, Sparkles, Square, Trash2, Users, Volume2, VolumeX, WifiOff,
} from "lucide-react";
import type { Snapshot } from "./NetworkMonitor";
import { fetchJson } from "./api/client";
import SynapseCore from "./SynapseCore";
import { shadSignals } from "./monitoredSeries";
import "./Synapse.css";

type Feed = Snapshot["items"][number];
type Role = "user" | "soha" | "alert" | "log";
type Entry = { time: number; role: Role; text: string };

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
const STORAGE_SESSION = "trafficwatch.soha.session.v1";
const STORAGE_VOICE = "trafficwatch.soha.voice.v1";
const MAX_ENTRIES = 200;
const MAX_SPEECH_QUEUE = 6;
const GREETING = "سلام، من سیناپس هستم. می‌خواهی تغییرات شبکه را مرور کنیم یا آخرین هشدارها را بشنوی؟";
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

const traffic = (f: Feed) => f.id.endsWith("TRAFFIC");
const name = (f: Feed) => (traffic(f) ? "ترافیک" : "سشن");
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
  if (/سلام|درود|hello|سیناپس|synapse/.test(q)) return GREETING;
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
        Boolean(e) && typeof e.text === "string" && ["user", "soha", "alert", "log"].includes(e.role) &&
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

function Signal({ feed }: { feed: Feed }) {
  const gradientId = `soha-g-${useId().replace(/[^a-zA-Z0-9]/g, "")}`;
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
    <article className={"soha-signal" + (warn ? " is-warn" : "")}>
      <div className="soha-signal-head">
        <span className="soha-signal-icon">{isTraffic ? <Activity size={16} /> : <Users size={16} />}</span>
        <small>{isTraffic ? "پهنای باند" : "تعداد سشن"}</small>
        <span className={"soha-pill" + (warn ? " is-warn" : "")}>{p ? STATE_TEXT[p.state] ?? p.state : "بدون داده"}</span>
      </div>
      <strong className="soha-signal-value" dir="ltr">{format(feed, p?.value)}</strong>
      <div className="soha-spark">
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
        ) : <span className="soha-nospark">هنوز نمودار کوتاه‌مدتی برای نمایش نیست</span>}
      </div>
      <div className="soha-signal-foot">
        <span><Clock3 size={13} />{p ? <bdi>{clock.format(p.raw ?? p.t)}</bdi> : "—"}</span>
        <span>{hasBand && p ? <>باند مرجع <bdi dir="ltr">{format(feed, p.lo)} – {format(feed, p.hi)}</bdi></> : "باند مرجع در دسترس نیست"}</span>
      </div>
      {bandPos != null && (
        <div className="soha-band" aria-hidden="true">
          <span className="soha-band-track"><i className={warn ? "is-warn" : ""} style={{ left: `${bandPos}%` }} /></span>
        </div>
      )}
    </article>
  );
}

function clamp(v: number, a: number, b: number) { return Math.min(b, Math.max(a, v)); }

function ChatMessage({ entry, canVoice, onSpeak }: { entry: Entry; canVoice: boolean; onSpeak: () => void }) {
  if (entry.role === "alert") {
    return (
      <div className="soha-msg is-alert">
        <div className="soha-alert-bubble">
          <div className="soha-msg-meta"><Siren size={14} /><span>هشدار پایش شبکه</span><bdi>{clock.format(entry.time)}</bdi></div>
          <p>{entry.text}</p>
          {canVoice && <button type="button" className="soha-replay" onClick={onSpeak} title="پخش دوبارهٔ صدا"><Volume2 size={14} /> پخش دوباره</button>}
        </div>
      </div>
    );
  }
  const mine = entry.role === "user";
  return (
    <div className={"soha-msg " + (mine ? "is-user" : "is-soha")}>
      {!mine && <span className="soha-msg-avatar" aria-hidden="true"><Sparkles size={14} /></span>}
      <div className="soha-bubble">
        <div className="soha-msg-meta">{mine ? "شما" : "سیناپس"}<bdi>{clock.format(entry.time)}</bdi></div>
        <p>{entry.text}</p>
        {!mine && canVoice && (
          <button type="button" className="soha-replay is-quiet" onClick={onSpeak} title="پخش صوتی پاسخ" aria-label="پخش صوتی پاسخ">
            <Volume2 size={13} />
          </button>
        )}
      </div>
    </div>
  );
}

export default function Synapse() {
  const [entries, setEntries] = useState<Entry[]>(restore);
  const [snapshot, setSnapshot] = useState<Snapshot | null>(null);
  const [offline, setOffline] = useState(false);
  const [tab, setTab] = useState<"chat" | "alarms">("chat");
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
    if (el) el.scrollTop = el.scrollHeight;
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
      append({ time: Date.now(), role: "soha", text: reply });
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
          if (old === state) continue;
          if (state === "above" || state === "below") {
            updates.push({ time, role: "alert", text: `هشدار خروج از باند · ${summary(f, true)}` });
          } else if (state === "inside" && (old === "above" || old === "below")) {
            updates.push({ time, role: "alert", text: `بازگشت به باند · ${summary(f)}` });
          } else {
            updates.push({ time, role: "log", text: summary(f) });
          }
        }
        latest.current = s;
        setSnapshot(s);
        setOffline(false);
        if (updates.length) append(...updates);
        const alerts = updates.filter((x) => x.role === "alert");
        if (alerts.length) speak(alerts.map((x) => x.text).join(" "));
      } catch {
        if (controller.signal.aborted) return;
        latest.current = null;
        setSnapshot(null);
        setOffline(true);
        if (!failed) append({ time: Date.now(), role: "log", text: "دریافت اطلاعات پایش ناموفق بود. اتصال یا دسترسی API بررسی می‌شود." });
        failed = true;
      } finally {
        if (!controller.signal.aborted) timer = window.setTimeout(poll, document.hidden ? 45000 : 15000);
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
      if ("speechSynthesis" in window) speak("صدای سیناپس فعال شد.", { force: true });
      else setNotice("مرورگر شما از پخش صدای گفتار پشتیبانی نمی‌کند.");
    } else {
      stopSpeech();
    }
  }

  function download() {
    const a = document.createElement("a");
    a.href = URL.createObjectURL(new Blob([entries.map((e) => JSON.stringify(e)).join("\n")], { type: "application/x-ndjson" }));
    a.download = `synapse-${Date.now()}.jsonl`;
    a.click();
    window.setTimeout(() => URL.revokeObjectURL(a.href), 1000);
  }

  function clearAll() {
    if (!window.confirm("تمام پیام‌ها، هشدارها و رویدادهای این نشست پاک شوند؟")) return;
    stopSpeech();
    setEntries([]);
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
  const sessionAlerts = entries.filter((e) => e.role === "alert").slice().reverse();
  const logs = entries.filter((e) => e.role === "log").slice().reverse();
  const episodeRows = (snapshot?.items ?? [])
    .flatMap((f) => f.events.map((ev) => ({ feed: f, ev })))
    .sort((a, b) => b.ev.start - a.ev.start);

  const replay = (text: string) => speak(text, { force: true, interrupt: true });

  return (
    <section className={"soha" + (alarm ? " is-alarm" : "")} data-phase={phase} lang="fa" aria-label="سیناپس، دستیار پایش شبکه">
      <div className="soha-stage">
        <header className="soha-top">
          <div className="soha-brand">
            <span className="soha-brand-mark"><AudioLines size={22} /></span>
            <div>
              <small>NETWORK INTELLIGENCE</small>
              <strong>شبکهٔ شاد و روبیکا</strong>
            </div>
          </div>
          <span className={"soha-status " + (alarm ? "is-alarm" : complete ? "is-live" : "is-offline")} role="status">
            <i className="soha-status-dot" />
            {(listening || speaking) && <span className="soha-eq" aria-hidden="true"><b /><b /><b /><b /></span>}
            <span>{mode}</span>
          </span>
        </header>

        <div className="soha-orb">
          <SynapseCore phase={phase} alarm={alarm} sample={sample} />
          <button
            type="button"
            className={"soha-mic" + (listening ? " is-on" : "")}
            onClick={listen}
            aria-pressed={listening}
            aria-label={listening ? "توقف شنیدن" : "گفت‌وگوی صوتی با سیناپس"}
            title={listening ? "توقف شنیدن" : "برای صحبت لمس کنید"}
          >
            {listening ? <Square size={22} /> : <Mic size={26} />}
          </button>
        </div>

        <div className="soha-ident">
          <h1 dir="ltr">SYNAPSE</h1>
          <p><AudioLines size={17} />{phase === "idle" ? "برای صحبت با سیناپس، میکروفون را لمس کنید" : interim || mode}</p>
        </div>

        <div className="soha-signals">
          {snapshot?.items.map((f) => <Signal key={f.id} feed={f} />)}
          {!snapshot?.items.length && (
            <div className="soha-signal-empty">
              <WifiOff size={17} />
              <span dir="rtl">{offline ? "پایش در دسترس نیست؛ در حال تلاش مجدد…" : "در انتظار پاسخ پایش شبکه…"}</span>
            </div>
          )}
        </div>

        <div className={"soha-banner " + (alarm ? "is-alarm" : complete ? "is-ok" : "is-offline")} role="status" aria-live="polite">
          {alarm ? (
            <>
              <span className="soha-beacon is-alarm"><Siren size={18} /></span>
              <div className="soha-banner-copy">
                <strong>هشدار فعال · خروج از باند مرجع</strong>
                <p>{activeAlarms.map((f) => summary(f)).join(" | ")}</p>
              </div>
              <button type="button" className="soha-banner-btn" onClick={() => setTab("alarms")}>
                <BellRing size={15} /> مرکز هشدار
              </button>
            </>
          ) : offline ? (
            <>
              <span className="soha-beacon is-offline"><WifiOff size={18} /></span>
              <div className="soha-banner-copy">
                <strong>ارتباط با پایش قطع است</strong>
                <p>در حال تلاش مجدد برای دریافت داده از سرور…</p>
              </div>
            </>
          ) : !complete ? (
            <><Info size={20}/><strong>{snapshot ? "برای ارزیابی هر دو سیگنال به داده و باند مرجع تازه نیاز است." : "در انتظار نخستین پاسخ پایش"}</strong></>
          ) : (
            <>
              <span className="soha-beacon is-ok"><ShieldCheck size={18} /></span>
              <div className="soha-banner-copy">
                <strong>{snapshot ? "همهٔ سیگنال‌ها داخل باند مرجع هستند" : "در انتظار نخستین پاسخ پایش"}</strong>
                <p>{snapshot ? "رصد زنده ادامه دارد؛ هر خروج از باند این‌جا نوشته و صدا می‌شود." : "به محض رسیدن داده، وضعیت ترافیک و سشن‌ها این‌جا نمایش داده می‌شود."}</p>
              </div>
            </>
          )}
        </div>
      </div>

      <section className="soha-room" dir="rtl">
        <header className="soha-room-head">
          <div className="soha-avatar" aria-hidden="true"><Sparkles size={20} /></div>
          <div className="soha-who">
            <strong>سیناپس <small>· دستیار هوشمند پایش</small></strong>
            <span className={"soha-conn" + (online ? " is-on" : "")}>
              <i />{online ? "متصل به پایش زندهٔ شبکه" : offline ? "قطع ارتباط با پایش" : "در حال اتصال…"}
            </span>
          </div>
          <button
            type="button"
            className="soha-sound"
            aria-pressed={voice}
            onClick={toggleVoice}
            title={voice ? "خاموش کردن پخش صوتی" : "روشن کردن پخش صوتی"}
            aria-label={voice ? "خاموش کردن پخش صوتی" : "روشن کردن پخش صوتی"}
          >
            {voice ? <Volume2 size={17} /> : <VolumeX size={17} />}
            <span>{voice ? "صدا روشن" : "صدا خاموش"}</span>
          </button>
        </header>

        <div className="soha-tabs" role="group" aria-label="بخش‌های سیناپس">
          <button type="button" aria-pressed={tab === "chat"} onClick={() => setTab("chat")}>
            <MessagesSquare size={16} /> گفت‌وگو
          </button>
          <button type="button" aria-pressed={tab === "alarms"} onClick={() => setTab("alarms")}>
            <BellRing size={16} /> مرکز هشدار
            {activeAlarms.length > 0 && <span className="soha-badge">{toFa(activeAlarms.length)}</span>}
          </button>
          <div className="soha-tab-actions">
            <button type="button" title="دریافت گزارش JSONL" aria-label="دریافت گزارش" disabled={!entries.length} onClick={download}><Download size={16} /></button>
            <button type="button" title="پاک کردن تاریخچهٔ این نشست" aria-label="پاک کردن تاریخچه" disabled={!entries.length} onClick={clearAll}><Trash2 size={16} /></button>
          </div>
        </div>

        {voice && audioLocked && (
          <div className="soha-unlock" role="status">
            <Volume2 size={15} />
            <span>برای پخش صوتی هشدارها، یک‌بار روی صفحه کلیک کنید.</span>
            <button type="button" onClick={() => { unlocked.current = true; setAudioLocked(false); pumpRef.current(); }}>فعال‌سازی صدا</button>
          </div>
        )}
        {notice && <div className="soha-notice" role="status"><Info size={15} /><span>{notice}</span></div>}

        {tab === "chat" ? (
          <>
            <div className="soha-messages" ref={messages} role="log" aria-live="polite" aria-label="گفت‌وگوی شما با سیناپس">
              <div className="soha-intro">
                <div className="soha-intro-head">
                  <span className="soha-intro-avatar"><Sparkles size={16} /></span>
                  <div><strong>از آخرین نمونه چه تغییری کرده؟</strong><small>{snapshot ? `آخرین بررسی · ${clock.format(snapshot.now)} تهران` : offline ? "قطع ارتباط" : "در حال اتصال"}</small></div>
                </div>
                {snapshot?.items.length ? <>
                  {snapshot.items.map(f => <p className="synapse-change" key={f.id}>{change(f, snapshot.step)}</p>)}
                  <button className="synapse-report" onClick={() => replay(answer("تغییرات", snapshot))}><Volume2 size={16}/>شنیدن خلاصه</button>
                </> : <p>{GREETING}</p>}
              </div>
              {chatEntries.map((e, i) => (
                <ChatMessage key={`${e.time}-${i}`} entry={e} canVoice={voice} onSpeak={() => replay(e.text)} />
              ))}
              {thinking && (
                <div className="soha-msg is-soha">
                  <span className="soha-msg-avatar" aria-hidden="true"><Sparkles size={14} /></span>
                  <div className="soha-bubble soha-typing" aria-label="سیناپس در حال بررسی داده‌هاست"><i /><i /><i /></div>
                </div>
              )}
            </div>

            {listening && (
              <div className="soha-live" role="status">
                <span className="soha-live-dot" />
                <span>در حال شنیدن…</span>
                {interim && <b>«{interim}»</b>}
              </div>
            )}

            <div className="soha-prompts" aria-label="پرسش‌های پیشنهادی">
              {PROMPTS.map((q) => <button type="button" key={q} disabled={thinking} onClick={() => send(q)}>{q}</button>)}
            </div>

            <form className="soha-composer" onSubmit={(e) => { e.preventDefault(); send(draft); textInput.current?.focus(); }}>
              <button
                type="button"
                className={"soha-composer-mic" + (listening ? " is-on" : "")}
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
                aria-label="پیام شما به سیناپس"
              />
              <button type="submit" className="soha-send" disabled={!draft.trim() || thinking} aria-label="ارسال پیام" title="ارسال">
                <Send size={17} />
              </button>
            </form>
            <p className="soha-foot">پاسخ‌ها از دادهٔ زندهٔ پایش ساخته می‌شوند · برای پرسش آزاد هنوز مدل زبانی متصل نشده است</p>
          </>
        ) : (
          <div className="soha-alarms" role="log" aria-live="polite" aria-label="مرکز هشدار سیناپس">
            <section className="soha-panel">
              <h3>
                <span className="soha-panel-icon is-coral"><Siren size={15} /></span>
                هشدارهای فعال
                {activeAlarms.length > 0 && <span className="soha-count">{toFa(activeAlarms.length)}</span>}
              </h3>
              {!snapshot ? (
                <p className="soha-empty">{offline ? "ارتباط با پایش قطع است؛ به محض برقراری دوباره، وضعیت هشدارها این‌جا به‌روز می‌شود." : "در انتظار پاسخ پایش برای بررسی وضعیت هشدارها…"}</p>
              ) : !alarm && !complete ? (
                <p className="soha-empty">وضعیت هر دو سیگنال قابل تأیید نیست. داده یا باند مرجع ناقص است.</p>
              ) : activeAlarms.length === 0 ? (
                <div className="soha-calm">
                  <span className="soha-calm-icon"><ShieldCheck size={20} /></span>
                  <div>
                    <strong>همهٔ سیگنال‌ها داخل باند مرجع هستند</strong>
                    <p>اگر وضعیتی خارج از باند شود، همین‌جا به‌صورت متنی و صوتی اعلام می‌شود.</p>
                  </div>
                </div>
              ) : activeAlarms.map((f) => {
                const p = current(f);
                if (!p) return null;
                return (
                  <article className="soha-alarm-card" key={f.id}>
                    <span className="soha-alarm-icon"><Siren size={18} /></span>
                    <div className="soha-alarm-body">
                      <strong>{name(f)} · {STATE_TEXT[p.state] ?? p.state}</strong>
                      <p>
                        {format(f, p.value)} در <bdi>{clock.format(p.raw ?? p.t)}</bdi>
                        {p.lo != null && p.hi != null && <> · باند مرجع <bdi dir="ltr">{format(f, p.lo)} – {format(f, p.hi)}</bdi></>}
                      </p>
                    </div>
                    <button type="button" className="soha-replay" onClick={() => replay(summary(f, true))} title="پخش صوتی هشدار" aria-label="پخش صوتی هشدار"><Volume2 size={15} /></button>
                  </article>
                );
              })}
            </section>

            <section className="soha-panel">
              <h3>
                <span className="soha-panel-icon is-blue"><BellRing size={15} /></span>
                اعلام‌های این نشست
                {sessionAlerts.length > 0 && <span className="soha-count">{toFa(sessionAlerts.length)}</span>}
              </h3>
              {sessionAlerts.length === 0 ? (
                <p className="soha-empty">هنوز خروج یا بازگشتی در این نشست ثبت نشده است. هشدارها هنگام باز بودن سیناپس ثبت می‌شوند.</p>
              ) : sessionAlerts.slice(0, 8).map((e, i) => (
                <article className="soha-log-row is-alert" key={`${e.time}-${i}`}>
                  <span className="soha-log-dot" />
                  <div><strong>{e.text}</strong><small><bdi>{clock.format(e.time)}</bdi></small></div>
                  <button type="button" className="soha-replay is-quiet" onClick={() => replay(e.text)} title="پخش دوباره" aria-label="پخش دوباره"><Volume2 size={14} /></button>
                </article>
              ))}
            </section>

            <section className="soha-panel">
              <h3><span className="soha-panel-icon is-violet"><Activity size={15} /></span> رخدادهای ثبت‌شدهٔ پایش · یک ساعت اخیر</h3>
              {episodeRows.length === 0 ? (
                <p className="soha-empty">{snapshot ? "در بازهٔ یک ساعت اخیر رخداد عبور از باندی ثبت نشده است." : "پس از دریافت داده، رخدادهای ثبت‌شده این‌جا نمایش داده می‌شوند."}</p>
              ) : episodeRows.slice(0, 8).map(({ feed, ev }, i) => (
                <article className="soha-episode" key={`${feed.id}-${ev.start}-${i}`}>
                  <span className={"soha-episode-side is-" + ev.side}>{ev.side === "above" ? "بالا" : "پایین"}</span>
                  <div>
                    <strong>{name(feed)} · {SIDE_TEXT[ev.side]} در <bdi>{clock.format(ev.start)}</bdi></strong>
                    <small>
                      {ev.end === "open" ? "هنوز باز است" : ev.returned != null ? `بازگشت در ${clock.format(ev.returned)}` : ev.end === "gap" ? "با وقفه در داده بسته شد" : "عبور به سمت دیگر باند"}
                      {" · "}{toFa(ev.count)} اسلات · اوج <bdi dir="ltr">{format(feed, ev.peak)}</bdi>
                    </small>
                  </div>
                  <button
                    type="button"
                    className="soha-replay is-quiet"
                    onClick={() => replay(episodeText(feed, ev))}
                    title="پخش صوتی این رخداد"
                    aria-label="پخش صوتی این رخداد"
                  >
                    <Volume2 size={14} />
                  </button>
                </article>
              ))}
            </section>

            <section className="soha-panel">
              <h3><span className="soha-panel-icon is-slate"><Clock3 size={15} /></span> رویدادنگار سیستم</h3>
              {logs.length === 0 ? (
                <p className="soha-empty">رخدادی در رویدادنگار این نشست ثبت نشده است.</p>
              ) : logs.slice(0, 12).map((e, i) => (
                <article className="soha-log-row" key={`${e.time}-${i}`}>
                  <span className="soha-log-dot is-muted" />
                  <div><strong>{e.text}</strong><small><bdi>{clock.format(e.time)}</bdi></small></div>
                </article>
              ))}
            </section>

            <div className="soha-alarm-tools">
              <button
                type="button"
                className="soha-test"
                onClick={() => replay("این صدای سیناپس است. هشدارهای شبکه با این صدا پخش می‌شوند.")}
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
