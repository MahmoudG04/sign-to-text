// Sign to Text – the main web app.
// Camera -> MediaPipe hand points -> our model -> smoothed letter -> typed text -> send
// (big subtitle on the video, spoken out loud, copied for the meeting chat).
// Plus: J/Z by movement, word suggestions, two-way captions and a meeting view.
import { loadVision, createHandLandmarker, loadModel, handFeatures, predict, argmax, HAND_CONNECTIONS } from "./common.js";
import { WORDS } from "./words.js";
import { MotionDetector } from "./motion.js";
import { Captions } from "./captions.js";
import { GUIDE } from "./guide.js";

const $ = (id) => document.getElementById(id);
const video = $("video");
const view = $("view");
const ctx = view.getContext("2d");
const work = document.createElement("canvas");      // mirrored frame that MediaPipe looks at
const workCtx = work.getContext("2d");

const PHRASES = ["Yes", "No", "Hello", "Thank you", "Can you repeat that?", "Give me a moment",
                 "I agree", "I have a question", "Sorry, my camera froze", "Goodbye"];

// ---------------- settings (remembered in this browser) ----------------
const STORE_KEY = "signToText.settings.v1";
const settings = {};
const formats = {
  hold: (v) => `${v.toFixed(1)} s`,
  threshold: (v) => `${Math.round(v * 100)}%`,
  smooth: (v) => `${v}`,
  autosend: (v) => (v === 0 ? "off" : `${v} s`),
  captionSize: (v) => `${v.toFixed(1)}×`,
};
const settingIds = ["hold", "threshold", "smooth", "autosend", "captionSize",
                    "repeatOn", "motionOn", "voiceOn", "copyOn", "theirOnVideo"];
let saved = {};
try { saved = JSON.parse(localStorage.getItem(STORE_KEY) || "{}"); } catch (e) { saved = {}; }
function saveSettings() { try { localStorage.setItem(STORE_KEY, JSON.stringify(settings)); } catch (e) { /* private mode */ } }
for (const id of settingIds) {
  const input = $(id), out = $(id + "Out");
  input.dataset.default = input.type === "checkbox" ? String(input.checked) : input.value;
  if (id in saved) { if (input.type === "checkbox") input.checked = !!saved[id]; else input.value = saved[id]; }
  const update = () => {
    settings[id] = input.type === "checkbox" ? input.checked : parseFloat(input.value);
    if (out && formats[id]) out.textContent = formats[id](settings[id]);
    saveSettings();
  };
  input.addEventListener("input", update);
  update();
}
$("resetBtn").onclick = () => {
  for (const id of settingIds) {
    const input = $(id);
    if (input.type === "checkbox") input.checked = input.dataset.default === "true"; else input.value = input.dataset.default;
    input.dispatchEvent(new Event("input"));
  }
};

// ---------------- state ----------------
let model, landmarker;
let text = "";
let probHistory = [];             // model probabilities of recent frames (null = no hand)
let subtitle = null;              // { text, until } – last sent message shown big on the video
let sentLog = [];                 // [{ time, text, li }]
let lastSent = null;              // for Undo
let lastTyped = null;             // { letter, time } – lets J/Z replace an I/D typed just before
let lastHandTime = performance.now();
let uncertainSince = null;
let lastVideoTime = -1;
let fps = 0, lastFrame = performance.now();
let theirLatest = { text: "", until: 0 };
const motion = new MotionDetector();

// ---------------- typing ----------------
// A letter is typed after being held for `hold` seconds. Then it's blocked until the sign
// changes or the hand leaves. With "hold longer to repeat", holding 1.5x longer types it again.
const typer = { current: null, since: 0, blocked: null, blockedAt: 0 };
function typerUpdate(letter, now) {
  if (letter === null) { typer.current = null; typer.blocked = null; return { progress: 0, repeat: false }; }
  if (letter !== typer.current) {
    typer.current = letter; typer.since = now;
    if (letter !== typer.blocked) typer.blocked = null;
  }
  if (letter === typer.blocked) {
    if (!settings.repeatOn || letter === "space") return { progress: 0, repeat: false };
    const p = (now - typer.blockedAt) / (settings.hold * 1500);
    if (p >= 1) { applySign(letter, now); typer.blockedAt = now; return { progress: 1, repeat: true }; }
    return { progress: p, repeat: true };
  }
  const p = (now - typer.since) / (settings.hold * 1000);
  if (p >= 1) { applySign(letter, now); typer.blocked = letter; typer.blockedAt = now; return { progress: 1, repeat: false }; }
  return { progress: p, repeat: false };
}

function applySign(sign, now = performance.now()) {
  if (sign === "space") addSpace();
  else if (sign === "del") deleteLast();
  else { text += sign; lastTyped = { letter: sign, time: now }; }
  render();
}
function addSpace() { if (text && !text.endsWith(" ")) text += " "; render(); }
function deleteLast() { text = text.slice(0, -1); render(); }
function clearText() { text = ""; typer.current = null; typer.blocked = null; render(); }

// J and Z from movement. If an I (for J) or D/G/X/L (for Z) was typed in the last
// 2.5 seconds, it was the start of the movement, so it gets replaced.
const MOTION_REPLACES = { J: ["I", "Y"], Z: ["D", "G", "X", "L"] };
function applyMotionLetter(letter, now) {
  const recent = lastTyped && now - lastTyped.time < 2500 && text.endsWith(lastTyped.letter);
  if (recent && MOTION_REPLACES[letter].includes(lastTyped.letter)) text = text.slice(0, -1);
  text += letter;
  lastTyped = { letter, time: now };
  typer.blocked = typer.current; typer.blockedAt = now;     // don't type the still shape right after
  render();
}

// J and Z are signed with movement. When movement detection is on, the model's guesses
// for J and Z from a still picture are ignored (a still I is I, a still D is D);
// J and Z are only typed when motion.js sees the movement.
function stillOnly(probs) {
  if (!settings.motionOn) return probs;
  const out = Float32Array.from(probs);
  let total = 0;
  model.labels.forEach((l, i) => { if (l === "J" || l === "Z") out[i] = 0; total += out[i]; });
  if (total > 0) for (let i = 0; i < out.length; i++) out[i] /= total;
  return out;
}

// Average the model's probabilities over the last N frames (steadier than counting votes).
function smoothed() {
  const frames = probHistory.filter(Boolean);
  if (frames.length < Math.max(3, Math.floor(settings.smooth / 2))) return { letter: null, probs: null };
  const avg = new Float32Array(frames[0].length);
  for (const p of frames) for (let i = 0; i < avg.length; i++) avg[i] += p[i] / frames.length;
  const best = argmax(avg);
  return { letter: avg[best] >= settings.threshold ? model.labels[best] : null, probs: avg };
}

// ---------------- word suggestions ----------------
function currentWord() { const parts = text.split(" "); return parts[parts.length - 1]; }
function suggestions() {
  const prefix = currentWord();
  if (!prefix) return [];
  const out = [];
  for (const w of WORDS) {
    if (w.length > prefix.length && w.startsWith(prefix)) out.push(w);
    if (out.length === 3) break;
  }
  return out;
}
function pickSuggestion(i) {
  const s = suggestions()[i];
  if (!s) return;
  text = text.slice(0, text.length - currentWord().length) + s + " ";
  render();
}

// ---------------- speaking, sending, undo ----------------
function speak(t) {
  if (!t || !("speechSynthesis" in window)) return;
  window.speechSynthesis.cancel();
  const u = new SpeechSynthesisUtterance(t.toLowerCase());
  u.lang = "en-US";
  u.onstart = () => captions.pause();       // don't caption our own voice
  u.onend = () => captions.resume();
  u.onerror = () => captions.resume();
  window.speechSynthesis.speak(u);
}
function send(message = text) {
  const t = message.trim();
  if (!t) return;
  const now = new Date();
  subtitle = { text: t, until: performance.now() + Math.max(4000, t.length * 250) };
  if (settings.voiceOn) speak(t);
  if (settings.copyOn && navigator.clipboard) navigator.clipboard.writeText(t).catch(() => {});
  const li = addListItem($("history"), now, t);
  const entry = { time: now, text: t, li };
  sentLog.push(entry);
  if (message === text) {
    lastSent = { entry, until: performance.now() + 15000 };
    $("undoBtn").hidden = false;
    clearText();
  }
}
function undoSend() {
  if (!lastSent || performance.now() > lastSent.until) return;
  const { entry } = lastSent;
  window.speechSynthesis && window.speechSynthesis.cancel();
  entry.li.remove();
  sentLog = sentLog.filter((e) => e !== entry);
  text = entry.text + (entry.text.endsWith(" ") ? "" : " ");
  subtitle = null;
  lastSent = null;
  $("undoBtn").hidden = true;
  render();
}
function addListItem(list, time, t) {
  const li = document.createElement("li");
  const tm = document.createElement("time");
  tm.textContent = time.toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" });
  const span = document.createElement("span");
  span.textContent = t;
  li.append(tm, span);
  list.prepend(li);
  return li;
}
function saveTranscript() {
  const mine = sentLog.map((m) => ({ time: m.time, who: "Me", text: m.text }));
  const theirs = theirLog.map((m) => ({ time: m.time, who: "Others", text: m.text }));
  const lines = [...mine, ...theirs].sort((a, b) => a.time - b.time)
    .map((m) => `[${m.time.toLocaleTimeString()}] ${m.who}: ${m.text}`).join("\n");
  const blob = new Blob([lines || "(no messages yet)"], { type: "text/plain" });
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = `transcript-${new Date().toISOString().slice(0, 16).replace(":", "-")}.txt`;
  a.click();
}

// ---------------- two-way captions ----------------
let theirLog = [];
const captions = new Captions({
  onFinal: (t) => {
    const time = new Date();
    theirLog.push({ time, text: t });
    addListItem($("theirList"), time, t);
    theirLatest = { text: t, until: performance.now() + 6000 };
  },
  onInterim: (t) => {
    $("theirInterim").textContent = t;
    if (t) theirLatest = { text: t, until: performance.now() + 3000 };
  },
  onState: (s) => {
    const btn = $("listenBtn");
    const messages = {
      listening: "", off: "",
      "no-mic": "Microphone blocked. Allow it in the address bar, then try again.",
      network: "Captions need an internet connection.",
      "not-supported": "This browser has no speech recognition. Use Chrome or Edge.",
    };
    if (s in messages && messages[s]) $("captionHelp").textContent = messages[s];
    const on = s === "listening" || (captions.wanted && s !== "off" && s !== "no-mic" && s !== "not-supported");
    btn.textContent = on ? "Stop captions" : "Start captions";
    btn.classList.toggle("on", on);
  },
});
$("listenBtn").onclick = () => (captions.wanted ? captions.stop() : captions.start($("lang").value));
$("lang").onchange = () => { if (captions.wanted) { captions.stop(); captions.start($("lang").value); } };
if (!captions.supported) $("captionHelp").textContent = "This browser has no speech recognition. Use Chrome or Edge.";

// ---------------- UI ----------------
function render() {
  const s = $("sentence");
  s.textContent = text;
  const cursor = document.createElement("span");
  cursor.className = "cursor"; cursor.textContent = "|";
  s.appendChild(cursor);
  const box = $("suggestions");
  box.innerHTML = "";
  suggestions().forEach((w, i) => {
    const b = document.createElement("button");
    const k = document.createElement("kbd");
    k.textContent = i + 1;
    b.append(k, " " + w);
    b.onclick = () => pickSuggestion(i);
    box.appendChild(b);
  });
}
$("sendBtn").onclick = () => send();
$("undoBtn").onclick = undoSend;
$("spaceBtn").onclick = addSpace;
$("delBtn").onclick = deleteLast;
$("clearBtn").onclick = clearText;
$("speakBtn").onclick = () => speak(text);
$("saveBtn").onclick = saveTranscript;
$("meetingBtn").onclick = () => {
  const on = document.body.classList.toggle("meeting");
  $("meetingBtn").textContent = on ? "Exit meeting view" : "Meeting view";
  $("meetingBtn").classList.toggle("on", on);
};
for (const p of PHRASES) {
  const b = document.createElement("button");
  b.textContent = p;
  b.onclick = () => send(p.toUpperCase());
  $("phrases").appendChild(b);
}
const guideEls = {};
for (const [sign, desc] of Object.entries(GUIDE)) {
  const d = document.createElement("div");
  const b = document.createElement("b");
  b.textContent = sign.length > 1 ? sign : sign;
  d.append(b, desc);
  $("guide").appendChild(d);
  guideEls[sign] = d;
}
let activeGuide = null;
function highlightGuide(sign) {
  if (activeGuide === sign) return;
  if (activeGuide && guideEls[activeGuide]) guideEls[activeGuide].classList.remove("active");
  if (sign && guideEls[sign]) guideEls[sign].classList.add("active");
  activeGuide = sign;
}
document.addEventListener("keydown", (e) => {
  if (e.target.tagName === "INPUT" || e.target.tagName === "SELECT") return;
  if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === "z") { e.preventDefault(); undoSend(); return; }
  if (e.metaKey || e.ctrlKey || e.altKey) return;
  if (e.key === "Enter") { e.preventDefault(); send(); }
  else if (e.key === "Backspace") { e.preventDefault(); deleteLast(); }
  else if (e.key === "Escape") clearText();
  else if (e.key === " ") { e.preventDefault(); addSpace(); }
  else if (["1", "2", "3"].includes(e.key)) pickSuggestion(parseInt(e.key) - 1);
  else if (/^[a-z]$/i.test(e.key)) { text += e.key.toUpperCase(); render(); }
});

// ---------------- drawing on the video ----------------
function drawHand(landmarks) {
  const w = view.width, h = view.height, lw = Math.max(2, w / 320);
  ctx.strokeStyle = "rgba(255,255,255,.85)"; ctx.lineWidth = lw;
  for (const [a, b] of HAND_CONNECTIONS) {
    ctx.beginPath();
    ctx.moveTo(landmarks[a].x * w, landmarks[a].y * h);
    ctx.lineTo(landmarks[b].x * w, landmarks[b].y * h);
    ctx.stroke();
  }
  ctx.fillStyle = "#ff5a5a";
  for (const p of landmarks) { ctx.beginPath(); ctx.arc(p.x * w, p.y * h, lw * 1.5, 0, Math.PI * 2); ctx.fill(); }
}
function drawTrail(now) {
  const tr = motion.lastTrail;
  if (!tr || now > tr.until || tr.points.length < 2) return;
  ctx.strokeStyle = "rgba(74, 222, 128, .9)"; ctx.lineWidth = Math.max(4, view.width / 160);
  ctx.lineCap = "round"; ctx.lineJoin = "round";
  ctx.beginPath();
  ctx.moveTo(tr.points[0].x, tr.points[0].y);
  for (const p of tr.points.slice(1)) ctx.lineTo(p.x, p.y);
  ctx.stroke();
}
function wrapLines(t, maxWidth, maxLines) {
  const words = t.split(" "), lines = [];
  let line = "";
  for (const word of words) {
    const test = line ? line + " " + word : word;
    if (ctx.measureText(test).width > maxWidth && line) { lines.push(line); line = word; } else line = test;
  }
  if (line) lines.push(line);
  return lines.slice(-maxLines);
}
// Text drawn on the video itself, so it shows when the tab is shared in a meeting.
function drawOverlay(letter, countdownLeft) {
  const w = view.width, h = view.height, now = performance.now();
  const unit = (w / 640) * settings.captionSize;

  ctx.font = `600 ${Math.round(13 * w / 640)}px system-ui, sans-serif`;
  ctx.textBaseline = "middle"; ctx.textAlign = "left";
  ctx.fillStyle = "rgba(0,0,0,.5)"; ctx.fillRect(0, 0, w, 24 * w / 640);
  ctx.fillStyle = "#fff";
  ctx.fillText(`${fps.toFixed(0)} FPS  ·  ${letter ? "letter " + letter : "show your hand"}`, 10, 12 * w / 640);

  if (settings.theirOnVideo && theirLatest.text && now < theirLatest.until) {
    ctx.font = `500 ${Math.round(16 * unit)}px system-ui, sans-serif`;
    const lines = wrapLines("They: " + theirLatest.text, w - 40, 2);
    const top = 30 * w / 640, lh = 22 * unit;
    ctx.fillStyle = "rgba(0,0,0,.55)"; ctx.fillRect(0, top, w, 10 + lines.length * lh);
    ctx.fillStyle = "#cfe3ff"; ctx.textAlign = "center";
    lines.forEach((l, i) => ctx.fillText(l, w / 2, top + 5 + lh / 2 + i * lh));
  }

  const showSub = subtitle && now < subtitle.until;
  const live = text.trim();
  if (!showSub && !live) return;
  ctx.font = `700 ${Math.round(26 * unit)}px system-ui, sans-serif`;
  const lh = 34 * unit;
  const lines = showSub ? wrapLines(subtitle.text, w - 40, 3) : wrapLines(live + "_", w - 40, 2);
  const extra = !showSub && countdownLeft !== null ? 22 * unit : 0;
  const boxH = 18 * unit + lines.length * lh + extra;
  ctx.fillStyle = showSub ? "rgba(0,0,0,.8)" : "rgba(0,0,0,.5)";
  ctx.fillRect(0, h - boxH, w, boxH);
  ctx.fillStyle = showSub ? "#ffe66b" : "#ffffff"; ctx.textAlign = "center";
  lines.forEach((l, i) => ctx.fillText(l, w / 2, h - boxH + 9 * unit + lh / 2 + i * lh));
  if (extra) {
    ctx.font = `500 ${Math.round(14 * unit)}px system-ui, sans-serif`;
    ctx.fillStyle = "#ffb347";
    ctx.fillText(`Sending in ${Math.ceil(countdownLeft)}…`, w / 2, h - 13 * unit);
  }
  ctx.textAlign = "left";
}

// ---------------- hints ----------------
function handHint(lms, now) {
  if (!lms) return now - lastHandTime > 1500 ? "Show your hand to the camera." : "";
  let minX = 1, minY = 1, maxX = 0, maxY = 0;
  for (const p of lms) { minX = Math.min(minX, p.x); maxX = Math.max(maxX, p.x); minY = Math.min(minY, p.y); maxY = Math.max(maxY, p.y); }
  if (minX < 0.01 || minY < 0.01 || maxX > 0.99 || maxY > 0.99) return "Keep your whole hand inside the picture.";
  if ((maxX - minX) * (maxY - minY) < 0.012) return "Move your hand a little closer to the camera.";
  if (uncertainSince && now - uncertainSince > 2500) return "Not sure which letter. Hold the sign steady, or check the alphabet guide.";
  return "";
}

// ---------------- main loop ----------------
function loop() {
  requestAnimationFrame(loop);
  if (video.readyState < 2 || video.currentTime === lastVideoTime) return;
  lastVideoTime = video.currentTime;

  const w = video.videoWidth, h = video.videoHeight;
  if (work.width !== w || work.height !== h) { work.width = w; work.height = h; view.width = w; view.height = h; }
  workCtx.save(); workCtx.translate(w, 0); workCtx.scale(-1, 1);       // mirror like a selfie,
  workCtx.drawImage(video, 0, 0, w, h); workCtx.restore();             // same as cv2.flip in Python
  ctx.drawImage(work, 0, 0);

  const now = performance.now();
  const result = landmarker.detectForVideo(work, now);
  let raw = null, conf = 0, lms = null;
  if (result.landmarks && result.landmarks.length) {
    lms = result.landmarks[0];
    const probs = stillOnly(predict(model, handFeatures(lms, w, h, model.useZ)));
    const best = argmax(probs);
    raw = model.labels[best]; conf = probs[best];
    probHistory.push(probs);
    lastHandTime = now;
  } else {
    probHistory.push(null);
    motion.reset();
  }
  while (probHistory.length > settings.smooth) probHistory.shift();

  const { letter, probs: avg } = smoothed();
  let motionHit = null;
  if (lms && settings.motionOn) {
    motionHit = motion.update(lms, w, h, raw, now);
    if (motionHit) applyMotionLetter(motionHit, now);
  }
  const hold = motionHit ? { progress: 1, repeat: false } : typerUpdate(letter, now);
  if (lms && !letter) uncertainSince = uncertainSince || now; else uncertainSince = null;

  // auto-send with a visible countdown (raise your hand to cancel)
  let countdownLeft = null;
  if (settings.autosend > 0 && text.trim() && !lms) {
    const away = (now - lastHandTime) / 1000;
    if (away >= settings.autosend) send();
    else if (away > 1) countdownLeft = settings.autosend - away;
  }
  if (lastSent && now > lastSent.until) { lastSent = null; $("undoBtn").hidden = true; }

  fps = 0.9 * fps + 0.1 * (1000 / Math.max(now - lastFrame, 1));
  lastFrame = now;
  if (lms) drawHand(lms);
  drawTrail(now);
  drawOverlay(letter, countdownLeft);

  // side panel
  const shown = motionHit || letter;
  const L = $("letter");
  L.textContent = shown ? (shown === "space" ? "␣" : shown === "del" ? "⌫" : shown) : (raw ? "?" : "–");
  L.classList.toggle("unsure", !shown && !!raw);
  L.classList.toggle("motion", !!motionHit);
  $("confText").textContent = raw ? `${raw} ${Math.round(conf * 100)}%` : "";
  $("confMeter").firstElementChild.style.width = `${Math.round(conf * 100)}%`;
  $("holdMeter").firstElementChild.style.width = `${Math.round(Math.min(hold.progress, 1) * 100)}%`;
  $("holdMeter").classList.toggle("repeat", hold.repeat);
  $("holdText").textContent = hold.repeat && hold.progress > 0 ? "(again)" : "";
  if (avg) {
    const order = [...avg.keys()].sort((a, b) => avg[b] - avg[a]);
    const second = order[1];
    $("alt").textContent = avg[second] > 0.15 ? `Could also be ${model.labels[second]} (${Math.round(avg[second] * 100)}%)` : "";
  } else $("alt").textContent = "";
  $("countdown").textContent = countdownLeft !== null ? `Sending in ${Math.ceil(countdownLeft)}… raise your hand to cancel` : "";
  $("hint").textContent = handHint(lms, now);
  highlightGuide(shown || null);
}

// ---------------- start ----------------
async function init() {
  try {
    $("status").textContent = "Loading model…";
    model = await loadModel();
    $("status").textContent = "Loading MediaPipe…";
    landmarker = await createHandLandmarker(await loadVision(), "VIDEO", 0.7);
    $("status").textContent = `Ready · model ${model.source} (${model.features}, ${model.labels.length} signs)`;
    $("startBtn").disabled = false;
    $("startBtn").textContent = "Start camera";
  } catch (e) {
    console.error(e);
    $("status").textContent = "Error: " + e.message;
    $("startBtn").textContent = "Could not load – see the status above";
  }
}
$("startBtn").onclick = async () => {
  try {
    const stream = await navigator.mediaDevices.getUserMedia({
      video: { width: { ideal: 1280 }, height: { ideal: 720 } }, audio: false,
    });
    video.srcObject = stream;
    await video.play();
    $("startBox").style.display = "none";
    render();
    loop();
  } catch (e) {
    $("status").textContent = "Camera error: " + e.message;
  }
};
init();
