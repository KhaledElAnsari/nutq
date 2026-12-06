// Nutq demo: pick a voice, type Arabic, listen, and watch each word light up as it is spoken.
// Shared by the site (all voices) and the Hugging Face Space (one voice); the page sets window.NUTQ_DEMO.
import { createVoice, VOICES, defaultDevice } from "../nutq/src/index.js";

const cfg = { voices: Object.keys(VOICES), maxLength: 2000, ...(window.NUTQ_DEMO || {}) };
// Testing before the Hugging Face repos exist: ?models=local loads ./models/<voice>/ (tools/build-site.sh --local-models).
// ?autotest=<voice> plays the sample once and leaves the outcome in window.__result (tools/check-site.mjs).
const params = new URLSearchParams(location.search);
const localModels = params.get("models") === "local";
const autotest = params.get("autotest");
const SAMPLES = {
  kareem: "مَرْحَبًا بِكُمْ فِي نُطْق. هَذَا الصَّوْتُ يَعْمَلُ دَاخِلَ مُتَصَفِّحِكَ، دُونَ أَيِّ خَادِمٍ.",
  nabra: "مَرْحَبًا بِكُمْ فِي نُطْق. هَذَا الصَّوْتُ يَعْمَلُ دَاخِلَ مُتَصَفِّحِكَ، دُونَ أَيِّ خَادِمٍ.",
  nipponjo: "مَرْحَبًا بِكُمْ فِي نُطْق. هَذَا الصَّوْتُ يَعْمَلُ دَاخِلَ مُتَصَفِّحِكَ، دُونَ أَيِّ خَادِمٍ.",
  bayan: "مَرْحَبًا بِكُمْ فِي نُطْق. هَذَا الصَّوْتُ يَعْمَلُ دَاخِلَ مُتَصَفِّحِكَ.",
};

const $ = (id) => document.getElementById(id);
const els = {
  voices: $("voices"), text: $("text"), play: $("play"), stop: $("stop"), status: $("status"), bar: $("bar"),
  words: $("words"), device: $("device"), speed: $("speed"), speedOut: $("speed-out"), speaker: $("speaker"),
  speakerRow: $("speaker-row"), count: $("count"), note: $("voice-note"),
};

let selected = cfg.voices[0];
let loaded = null;        // { name, device, voice: NutqVoice }
let loading = null;
let ctx = null, playing = null, runId = 0;

// ── voice picker ────────────────────────────────────────────────────────────────────────────────────────────────
function renderVoices() {
  els.voices.innerHTML = "";
  if (cfg.voices.length < 2) { els.voices.hidden = true; return; }
  for (const name of cfg.voices) {
    const v = VOICES[name];
    const b = document.createElement("button");
    b.type = "button";
    b.className = "voice";
    b.setAttribute("role", "radio");
    b.setAttribute("aria-checked", String(name === selected));
    b.innerHTML = `<strong></strong><span></span>`;
    b.querySelector("strong").textContent = v.name;
    b.querySelector("span").textContent = v.download[v.precision[defaultDevice()]] ?? Object.values(v.download)[0];
    b.addEventListener("click", () => selectVoice(name));
    els.voices.append(b);
  }
}

function selectVoice(name) {
  if (name === selected) return;
  stop();
  if (!els.text.value.trim() || Object.values(SAMPLES).includes(els.text.value)) els.text.value = SAMPLES[name];
  selected = name;
  renderVoices();
  describe();
}

function describe() {
  const v = VOICES[selected];
  const device = els.device?.value || defaultDevice();
  const size = v.download[v.precision[device]] ?? Object.values(v.download)[0];
  const ready = loaded?.name === selected && loaded.device === device;
  els.note.textContent = `${v.description} ${ready ? "Loaded." : `First play downloads ${size}, then it is cached.`}`;
  if (els.speakerRow) els.speakerRow.hidden = !v.speakers;
  updateCount();
}

function updateCount() {
  if (els.count) els.count.textContent = `${els.text.value.length} / ${cfg.maxLength}`;
}

// ── loading ─────────────────────────────────────────────────────────────────────────────────────────────────────
async function ensureVoice() {
  const device = els.device?.value || defaultDevice();
  if (loaded?.name === selected && loaded.device === device) return loaded.voice;
  if (loading?.name === selected && loading.device === device) return loading.promise;
  loaded?.voice.dispose();
  loaded = null;
  const name = selected;
  const promise = createVoice(name, {
    device,
    ...(localModels ? { baseUrl: new URL(`./models/${name}/`, document.baseURI).href } : {}),
    ortUrl: new URL("./vendor/ort/ort.webgpu.min.mjs", document.baseURI).href,
    onProgress: (p) => {
      if (p.stage === "download" && p.totalBytes) {
        const pct = Math.round((p.loaded / p.totalBytes) * 100);
        setStatus(`Downloading ${p.file} · ${pct}%`, pct / 100);
      } else if (p.stage === "download") setStatus(`Downloading ${p.file}…`);
      else if (p.stage === "session") setStatus(`Preparing ${p.file}…`);
    },
  });
  loading = { name, device, promise };
  try {
    const voice = await promise;
    loaded = { name, device, voice };
    return voice;
  } finally {
    loading = null;
  }
}

// ── playback with word highlight ────────────────────────────────────────────────────────────────────────────────
function setStatus(text, progress) {
  els.status.textContent = text;
  if (progress === undefined) els.bar.removeAttribute("value");
  else els.bar.value = progress;
  els.bar.hidden = progress === null;
}

async function play() {
  const text = els.text.value.trim().slice(0, cfg.maxLength);
  if (!text) { els.text.focus(); return; }
  stop();
  const run = ++runId;
  els.play.disabled = true;
  els.stop.disabled = false;
  els.words.innerHTML = "";
  ctx ??= new AudioContext();
  await ctx.resume();
  try {
    const voice = await ensureVoice();
    if (run !== runId) return;
    describe();
    setStatus("Generating…");
    // The slider is relative to each voice's own default pace (Nabra reads at 0.9).
    const options = { speed: Number(els.speed?.value || 1) * (selected === "nabra" ? 0.9 : 1) };
    if (VOICES[selected].speakers && els.speaker) options.speaker = Number(els.speaker.value);
    playing = { start: null, at: 0, spans: [], sources: [] };
    const t0 = performance.now();
    let audioSeconds = 0;
    for await (const part of voice.stream(text, options)) {
      if (run !== runId) return;
      const buffer = ctx.createBuffer(1, part.audio.length, part.sampleRate);
      buffer.copyToChannel(part.audio, 0);
      const src = ctx.createBufferSource();
      src.buffer = buffer;
      src.connect(ctx.destination);
      playing.start ??= ctx.currentTime + 0.05;
      const at = Math.max(playing.start + playing.at, ctx.currentTime + 0.02);
      playing.at = at - playing.start;
      src.start(at);
      playing.sources.push(src);
      for (const w of part.words) addWord(w.text, playing.at + w.start, playing.at + w.end);
      playing.at += buffer.duration;
      audioSeconds += buffer.duration;
      const rtf = (performance.now() - t0) / 1000 / audioSeconds;
      setStatus(`Part ${part.index + 1} of ${part.count} ready · ${rtf.toFixed(2)}× real time to generate`, (part.index + 1) / part.count);
      if (part.index === 0) requestAnimationFrame(tick);
    }
    const last = playing.sources.at(-1);
    if (last) last.onended = () => { if (run === runId) finish("Done."); };
    window.__result = { voice: selected, device: loaded.device, threads: loaded.voice.threads, seconds: audioSeconds,
      rtf: (performance.now() - t0) / 1000 / audioSeconds, words: playing.spans.map((w) => [w.el.textContent, +w.start.toFixed(2), +w.end.toFixed(2)]) };
  } catch (e) {
    if (run === runId) finish(`Could not read this: ${e.message}`);
    window.__result = { voice: selected, error: String(e?.message || e) };
    console.error(e);
  }
}

function addWord(text, start, end) {
  const s = document.createElement("span");
  s.textContent = text;
  s.className = "w";
  if (end <= start) s.classList.add("silent");
  els.words.append(s, " ");
  playing.spans.push({ el: s, start, end });
}

function tick() {
  if (!playing || playing.start === null) return;
  const t = ctx.currentTime - playing.start;
  for (const w of playing.spans) {
    w.el.classList.toggle("on", t >= w.start && t < w.end);
    w.el.classList.toggle("done", t >= w.end && w.end > w.start);
  }
  requestAnimationFrame(tick);
}

function finish(message) {
  setStatus(message, null);
  els.play.disabled = false;
  els.stop.disabled = true;
}

function stop() {
  runId++;
  if (playing) for (const s of playing.sources) { try { s.stop(); } catch { /* not started */ } }
  playing = null;
  finish("");
}

// ── wiring ──────────────────────────────────────────────────────────────────────────────────────────────────────
els.text.maxLength = cfg.maxLength;
els.text.value = SAMPLES[selected];
els.text.addEventListener("input", updateCount);
els.play.addEventListener("click", play);
els.stop.addEventListener("click", stop);
els.device?.addEventListener("change", describe);
if (els.device && !navigator.gpu) {
  els.device.value = "wasm";
  els.device.querySelector('[value="webgpu"]').disabled = true;
}
els.speed?.addEventListener("input", () => { els.speedOut.textContent = `${Number(els.speed.value).toFixed(1)}×`; });
renderVoices();
describe();
if (autotest) {
  if (cfg.voices.includes(autotest)) selectVoice(autotest);
  if (params.get("device")) { els.device.value = params.get("device"); describe(); }
  play();
}
