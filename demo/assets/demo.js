// Nutuq demo: pick a voice, type Arabic, listen, and watch each word light up as it is spoken.
// Shared by the site (all voices) and the Hugging Face Space (one voice); the page sets window.NUTUQ_DEMO.
//
// Listen generates the audio; once it is there, the same button replays it without generating again. Regenerate
// makes a new take on purpose. Any change to the text or a setting (voice, device, precision, speed, pause, speaker)
// means the kept audio no longer matches, so the button goes back to Listen. The precision picker applies to every
// voice: the voice buttons show their sizes for it.
import { createVoice, VOICES, defaultDevice } from "../nutuq/src/index.js";

const cfg = { voices: Object.keys(VOICES), maxLength: 2000, ...(window.NUTUQ_DEMO || {}) };
// Testing before the Hugging Face repos exist: ?models=local loads ./models/<voice>/ (tools/build-site.sh --local-models).
// ?autotest=<voice>[&device=wasm][&precision=fp32] plays the sample once and leaves the outcome in window.__result.
const params = new URLSearchParams(location.search);
const localModels = params.get("models") === "local";
const autotest = params.get("autotest");
const SAMPLE = "مَرْحَبًا بِكُمْ فِي نُطْق. هَذَا الصَّوْتُ يَعْمَلُ دَاخِلَ مُتَصَفِّحِكَ، دُونَ أَيِّ خَادِمٍ.";
const SAMPLES = { bayan: "مَرْحَبًا بِكُمْ فِي نُطْق. هَذَا الصَّوْتُ يَعْمَلُ دَاخِلَ مُتَصَفِّحِكَ." };
const sampleFor = (name) => SAMPLES[name] ?? SAMPLE;
const LABEL = { listen: "Listen · استمع", replay: "Replay · أعد التشغيل" };

const $ = (id) => document.getElementById(id);
const els = {
  voices: $("voices"), text: $("text"), play: $("play"), regenerate: $("regenerate"), stop: $("stop"),
  status: $("status"), bar: $("bar"), words: $("words"), device: $("device"), precision: $("precision"),
  speed: $("speed"), speedOut: $("speed-out"), gap: $("gap"), speaker: $("speaker"), speakerRow: $("speaker-row"),
  count: $("count"), note: $("voice-note"),
};

let selected = cfg.voices[0];
let loaded = null;        // { key, voice: NutuqVoice }
let loading = null;       // { key, promise }
let take = null;          // the last complete audio: { key, parts: [{ buffer, words }] }
let ctx = null, playing = null, runId = 0, busy = false;

// ── settings ────────────────────────────────────────────────────────────────────────────────────────────────────
const device = () => els.device?.value || VOICES[selected].device || defaultDevice();
const precision = () => els.precision?.value || VOICES[selected].precision[device()];

/** The file set to load: Bayan's fp16 set is built for WebGPU; on the CPU its fp16 files are "fp16_cpu_only". */
function variant(name, dev, prec) {
  return name === "bayan" && dev === "wasm" && prec === "fp16" ? "fp16_cpu_only" : prec;
}

function options() {
  // The slider is relative to each voice's own default pace (Nabra reads at 0.9).
  const o = { speed: Number(els.speed?.value || 1) * (selected === "nabra" ? 0.9 : 1) };
  if (VOICES[selected].speakers && els.speaker) o.speaker = Number(els.speaker.value);
  if (els.gap) o.sentenceGap = Number(els.gap.value);  // silence between sentences (the package default is 0.2 s)
  return o;
}

const voiceKey = () => JSON.stringify([selected, device(), precision()]);
const takeKey = () => JSON.stringify([selected, device(), precision(), options(), els.text.value.trim()]);

// ── voice picker and description ────────────────────────────────────────────────────────────────────────────────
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
    b.querySelector("span").textContent = v.download[precision()] ?? Object.values(v.download)[0];
    b.addEventListener("click", () => selectVoice(name));
    els.voices.append(b);
  }
}

function selectVoice(name) {
  if (name === selected) return;
  stop();
  if (!els.text.value.trim() || cfg.voices.some((n) => sampleFor(n) === els.text.value)) els.text.value = sampleFor(name);
  selected = name;  // the precision picker is shared by all voices: it keeps its value
  renderVoices();
  refresh();
}

function refresh() {
  const v = VOICES[selected];
  const size = v.download[precision()] ?? Object.values(v.download)[0];
  const ready = loaded?.key === voiceKey();
  // With a precision picker the download note sits under it, and each voice button shows its size.
  const download = els.precision ? "" : `First play downloads ${size}, then it is cached.`;
  els.note.textContent = `${v.description} ${ready ? "Loaded." : download}`.trim();
  if (els.speakerRow) els.speakerRow.hidden = !v.speakers;
  if (els.count) els.count.textContent = `This limit is for the demo only, not the models · ${els.text.value.length} / ${cfg.maxLength}`;
  updateButtons();
}

function updateButtons() {
  const haveTake = take?.key === takeKey();
  els.play.textContent = haveTake ? LABEL.replay : LABEL.listen;
  els.play.disabled = busy;
  els.regenerate.hidden = !haveTake;
  els.regenerate.disabled = busy;
  els.stop.disabled = !busy && !playing;
}

// ── loading ─────────────────────────────────────────────────────────────────────────────────────────────────────
async function ensureVoice() {
  const key = voiceKey();
  if (loaded?.key === key) return loaded.voice;
  if (loading?.key === key) return loading.promise;
  loaded?.voice.dispose();
  loaded = null;
  const name = selected;
  const promise = createVoice(name, {
    device: device(),
    precision: variant(name, device(), precision()),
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
  loading = { key, promise };
  try {
    const voice = await promise;
    loaded = { key, voice };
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

/** Starts a fresh playback: clears the words and stops anything still sounding. */
async function beginPlayback() {
  stopSound();
  els.words.innerHTML = "";
  ctx ??= new AudioContext();
  await ctx.resume();
  playing = { start: null, at: 0, spans: [], sources: [] };
}

/** Queues one piece of audio after the previous one, with its words. */
function schedule(buffer, words) {
  const src = ctx.createBufferSource();
  src.buffer = buffer;
  src.connect(ctx.destination);
  playing.start ??= ctx.currentTime + 0.05;
  const at = Math.max(playing.start + playing.at, ctx.currentTime + 0.02);
  playing.at = at - playing.start;
  src.start(at);
  playing.sources.push(src);
  for (const w of words) addWord(w.text, playing.at + w.start, playing.at + w.end);
  playing.at += buffer.duration;
  if (playing.sources.length === 1) requestAnimationFrame(tick);
}

function whenDone(run, message) {
  const last = playing?.sources.at(-1);
  if (!last) return finish(message);
  last.onended = () => { if (run === runId) finish(message); };
}

/** Plays the kept audio again: no model run. */
async function replay() {
  const run = ++runId;
  await beginPlayback();
  for (const p of take.parts) schedule(p.buffer, p.words);
  setStatus("Replaying.", null);
  updateButtons();
  whenDone(run, "");
}

/** Generates new audio for the current text and settings, playing each piece as soon as it is ready. */
async function generate() {
  const text = els.text.value.trim().slice(0, cfg.maxLength);
  if (!text) { els.text.focus(); return; }
  const run = ++runId;
  const key = takeKey();
  busy = true;
  await beginPlayback();
  updateButtons();
  const parts = [];
  try {
    const voice = await ensureVoice();
    if (run !== runId) return;
    refresh();
    setStatus("Generating…");
    const t0 = performance.now();
    let seconds = 0;
    for await (const part of voice.stream(text, options())) {
      if (run !== runId) return;
      const buffer = ctx.createBuffer(1, part.audio.length, part.sampleRate);
      buffer.copyToChannel(part.audio, 0);
      parts.push({ buffer, words: part.words });
      schedule(buffer, part.words);
      seconds += buffer.duration;
      const rtf = (performance.now() - t0) / 1000 / seconds;
      setStatus(`Part ${part.index + 1} of ${part.count} ready · ${rtf.toFixed(2)}× real time to generate`, (part.index + 1) / part.count);
    }
    take = { key, parts };  // only a complete take can be replayed
    busy = false;
    updateButtons();
    whenDone(run, "Done.");
    window.__result = { voice: selected, device: device(), precision: precision(), threads: voice.threads, seconds,
      rtf: (performance.now() - t0) / 1000 / seconds,
      words: playing.spans.map((w) => [w.el.textContent, +w.start.toFixed(2), +w.end.toFixed(2)]) };
  } catch (e) {
    if (run === runId) finish(`Could not read this: ${e.message}`);
    window.__result = { voice: selected, error: String(e?.message || e) };
    console.error(e);
  } finally {
    if (run === runId) { busy = false; updateButtons(); }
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

function stopSound() {
  if (playing) for (const s of playing.sources) { try { s.stop(); } catch { /* not started */ } }
  playing = null;
}

/** Playback is over (or failed): the words keep their last highlight state. */
function finish(message) {
  setStatus(message, null);
  playing = null;
  updateButtons();
}

/** Stops playback and any generation in progress (a stopped generation keeps nothing). */
function stop() {
  runId++;
  busy = false;
  stopSound();
  finish("");
}

// ── wiring ──────────────────────────────────────────────────────────────────────────────────────────────────────
els.text.maxLength = cfg.maxLength;
els.text.value = sampleFor(selected);
els.text.addEventListener("input", refresh);
els.play.addEventListener("click", () => (take?.key === takeKey() ? replay() : generate()));
els.regenerate.addEventListener("click", generate);
els.stop.addEventListener("click", stop);
if (els.device && !navigator.gpu) {
  els.device.value = "wasm";
  els.device.querySelector('[value="webgpu"]').disabled = true;
}
if (els.device && VOICES[selected].device) els.device.value = VOICES[selected].device;
if (els.precision) els.precision.value = VOICES[selected].precision[device()];
els.device?.addEventListener("change", refresh);
els.precision?.addEventListener("change", () => { renderVoices(); refresh(); });
els.speaker?.addEventListener("change", refresh);
els.gap?.addEventListener("change", refresh);
els.speed?.addEventListener("input", () => { els.speedOut.textContent = `${Number(els.speed.value).toFixed(1)}×`; refresh(); });
renderVoices();
refresh();
if (autotest) {
  if (cfg.voices.includes(autotest)) selectVoice(autotest);
  if (params.get("device")) { els.device.value = params.get("device"); els.precision.value = VOICES[selected].precision[device()]; }
  if (params.get("precision")) els.precision.value = params.get("precision");
  refresh();
  generate();
}
