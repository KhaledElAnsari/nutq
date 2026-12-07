// The packaged engines (after scripts/build.mjs) in Node, on onnxruntime-web's WASM backend, with local model files:
//   NUTUQ_MODELS=<repo>/voices node --test test/engines.test.js
// A voice whose model folder (voices/<voice>/web/model or voices/<voice>/model) is missing is skipped.
import { test } from "node:test";
import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import { existsSync } from "node:fs";
import { loadEngine, VOICES } from "../src/index.js";

const repo = new URL("../../../", import.meta.url);
const ortDir = ["kareem", "nabra", "bayan", "nipponjo"].map((v) => new URL(`voices/${v}/web/vendor/ort/`, repo)).find((u) => existsSync(u));
globalThis.fetch = async (u) => new Response(await readFile(new URL(u)));

function modelDir(voice) {
  for (const d of [`voices/${voice}/web/model/`, `voices/${voice}/model/`]) if (existsSync(new URL(d, repo))) return new URL(d, repo).href;
  return null;
}

async function ort() {
  const m = await import(new URL("ort.webgpu.min.mjs", ortDir).href);
  m.env.wasm.wasmPaths = ortDir.href;
  m.env.wasm.numThreads = 1;
  return m;
}

test("every voice has a Hugging Face repo, a sample rate and default precisions", () => {
  for (const [name, v] of Object.entries(VOICES)) {
    assert.match(v.repo, /^nutuq-tts\//, name);
    assert.ok(v.sampleRate > 0 && v.precision.webgpu && v.precision.wasm, name);
  }
});

// Bayan is left out: on WASM it runs ~9x slower than real time.
for (const voice of ["nipponjo", "kareem", "nabra"]) {
  test(`${voice}: loads through the package and speaks with word timings`, { skip: !ortDir || !modelDir(voice) }, async () => {
    const v = await loadEngine(voice, { ort: await ort(), device: "wasm", baseUrl: modelDir(voice) });
    const text = "السَّلَامُ عَلَيْكُمْ. كَيْفَ حَالُكَ؟";
    const r = await v.synthesize(text);
    assert.equal(r.sampleRate, VOICES[voice].sampleRate);
    assert.ok(r.audio.length > r.sampleRate * 0.5, "at least half a second of audio");
    assert.ok(r.audio.every(Number.isFinite));
    assert.deepEqual(r.words.map((w) => w.text), text.split(" "));
    r.words.forEach((w, k) => assert.ok(w.end >= w.start && (k === 0 || w.start >= r.words[k - 1].start), `word ${k} in order`));
  });
}

for (const voice of ["nipponjo", "kareem", "nabra"]) {
  test(`${voice}: 0.2 s of silence between sentences by default, none with sentenceGap: 0`, { skip: !ortDir || !modelDir(voice) }, async () => {
    const v = await loadEngine(voice, { ort: await ort(), device: "wasm", baseUrl: modelDir(voice) });
    const text = "السَّلَامُ عَلَيْكُمْ. كَيْفَ حَالُكَ؟";
    // Kareem and Nabra add noise, so compare lengths and word times with noise-free settings where there are any.
    const quiet = voice === "kareem" ? { noiseScale: 0, noiseW: 0 } : {};
    const parts = (o) => (async () => { const out = []; for await (const p of v.stream(text, { ...quiet, ...o })) out.push(p); return out; })();
    const plain = await parts({ sentenceGap: 0 });
    const gapped = await parts({});
    assert.equal(plain.length, 2, "two sentences");
    const silence = Math.round(0.2 * v.sampleRate);
    assert.equal(gapped[1].audio.length - plain[1].audio.length, silence, "the second sentence starts with 0.2 s of silence");
    assert.ok(gapped[1].audio.subarray(0, silence).every((x) => x === 0), "that silence is silent");
    if (voice !== "nabra") {  // Nabra's durations can move by a frame between runs (its noise), the others are fixed
      assert.ok(Math.abs(gapped[1].words[0].start - plain[1].words[0].start - 0.2) < 1e-3, "word times move with it");
    }
    const joined = await v.synthesize(text, { ...quiet, sentenceGap: 0.5 });
    const firstLen = joined.audio.length - (gapped[1].audio.length - silence) - Math.round(0.5 * v.sampleRate);
    assert.ok(firstLen > 0, "synthesize() uses the gap it is given");
  });
}
