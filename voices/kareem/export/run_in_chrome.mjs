// Open a page of web/ in headless Chrome (WebGPU on) and print what it leaves in window.__result.
//   python3 ../web/serve.py 8123 &   then   node run_in_chrome.mjs "dev/check.html?auto=1" [timeoutSec]
// Uses the DevTools protocol over Node's built-in WebSocket; no npm packages.
// --dump <dir>: also save every Float32Array in window.__audio as <dir>/<key>.f32 (raw float32, 24 kHz)
import { spawn } from "node:child_process";
import { mkdtempSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";

const args = process.argv.slice(2);
const dumpAt = args.indexOf("--dump");
const dumpDir = dumpAt >= 0 ? args.splice(dumpAt, 2)[1] : null;
const page = args[0] || "dev/check.html?auto=1";
const timeout = (+args[1] || 600) * 1000;
const port = 9300 + Math.floor(Math.random() * 500);
const CHROME = process.env.CHROME || "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome";
const chrome = spawn(CHROME, [
  "--headless=new", `--remote-debugging-port=${port}`, `--user-data-dir=${mkdtempSync(join(tmpdir(), "kareem-chrome-"))}`,
  "--enable-unsafe-webgpu", "--enable-features=Vulkan,WebGPU", "--no-first-run", "--no-default-browser-check",
  "--autoplay-policy=no-user-gesture-required", "about:blank",
], { stdio: "ignore" });

const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
let targets;
for (let i = 0; i < 50; i++) {
  try { targets = await (await fetch(`http://127.0.0.1:${port}/json`)).json(); break; } catch { await sleep(200); }
}
const ws = new WebSocket(targets.find((t) => t.type === "page").webSocketDebuggerUrl);
await new Promise((r) => ws.addEventListener("open", r));
let id = 0;
const waiting = new Map();
ws.addEventListener("message", (ev) => {
  const m = JSON.parse(ev.data);
  if (m.id && waiting.has(m.id)) { waiting.get(m.id)(m); waiting.delete(m.id); }
  if (m.method === "Runtime.consoleAPICalled") console.log("  [page]", m.params.args.map((a) => a.value ?? a.description).join(" "));
  if (m.method === "Runtime.exceptionThrown") console.log("  [page error]", m.params.exceptionDetails.exception?.description || m.params.exceptionDetails.text);
});
const send = (method, params = {}) => new Promise((r) => { const i = ++id; waiting.set(i, r); ws.send(JSON.stringify({ id: i, method, params })); });
await send("Runtime.enable");
await send("Page.navigate", { url: `http://localhost:${process.env.PORT || 8123}/${page}` });
const t0 = Date.now();
let result = null;
while (Date.now() - t0 < timeout) {
  await sleep(1000);
  const r = await send("Runtime.evaluate", { expression: "JSON.stringify(window.__result ?? null)", returnByValue: true });
  result = JSON.parse(r.result?.result?.value ?? "null");
  if (result) break;
}
const gpu = await send("Runtime.evaluate", { expression: "navigator.gpu ? navigator.gpu.requestAdapter().then(a => a ? (a.info?.vendor + ' ' + a.info?.architecture) : 'no adapter') : 'no navigator.gpu'", awaitPromise: true, returnByValue: true });
console.log("GPU:", gpu.result?.result?.value);
console.log(JSON.stringify(result, null, 1));
if (dumpDir) {
  const { mkdirSync, writeFileSync } = await import("node:fs");
  mkdirSync(dumpDir, { recursive: true });
  const keys = await send("Runtime.evaluate", { expression: "JSON.stringify(Object.keys(window.__audio || {}))", returnByValue: true });
  for (const k of JSON.parse(keys.result.result.value)) {
    const r = await send("Runtime.evaluate", { returnByValue: true, expression:
      `(() => { const u = new Uint8Array(window.__audio[${JSON.stringify(k)}].buffer); let s = "";
         for (let i = 0; i < u.length; i += 32768) s += String.fromCharCode(...u.subarray(i, i + 32768)); return btoa(s); })()` });
    writeFileSync(join(dumpDir, k + ".f32"), Buffer.from(r.result.result.value, "base64"));
  }
  console.log("dumped audio to", dumpDir);
}
ws.close();
chrome.kill();
process.exit(result && !result.error ? 0 : 1);
