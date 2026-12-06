// Copies each voice's browser engine from ../../voices/<voice>/ into ./voices/<voice>/ (same layout, so the
// engines' relative imports still work). The voices/ folders are the source of truth: their test pages and checks
// run against those files. Run before publishing (npm runs it as prepack) and before serving the demo from git.
import { cpSync, mkdirSync, rmSync, existsSync } from "node:fs";
import { fileURLToPath } from "node:url";
import { join } from "node:path";

const pkg = fileURLToPath(new URL("..", import.meta.url));
const src = join(pkg, "..", "..", "voices");
const out = join(pkg, "voices");

const FILES = {
  bayan: ["web/bayan-engine.js"],
  nabra: ["web/nabra-engine.js", "web/nabra-g2p.js", "web/vendor/espeak", "espeak/build.sh", "espeak/glue.c"],
  kareem: ["web/kareem-engine.js", "web/kareem-g2p.js", "web/vendor/espeak", "espeak/build.sh", "espeak/glue.c"],
  nipponjo: ["web/nipponjo-engine.js", "frontend/buckwalter.js", "frontend/phonetise.js", "frontend/prepare-text.js",
    "frontend/symbols.js", "frontend/tokenize.js"],
};

rmSync(out, { recursive: true, force: true });
for (const [voice, files] of Object.entries(FILES)) {
  for (const f of files) {
    const from = join(src, voice, f);
    if (!existsSync(from)) throw new Error(`missing ${from}`);
    mkdirSync(join(out, voice, f, ".."), { recursive: true });
    cpSync(from, join(out, voice, f), { recursive: true });
  }
}
// Licences travel with the package.
for (const f of ["LICENSE", "NOTICE.md", "LICENSES"]) cpSync(join(pkg, "..", "..", f), join(pkg, f), { recursive: true });
console.log(`copied ${Object.keys(FILES).join(", ")} -> ${out}`);
