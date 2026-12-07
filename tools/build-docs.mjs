// Builds the docs page of the site from the package README:
//   node tools/build-docs.mjs <out.html>      (tools/build-site.sh writes dist/site/docs.html)
// The README is the one source: this turns it into HTML and puts it in the demo/docs.html template.
// A small Markdown converter, for what the README uses: headings, paragraphs, fenced code, tables, lists, inline
// code, bold and links. Code gets the same colours as the code on the home page.
import { readFileSync, writeFileSync } from "node:fs";

const root = new URL("..", import.meta.url);
const readme = readFileSync(new URL("packages/nutuq/README.md", root), "utf8");
const template = readFileSync(new URL("demo/docs.html", root), "utf8");
const out = process.argv[2];
if (!out) throw new Error("usage: node tools/build-docs.mjs <out.html>");

const REPO = "https://github.com/KhaledElAnsari/nutuq/blob/main/packages/nutuq/";
const SITE = "https://nutuq.khaledelansari.com";
const COPY_ICON = '<svg viewBox="0 0 24 24" width="16" height="16" aria-hidden="true"><rect x="9" y="9" width="12" height="12" rx="2"/><path d="M5 15H4a1 1 0 0 1-1-1V4a1 1 0 0 1 1-1h10a1 1 0 0 1 1 1v1"/></svg>';

const esc = (s) => s.replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;").replace(/"/g, "&quot;");
const slug = (s) => s.toLowerCase().replace(/<[^>]+>/g, "").replace(/[^a-z0-9]+/g, "-").replace(/^-|-$/g, "");

/** Links in the README are relative to the package folder on GitHub; links to the site itself become local. */
function href(url) {
  if (url.startsWith(SITE)) return "./";
  if (/^[a-z]+:|^#/.test(url)) return url;
  return REPO + url;
}

function inline(text) {
  const codes = [];
  let s = text.replace(/`([^`]+)`/g, (_, c) => `\u0000${codes.push(esc(c)) - 1}\u0000`);
  s = esc(s).replace(/\\\|/g, "|");
  s = s.replace(/\*\*(.+?)\*\*/g, "<strong>$1</strong>");
  s = s.replace(/\[([^\]]+)\]\(([^)]+)\)/g, (_, t, u) => `<a href="${esc(href(u))}">${t}</a>`);
  return s.replace(/\u0000(\d+)\u0000/g, (_, i) => `<code>${codes[i].replace(/\\\|/g, "|")}</code>`);
}

/** Colours for JavaScript: comments, strings, keywords, and names that are called. */
function highlight(code) {
  const re = /(\/\/[^\n]*)|("(?:[^"\\\n]|\\.)*"|'(?:[^'\\\n]|\\.)*'|`(?:[^`\\]|\\.)*`)|\b(import|from|const|let|await|async|for|of|new|return|export|function)\b|\b([A-Za-z_$][\w$]*)(?=\()/g;
  let html = "", last = 0;
  for (const m of code.matchAll(re)) {
    html += esc(code.slice(last, m.index));
    const cls = m[1] ? "c" : m[2] ? "s" : m[3] ? "k" : "f";
    html += `<span class="${cls}">${esc(m[0])}</span>`;
    last = m.index + m[0].length;
  }
  return html + esc(code.slice(last));
}

function codeBlock(lang, code) {
  if (lang === "bash" || lang === "sh") {
    // One command per block: a copy icon in place of the prompt.
    const button = `<button class="copy" type="button" data-copy="${esc(code)}" aria-label="Copy" title="Copy">${COPY_ICON}</button>`;
    return `<pre class="code"><code>${button}${esc(code)}</code></pre>`;
  }
  return `<pre class="code"><code>${lang === "js" ? highlight(code) : esc(code)}</code></pre>`;
}

function table(rows) {
  const cells = (r) => r.trim().replace(/^\||\|$/g, "").split(/(?<!\\)\|/).map((c) => c.trim());
  const [head, , ...body] = rows;
  const th = cells(head).map((c) => `<th>${inline(c)}</th>`).join("");
  const tr = body.map((r) => `<tr>${cells(r).map((c) => `<td>${inline(c)}</td>`).join("")}</tr>`).join("\n");
  return `<div class="table"><table><thead><tr>${th}</tr></thead><tbody>\n${tr}\n</tbody></table></div>`;
}

function convert(md) {
  const lines = md.split("\n");
  const html = [];
  for (let i = 0; i < lines.length;) {
    const line = lines[i];
    if (!line.trim()) { i++; continue; }
    const fence = line.match(/^```(\w*)/);
    if (fence) {
      const code = [];
      for (i++; i < lines.length && !lines[i].startsWith("```"); i++) code.push(lines[i]);
      i++;
      html.push(codeBlock(fence[1], code.join("\n")));
      continue;
    }
    const heading = line.match(/^(#{1,4}) (.*)/);
    if (heading) {
      const level = heading[1].length;
      const text = inline(heading[2]);
      html.push(level === 1 ? `<h1>${text}</h1>` : `<h${level} id="${slug(text)}">${text}</h${level}>`);
      i++;
      continue;
    }
    if (line.startsWith("|")) {
      const rows = [];
      while (i < lines.length && lines[i].startsWith("|")) rows.push(lines[i++]);
      html.push(table(rows));
      continue;
    }
    if (/^- /.test(line)) {
      const items = [];
      while (i < lines.length && /^(- |  \S)/.test(lines[i])) {
        if (lines[i].startsWith("- ")) items.push(lines[i].slice(2));
        else items[items.length - 1] += " " + lines[i].trim();
        i++;
      }
      html.push(`<ul>${items.map((t) => `<li>${inline(t)}</li>`).join("\n")}</ul>`);
      continue;
    }
    const para = [];
    while (i < lines.length && lines[i].trim() && !/^(```|#|\||- )/.test(lines[i])) para.push(lines[i++]);
    html.push(`<p>${inline(para.join(" "))}</p>`);
  }
  return html.join("\n");
}

// The README starts with the package name and a link to this site: on the site itself, the title says "Docs".
const body = convert(readme.replace(/^# nutuq\n+\*\*▶ Try it live[^\n]*\n/, "# Docs\n"));
writeFileSync(out, template.replace("<!-- README -->", body));
console.log(`docs: ${out}`);
