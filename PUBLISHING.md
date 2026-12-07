# Publishing

How each public piece of Nutq is made from this repository. Everything below needs the maintainer's accounts.

| Where | Name | Made by |
|---|---|---|
| Hugging Face | org `nutq-tts`: 4 model repos, collection "Nutq", Space `nutq-tts/demo` | `tools/stage-hf.sh`, `tools/build-site.sh` |
| npm | `nutuq` | `packages/nutq` |
| Website | `nutq.khaledelansari.com` | `tools/build-site.sh` → `dist/site/` |
| GitHub | `KhaledElAnsari/nutq` | this repository |

## 0. Once

```bash
pip install -U "huggingface_hub[cli]"     # hf 2.x (commands below checked with 2.6.0)
hf auth login                 # a token with write access to the nutq-tts org
npm login
```

- Create the org `nutq-tts` at https://huggingface.co/organizations/new. Profile link: https://nutq.khaledelansari.com,
  avatar: `assets/nutq-brand/logo/png/nutqtts-avatar-512.png`.
- DNS: a `CNAME` record `nutq` on khaledelansari.com pointing at the static host (step 4).

## 1. GitHub

```bash
git push -u origin develop
git push origin develop:main          # or merge develop into main through a pull request
gh repo edit KhaledElAnsari/nutq --homepage "https://nutq.khaledelansari.com" \
  --description "Arabic text-to-speech in the browser, on device, with word timings" \
  --add-topic arabic --add-topic tts --add-topic text-to-speech --add-topic onnx --add-topic webgpu
```

## 2. Hugging Face model repos

Needs the model files locally (see the root README).

```bash
tools/stage-hf.sh                     # build/hf/<repo>/: README.md, LICENSE, onnx/, export/
for r in piper-ar_JO-kareem-medium-ONNX Nabra-82M-ONNX tts-arabic-nipponjo-ONNX Bayan-Arabic-TTS-v1.0-ONNX; do
  hf repos create "nutq-tts/$r" --repo-type model --exist-ok
  hf upload "nutq-tts/$r" "build/hf/$r" . --repo-type model --commit-message "Upload ONNX model, export scripts and model card"
done
```

The collection "Nutq" (description and link to the site; add the four models and the Space):

```bash
python3 - <<'PY'
from huggingface_hub import create_collection, add_collection_item
c = create_collection("Nutq", namespace="nutq-tts",
    description="Arabic text-to-speech in the browser, on device, with word timings. Live: nutq.khaledelansari.com")
for r in ["piper-ar_JO-kareem-medium-ONNX", "Nabra-82M-ONNX", "tts-arabic-nipponjo-ONNX", "Bayan-Arabic-TTS-v1.0-ONNX"]:
    add_collection_item(c.slug, item_id=f"nutq-tts/{r}", item_type="model")
add_collection_item(c.slug, item_id="nutq-tts/demo", item_type="space")   # after step 5
print(c.url)
PY
```

When a model file changes later, bump nothing in the package: browsers cache files per revision name
(`nutq-<voice>-main`), so pin `revision` to the new commit in apps that need the update at once, or clear the cache.

## 3. npm

```bash
cd packages/nutq
npm test                              # copies the engines in, runs the engines in Node with local models
npm pack --dry-run                    # check the file list: src/, voices/, LICENSE, LICENSES/, NOTICE.md, README.md
npm publish
```

`prepack` runs `scripts/build.mjs`, which copies the engines from `voices/*/web` into the package.

## 4. Website

```bash
tools/build-site.sh                   # dist/site/ and dist/space/
python3 tools/serve.py dist/site      # look at it: http://localhost:8080/
```

Deploy `dist/site/` to any static host and point the `nutq` CNAME at it. The host should send the headers in
`dist/site/_headers` (Cloudflare Pages and Netlify read that file): cross-origin isolation lets WebAssembly use
threads. Without them the site still works, on one thread.

Before the Hugging Face repos exist, test with local models: `tools/build-site.sh --local-models`, then open
`http://localhost:8080/?models=local`.

## 5. Hugging Face Space

```bash
hf repos create nutq-tts/demo --repo-type space --space-sdk static --exist-ok
hf upload nutq-tts/demo dist/space . --repo-type space --commit-message "Nutq demo"
```

The Space's README sets the cross-origin isolation headers (`custom_headers`) and links the Kareem model, so the
model page shows "used in Spaces".
