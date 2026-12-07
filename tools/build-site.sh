#!/usr/bin/env bash
# Builds the two static sites from demo/ and packages/nutuq:
#   dist/site/    nutuq.khaledelansari.com (all voices, and docs.html from the package README)
#   dist/space/   the Hugging Face Space nutuq-tts/demo (one voice, "See more here" button)
# Both load the model files from the nutuq-tts Hugging Face repos at run time.
#   tools/build-site.sh            then: python3 tools/serve.py dist/site
#   tools/build-site.sh --local-models   also links dist/site/models/<voice> to the local model folders, for testing
#                                        before the Hugging Face repos exist (open the page with ?models=local)
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
node packages/nutuq/scripts/build.mjs
rm -rf dist/site dist/space
BRAND=assets/nutuq-brand
for out in dist/site dist/space; do
  mkdir -p "$out/nutuq" "$out/brand"
  cp -R demo/assets "$out/assets"
  cp -R packages/nutuq/src packages/nutuq/voices "$out/nutuq/"
  # Brand kit: favicons and app icons at the root, logos under brand/ (used as they are, never redrawn)
  cp "$BRAND"/web/* demo/site.webmanifest demo/social-card.png "$out/"
  cp "$BRAND"/logo/svg/nutqtts-horizontal.svg "$BRAND"/logo/svg/nutqtts-horizontal-light.svg "$BRAND"/logo/png/nutqtts-logo-1200.png "$out/brand/"
done
cp demo/index.html demo/_headers dist/site/
node tools/build-docs.mjs dist/site/docs.html
cp demo/space/index.html demo/space/README.md dist/space/
tools/fetch-ort.sh dist/site dist/space
if [ "${1:-}" = "--local-models" ]; then
  mkdir -p dist/site/models
  for v in bayan nabra kareem; do [ -e "voices/$v/web/model" ] && ln -s "$ROOT/voices/$v/web/model" "dist/site/models/$v"; done
  [ -e voices/nipponjo/model ] && ln -s "$ROOT/voices/nipponjo/model" dist/site/models/nipponjo
  ls dist/site/models
fi
du -sh dist/site dist/space
