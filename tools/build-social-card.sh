#!/usr/bin/env bash
# Renders tools/social-card.html to demo/social-card.png (1200×630), the link preview image for every page.
# Needs Google Chrome. Run it again after changing the card; tools/build-site.sh copies the PNG into the sites.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
CHROME="${CHROME:-/Applications/Google Chrome.app/Contents/MacOS/Google Chrome}"
"$CHROME" --headless --disable-gpu --hide-scrollbars --force-device-scale-factor=1 \
  --allow-file-access-from-files --window-size=1200,630 \
  --screenshot="$ROOT/demo/social-card.png" "file://$ROOT/tools/social-card.html" 2>/dev/null
echo "demo/social-card.png"
