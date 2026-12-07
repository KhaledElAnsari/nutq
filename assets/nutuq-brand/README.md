# نطق — brand kit

Logo, icons, colors and fonts for **نطق** (Nutuq / NutuqTTS), an Arabic text-to-speech product.

The mark is a white **ن** (Rakkas) inside a speech bubble with a sky → blue → violet gradient. The wordmark is **نطق** in Rakkas, with the English tagline "Arabic Text to Speech" in Readex Pro.

## Folder map

```
logo/svg/   master files — always prefer these
logo/png/   raster exports for places that can't take SVG
web/        favicons and app icons, ready to drop into a site
tokens/     colors and fonts as JSON and CSS variables
source/     build.py + fonts to regenerate every logo file
```

## Which file to use

| Need | File |
|---|---|
| Website header, README banner, docs | `logo/svg/nutqtts-horizontal.svg` (dark bg) or `nutqtts-horizontal-light.svg` (white bg) |
| Square spots: splash screen, social post, slide | `logo/svg/nutqtts-logo.svg` / `nutqtts-logo-light.svg` |
| Icon on its own, transparent background | `logo/svg/nutqtts-mark.svg` |
| GitHub / social avatar | `logo/png/nutqtts-avatar-512.png` |
| Favicon | `web/favicon.svg` + `web/favicon.ico` (fallback) |
| iOS home screen | `web/apple-touch-icon.png` (180×180) |
| PWA / Android | `web/icon-192.png`, `web/icon-512.png` |

All SVGs have their text converted to outlines, so they render identically everywhere with no fonts installed.

## Drop-in HTML for the `<head>`

```html
<link rel="icon" href="/favicon.ico" sizes="any">
<link rel="icon" href="/favicon.svg" type="image/svg+xml">
<link rel="apple-touch-icon" href="/apple-touch-icon.png">
<link rel="manifest" href="/site.webmanifest">
<meta name="theme-color" content="#0B1224">
```

`site.webmanifest`:

```json
{
  "name": "نطق — Arabic Text to Speech",
  "short_name": "نطق",
  "lang": "ar",
  "dir": "rtl",
  "icons": [
    { "src": "/icon-192.png", "sizes": "192x192", "type": "image/png" },
    { "src": "/icon-512.png", "sizes": "512x512", "type": "image/png" }
  ],
  "theme_color": "#0B1224",
  "background_color": "#0B1224",
  "display": "standalone"
}
```

## Colors

| Token | Hex | Use |
|---|---|---|
| navy | `#0B1224` | Main dark background; wordmark on light backgrounds |
| white | `#FFFFFF` | Wordmark on dark; the ن inside the bubble |
| sky | `#38BDF8` | Bubble gradient start |
| blue | `#3B82F6` | Bubble gradient middle; the UI accent (buttons, links, focus) |
| violet | `#8B5CF6` | Bubble gradient end only — not a UI color |
| slate-400 | `#94A3B8` | Tagline / secondary text on navy |
| slate-600 | `#475569` | Tagline / secondary text on white |

Bubble gradient: `linear-gradient(135deg, #38BDF8 0%, #3B82F6 50%, #8B5CF6 100%)`.
Machine-readable versions: `tokens/tokens.json`, `tokens/colors.css`.

## Fonts

- **Rakkas** (Arabic display) — only for the logo and short Arabic display headings.
- **Readex Pro** (400, 600) — tagline, UI and body text in both Latin and Arabic.

Both are free under the SIL Open Font License (`source/fonts/LICENSE-*.txt`) and on Google Fonts:
`https://fonts.googleapis.com/css2?family=Rakkas&family=Readex+Pro:wght@400;600&display=swap`

## Rules

- Use the files as they are. Don't redraw the ن, retype the wordmark, recolor the bubble, or add effects (shadows, outlines, glows).
- Use the dark version on dark or busy backgrounds and the light version on white. Never put the dark-background version's white wordmark on a light background.
- Keep clear space around the logo at least the height of the ن inside the bubble.
- Smallest sizes: mark 16 px, horizontal lockup 120 px wide, square logo 96 px.
- Circular crops (GitHub, some social apps) can clip the bubble's tail. Use `nutqtts-avatar-512.png`, which is padded for this.
- The English name "NutuqTTS" doesn't appear in the logo. Where non-Arabic readers need it, put it in text next to the logo (page title, alt text, tagline), not inside the logo files.

## Regenerating the files

```bash
cd source
pip install fonttools uharfbuzz
python build.py          # SVGs into ../logo/svg/
python build.py --png    # also PNGs and web icons (needs rsvg-convert from librsvg)
```

Edit the tokens at the top of `build.py` to change colors or the tagline. The script shapes Arabic with HarfBuzz so letters join correctly. It also adds the two dots above ق by hand, because the Rakkas build in `fonts/` is missing them.
