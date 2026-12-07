# Brand assets for نطق (NutuqTTS)

This folder holds the finished logo and brand tokens. Read `README.md` for the full guide; the essentials:

- Use the existing files in `logo/svg/` (prefer SVG) and `web/`. Never recreate the logo in code, CSS or a new SVG, and never retype the wordmark نطق in a font as a substitute for the logo files.
- Dark backgrounds → `nutqtts-horizontal.svg` / `nutqtts-logo.svg`. White backgrounds → the `-light` versions. Icon only → `nutqtts-mark.svg`.
- Colors come from `tokens/colors.css` or `tokens/tokens.json`. The UI accent is blue `#3B82F6`; violet `#8B5CF6` belongs to the bubble gradient only.
- Fonts: Readex Pro for UI and body text (Latin and Arabic), Rakkas only for short Arabic display headings.
- Arabic UI is right-to-left: set `lang="ar" dir="rtl"` where Arabic text appears.
- Always give the logo alt text, e.g. `alt="نطق — Arabic Text to Speech"`.
- To change the logo itself, edit `source/build.py` and rerun it; don't hand-edit the SVG paths. Copying files into a project (e.g. `public/`) is fine.
