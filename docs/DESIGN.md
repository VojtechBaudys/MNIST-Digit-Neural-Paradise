# Design — direction C, "Swiss"

Strict, typographic and flat. It should look like a well-set printed manual, not a generated SaaS template.
Reference mockup: the "C — Švýcarský" artboard on the style canvas.

## Tokens (`src/styles/tokens.css`)

```css
:root {
  --bg: #FFFFFF;
  --ink: #111111;        /* text, primary buttons, positive weights */
  --dim: #595959;        /* secondary text, labels (7:1 on white) */
  --soft: #E4E4E4;       /* hairlines, bar tracks, empty cells */
  --accent: #D7261E;     /* ~4.9:1 on white; see "Accent use" */
  --accent-a: rgba(215, 38, 30, var(--a, 1));

  --font-sans: 'Archivo', system-ui, sans-serif;     /* 400 500 700 800 */
  --font-mono: 'IBM Plex Mono', ui-monospace, monospace;

  --s1: 4px; --s2: 8px; --s3: 12px; --s4: 16px; --s5: 20px; --s6: 24px; --s8: 32px; --s12: 48px;
  --rule: 3px solid var(--ink);   /* section separator */
  --hair: 1px solid var(--soft);
  --radius: 0;
  --page-max: 1280px;
}
```

Self-host the fonts (woff2 in `public/fonts/`, `font-display: swap`). Do not load them from the Google Fonts CDN at runtime.

## Typography

- Page title: Archivo 800, 72px, line-height 0.95, letter-spacing -0.03em. One per screen ("Practice", "Train", …).
- Section label: Archivo 700, 13px, format `01 / input` (number, thin space, slash, lowercase name).
- Body: Archivo 400, 14px, line-height 1.45. Max width ~60ch for prose.
- **All numbers** (metrics, probabilities, counts, hyperparameters, axis ticks) use IBM Plex Mono with `font-variant-numeric: tabular-nums`, 11 to 12px for meta and 20px for headline stats.

## Layout

- Max width 1280px, 28px side padding, 20px gaps.
- Sections have **no boxes or backgrounds**. A section is a 3px black top rule, 14px padding above the content, and a label.
- Main screens use a 3-column flex row (`1 1 260px` / `3 1 480px` / `1 1 280px`) that wraps to one column on narrow screens.
- No sticky sidebars, no `100vh` layouts.

## Components

- Primary button: black fill, white text, 44px min height, 0 radius, 13px/600.
  Secondary button: 1px black outline, transparent background.
  The only state change is a background swap on hover/active. No transitions over 120ms.
- Nav: plain text links. The active link is ink + 600 weight + a 2px accent underline.
- Probability bars: 8px tall, track `--soft`, fill `--ink`. The predicted or target class uses `--accent`.
- Lists: rows separated by `--hair`, label on the left, mono meta on the right.
- Inputs: 1px ink border, 0 radius, 44px height, mono for numeric inputs.

## Accent use (only these)

1. Active nav underline
2. The target or predicted class (practice and live prediction)
3. Negative weights and gradients in the network graph
4. Errors and warnings (camera denied, no hand detected)
5. Confusion-matrix intensity

Positive weights are ink and negative weights are accent: they differ in lightness, not just hue.
In the network graph, negative edges are also drawn at slightly lower opacity, so the sign stays readable in greyscale.

## Forbidden ("looks like AI")

Gradients of any kind, glassmorphism or blur, drop shadows, glow or neon, rounded "card" grids, coloured left-border cards,
emoji, icon packs, purple/indigo/teal palettes, Inter as the main font, hero illustrations, fake avatars,
skeleton shimmer, confetti, gratuitous motion and spring animations, and copy like "AI-powered", "magic", "unlock" or exclamation marks.

## Copy tone

Short, factual, second person. Examples: "Hold the letter for one second." · "No hand in view." ·
"Your camera stays on this device." Sentence case everywhere except the page title.

## Motion

Only motion that carries information: signal pulses along network edges during a forward pass,
live bar updates, chart lines extending. Respect `prefers-reduced-motion` (no pulses, instant updates).

## Accessibility

Real `<button>`, `<a>`, `<label>` and `<input>` elements. Visible focus ring: 2px ink outline with 2px offset.
Text contrast is at least 4.5:1. Every canvas visualization has an `aria-label` summary plus a text alternative
(e.g. the top-3 predictions as text). Touch targets are at least 44px.
