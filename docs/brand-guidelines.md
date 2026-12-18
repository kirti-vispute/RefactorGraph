# RefactorGraph brand guidelines

Source of truth for the look of the web app. The tokens below live in
`frontend/src/constants.js` (`COLORS`) and `frontend/src/index.css` (`:root`);
change them in both places.

## Idea

Code, read as a graph. The interface is a light paper workspace: warm off-white ground, white panels,
ink text. One olive-green signal colour marks what matters (the active control,
the node in focus).

## Voice

- Plain and exact. Say what was measured and how ("7 parameters (limit 5)").
- Recommend, never claim. The tool suggests a refactoring; it never edits code.
- No hype words. A score is a "Model Score", not a probability of being right.

## Colour

| Role | Token | Hex |
|---|---|---|
| Ground | `bg` | `#F6F4EE` |
| Panel | `surface` / `surface2` | `#FFFFFF` / `#FBFAF6` |
| Border | `borderDefault` | `#E3DFD3` |
| Text | `textPrimary` / `textSecondary` / `textMuted` | `#1B1C18` / `#55564D` / `#6E6C61` |
| Primary (olive) | `accent` / `accentHover` | `#4F7A0A` / `#416508` |
| Secondary (deep teal) | `secondary` / `secondaryHover` | `#0F6B78` / `#0B5560` |
| Tertiary (terracotta) | `tertiary` / `tertiaryHover` | `#B5532F` / `#97431F` |
| Danger / Warning / Success / Info | | `#C62F3B` / `#8F6A00` / `#2E8B57` / `#0F6B78` |

Accent on the ground is about 5:1, secondary text 7:1, muted text 4.8:1. No violet
anywhere: smell and node colours are chosen to stay distinct from the accent.

Roles: primary = the active control and the focus ring; secondary = links, info and
"calls" edges; tertiary = warm emphasis (search hits, imports, complex methods).

Smell colours: Long Method gold, Feature Envy crimson, God Class teal,
Long Parameter List slate blue, Complex Method terracotta.

Graph nodes: module ink, class olive, method teal, function slate, attribute gold,
parameter sage, import terracotta. Nodes are rounded squares for code units, circles
for members, diamonds for imports and hubs.

## Type

- Display: Instrument Serif, regular, tight (`-0.02em`); the accent word is italic green.
- UI: Geist 400/500/600.
- Code and labels: JetBrains Mono.
- Canvas graphs cannot read CSS variables, so they use `GRAPH_FONT` from `constants.js`.

## Logo

Three nodes joined by edges: a refactoring graph in miniature. Lime on an ink tile,
`frontend/public/favicon.svg`. Keep clear space of one node diameter; do not
recolour, stretch or add effects.

## Components

- One primary button: solid olive green, white text, lifts 1px on hover.
- Cards: 1px border, 8-10px radius, lift 2px on hover only when they are interactive.
- Section headings use the serif display style; panel titles stay in Geist 15px.
- Motion: one page entrance on load, 150-200 ms hover transitions, none under
  `prefers-reduced-motion`.
