// Fixed, project-defined mappings -- not model output, not fabricated.
// The app recommends a refactoring action; it never rewrites source code.
export const SMELL_LABELS = {
  long_method: 'Long Method',
  feature_envy: 'Feature Envy',
  god_class: 'God Class',
}

// Rule-based smells (measured thresholds, not model output) -- shown with a
// "rule" badge so nobody mistakes them for a Model Score.
export const RULE_SMELL_LABELS = {
  long_parameter_list: 'Long Parameter List',
  complex_method: 'Complex Method',
}

export const ALL_SMELL_LABELS = { ...SMELL_LABELS, ...RULE_SMELL_LABELS }

export const SMELL_COLORS = {
  long_method: '#8F6A00',
  feature_envy: '#C62F3B',
  god_class: '#0F6B78',
  long_parameter_list: '#4C5C99',
  complex_method: '#B5532F',
}

export const REFACTORING_RECOMMENDATIONS = {
  long_method: 'Extract Method',
  feature_envy: 'Move Method',
  god_class: 'Split Class',
}

// Only the types graph_builder.py can actually produce ("variable" is
// deliberately excluded from the schema -- see backend docstring).
export const NODE_TYPES = ['module', 'class', 'method', 'function', 'attribute', 'parameter', 'import']

// --- Design system tokens -------------------------------------------------
// Light paper palette: warm off-white ground, white panels, ink text, one olive-green accent.
export const COLORS = {
  bg: '#F6F4EE',
  surface: '#FFFFFF',
  surface2: '#FBFAF6',
  elevated: '#FFFFFF',
  hover: '#EFECE3',

  borderDefault: '#E3DFD3',
  borderStrong: '#CFCABB',
  divider: '#ECE8DC',

  textPrimary: '#1B1C18',
  textSecondary: '#55564D',
  textMuted: '#6E6C61',
  textDisabled: '#A9A699',

  accent: '#4F7A0A',
  accentHover: '#416508',
  accentMuted: '#E6EFCF',

  // Secondary (deep teal) and tertiary (terracotta clay) sit beside the olive primary:
  // an earthy trio. Secondary = links, info, calls; tertiary = warm emphasis.
  secondary: '#0F6B78',
  secondaryHover: '#0B5560',
  secondaryMuted: '#DCEEF0',
  tertiary: '#B5532F',
  tertiaryHover: '#97431F',
  tertiaryMuted: '#F7E4DB',

  success: '#2E8B57',
  warning: '#8F6A00',
  danger: '#C62F3B',
  info: '#0F6B78',

  // Same +15-ish lightness shift applied to the danger/error surfaces as
  // the base bg/surface scale above, so error banners don't read as a
  // leftover darker patch against the now-lighter theme.
  dangerBg: '#FBECEE',
  dangerBorder: '#F0C2C7',

  // Soft glows/shadows layered on top of the flat palette above -- additive
  // only, nothing existing was renamed or removed (several tests assert
  // exact COLORS.* values elsewhere, e.g. CodeGraph.test.jsx).
  glowAccent: 'rgba(79, 122, 10, 0.14)',
  glowAccentStrong: 'rgba(79, 122, 10, 0.28)',
  shadowCard: '0 1px 2px rgba(27, 28, 24, 0.05), 0 6px 20px rgba(27, 28, 24, 0.05)',
  shadowCardHover: '0 1px 2px rgba(27, 28, 24, 0.06), 0 12px 32px rgba(27, 28, 24, 0.10)',
}

export const NODE_TYPE_COLORS = {
  module: '#2F3029',
  class: '#4F7A0A',
  method: '#0F6B78',
  function: '#4C5C99',
  attribute: '#A67C00',
  parameter: '#7E9B6A',
  import: '#B5532F',
}

export const NODE_TYPE_SHAPES = {
  module: 'round-rectangle',
  class: 'round-rectangle',
  method: 'round-rectangle',
  function: 'round-rectangle',
  attribute: 'ellipse',
  parameter: 'ellipse',
  import: 'diamond',
}

export const EDGE_TYPE_COLORS = {
  contains: '#BDB9AB',
  calls: '#0F6B78',
  uses: '#4C5C99',
  accesses: '#A67C00',
  inherits: '#4F7A0A',
  imports: '#9A978A',
  belongs_to: '#BDB9AB',
}

// Cytoscape draws on a canvas, which cannot resolve CSS variables such as var(--font-mono).
export const GRAPH_FONT = 'JetBrains Mono, ui-monospace, Menlo, Consolas, monospace'

export const NOT_AVAILABLE = 'Not available from analysis.'

// --- repository-level view ---------------------------------------------------
export const SEVERITY_ORDER = ['high', 'medium', 'low']
export const SEVERITY_COLORS = { high: '#C62F3B', medium: '#C28F00', low: '#0F6B78' }
export const CATEGORY_LABELS = { code_smell: 'Code smells', duplication: 'Duplicated logic', architecture: 'Architecture' }
export const EDGE_KIND_LABELS = { import: 'imports', call: 'calls', inherit: 'inherits' }
export const EDGE_KIND_COLORS = { import: '#9A978A', call: '#0F6B78', inherit: '#4F7A0A' }
export const ROLE_LABELS = { hub: 'Hub', entry: 'Entry point', leaf: 'Leaf', isolated: 'Isolated' }
