// Shape mirrors backend/app/schemas.py::AnalyzeResponse exactly -- used
// across component tests so a schema drift shows up as one fixture edit,
// not a silent mismatch scattered across files.
export const MOCK_ANALYSIS = {
  summary: {
    filename: 'school.py',
    n_classes: 1,
    n_methods: 1,
    n_functions: 1,
    n_nodes: 6,
    n_edges: 3,
    n_detected: 2,
  },
  graph: {
    nodes: [
      { id: 'module:0', type: 'module', name: 'school.py', line_start: 1, line_end: 10 },
      { id: 'class:0', type: 'class', name: 'Course', line_start: 2, line_end: 5 },
      { id: 'method:0', type: 'method', name: 'Course.get_marks', line_start: 3, line_end: 5 },
      { id: 'function:0', type: 'function', name: 'helper', line_start: 7, line_end: 8 },
      { id: 'parameter:0', type: 'parameter', name: 'Course.get_marks.self', line_start: null, line_end: null },
    ],
    edges: [
      { source: 'module:0', target: 'class:0', type: 'contains' },
      { source: 'class:0', target: 'method:0', type: 'contains' },
      { source: 'module:0', target: 'function:0', type: 'contains' },
    ],
  },
  long_method: [
    {
      node_id: 'method:0', name: 'Course.get_marks', node_type: 'method', probability: 0.91, predicted: true,
      file: 'school.py', class_name: 'Course', line_start: 3, line_end: 5,
      explanation: 'loc=3, statements=1, params=1, self_access=0, external_access=0',
    },
    {
      node_id: 'function:0', name: 'helper', node_type: 'function', probability: 0.12, predicted: false,
      file: 'school.py', class_name: null, line_start: 7, line_end: 8,
      explanation: 'loc=2, statements=1, params=0, self_access=0, external_access=0',
    },
  ],
  feature_envy: [
    {
      node_id: 'method:0', name: 'Course.get_marks', node_type: 'method', probability: 0.05, predicted: false,
      file: 'school.py', class_name: 'Course', line_start: 3, line_end: 5,
      explanation: 'loc=3, statements=1, params=1, self_access=0, external_access=0',
    },
  ],
  god_class: [
    {
      node_id: 'class:0', name: 'Course', node_type: 'class', probability: 0.77, predicted: true,
      file: 'school.py', class_name: 'Course', line_start: 2, line_end: 5,
      explanation: 'loc=4, methods=1, fields=0',
    },
  ],
}

// Shape mirrors backend/app/repo_analysis.py::analyze_repo's overview.
export const MOCK_REPO_OVERVIEW = {
  meta: { source: 'github', name: 'octo/demo', ref: 'main', description: 'Demo repo' },
  summary: {
    n_py_found: 3, n_files_analyzed: 2, n_parse_errors: 1, n_skipped: 0, truncated: false,
    n_classes: 1, n_methods: 2, n_functions: 1, total_loc: 1234, n_import_edges: 1,
    smell_totals: { long_method: 1, feature_envy: 0, god_class: 0, long_parameter_list: 1, complex_method: 0 },
    n_model_detected: 1, n_rule_detected: 1,
  },
  integrity: { files_checked: 2, files_ok: 2, ok: true, mismatched_files: [] },
  files: [
    { path: 'pkg/core.py', loc: 40, status: 'ok', n_classes: 1, n_methods: 2, n_functions: 1, n_flagged: 2, smells: { long_method: 1, long_parameter_list: 1 } },
    { path: 'pkg/util.py', loc: 10, status: 'ok', n_classes: 0, n_methods: 0, n_functions: 0, n_flagged: 0, smells: {} },
    { path: 'pkg/broken.py', loc: 3, status: 'parse_error', error: 'invalid syntax (line 1)', n_flagged: 0, smells: {} },
  ],
  tree: {
    type: 'dir', name: '', path: '', children: [{
      type: 'dir', name: 'pkg', path: 'pkg', children: [
        {
          type: 'file', name: 'core.py', path: 'pkg/core.py', status: 'ok', smells: { long_method: 1, long_parameter_list: 1 },
          defs: [{ id: 'pkg/core.py:3', kind: 'class', name: 'Engine', line_start: 3, line_end: 30, smells: [], children: [
            { id: 'pkg/core.py:4', kind: 'method', name: 'run', line_start: 4, line_end: 29, smells: [{ smell: 'long_method', label: 'Long Method', detector: 'model', score: 0.93 }], children: [] },
          ] }],
        },
        { type: 'file', name: 'util.py', path: 'pkg/util.py', status: 'ok', smells: {}, defs: [] },
        { type: 'file', name: 'broken.py', path: 'pkg/broken.py', status: 'parse_error', error: 'invalid syntax (line 1)', smells: {}, defs: [] },
      ],
    }],
  },
  import_edges: [{ source: 'pkg/core.py', target: 'pkg/util.py', names: ['helper'], lineno: 1 }],
  external_imports: [{ name: 'os', kind: 'stdlib', count: 2 }, { name: 'requests', kind: 'third_party', count: 1 }],
  skipped: [],
  top_findings: [
    { smell: 'long_method', label: 'Long Method', detector: 'model', name: 'Engine.run', file: 'pkg/core.py', line_start: 4, line_end: 29, score: 0.93, detail: 'loc=26' },
    { smell: 'long_parameter_list', label: 'Long Parameter List', detector: 'rule', name: 'many', file: 'pkg/core.py', line_start: 31, line_end: 33, score: null, detail: '7 parameters (limit 5)' },
  ],
  hotspots: [{ path: 'pkg/core.py', n_flagged: 2, smells: { long_method: 1 } }],
  graph: {
    nodes: [
      { id: 'pkg/core.py', label: 'core.py', module: 'pkg', is_test: false, loc: 40, n_flagged: 2, fan_in: 0, fan_out: 1, calls_in: 0, calls_out: 2, instability: 1, in_cycle: false, cycle_id: null, roles: ['entry'], hotspot_score: 5, n_findings: 3, severity: { high: 2, medium: 0, low: 1 }, max_severity: 'high' },
      { id: 'pkg/util.py', label: 'util.py', module: 'pkg', is_test: false, loc: 10, n_flagged: 0, fan_in: 1, fan_out: 0, calls_in: 2, calls_out: 0, instability: 0, in_cycle: false, cycle_id: null, roles: ['leaf'], hotspot_score: 1, n_findings: 1, severity: { high: 0, medium: 1, low: 0 }, max_severity: 'medium' },
    ],
    edges: [{ source: 'pkg/core.py', target: 'pkg/util.py', kinds: ['import', 'call'], import_names: ['helper'], calls: 2, call_names: [{ name: 'helper', count: 2 }], inherits: [], weak: false, weight: 3 }],
    modules: [{ module: 'pkg', n_files: 2, loc: 50, n_flagged: 2, internal_edges: 1, out_edges: 0, in_edges: 0, depends_on: [], cohesion: 1 }],
    summary: {
      n_nodes: 2, n_edges: 1, n_import_edges: 1, n_call_edges: 1, n_inherit_edges: 0, n_weak_edges: 0, n_calls_resolved: 2, n_isolated: 0, n_cycles: 0, n_files_in_cycles: 0, n_hubs: 0,
      most_depended_on: [{ id: 'pkg/util.py', fan_in: 1 }], most_dependent: [{ id: 'pkg/core.py', fan_out: 1 }],
      hotspots: [{ id: 'pkg/core.py', score: 5, fan_in: 0, fan_out: 1, n_flagged: 2, in_cycle: false }],
      thresholds: { coupling_fan_out: 10, hub_fan_in: 8, hub_fan_out: 8 }, limits: 'Detected: imports, calls to imported functions/classes, class inheritance.',
    },
  },
  findings: [
    { id: 0, category: 'code_smell', kind: 'long_method', label: 'Long Method', detector: 'model', severity: 'high', title: 'Engine.run', explanation: 'loc=26', refactoring: 'Extract Method', locations: [{ file: 'pkg/core.py', line_start: 4, line_end: 29, name: 'Engine.run' }], files: ['pkg/core.py'], modules: ['pkg'], score: 0.93, verdict: 'confirmed', evidence: [{ label: 'Statements', value: 21, op: '>=', threshold: 15, met: true }] },
    { id: 1, category: 'duplication', kind: 'duplicated_logic', label: 'Duplicated Logic', detector: 'ast-clone', severity: 'medium', title: '2 copies of helper', explanation: '2 structurally identical definitions across 2 file(s)', refactoring: 'Extract the shared logic into one function', locations: [{ file: 'pkg/core.py', line_start: 10, line_end: 20, name: 'helper' }, { file: 'pkg/util.py', line_start: 1, line_end: 9, name: 'helper' }], files: ['pkg/core.py', 'pkg/util.py'], modules: ['pkg'], score: 1, verdict: null, evidence: [] },
    { id: 2, category: 'code_smell', kind: 'long_parameter_list', label: 'Long Parameter List', detector: 'rule', severity: 'low', title: 'many', explanation: '7 parameters (limit 5)', refactoring: 'Introduce Parameter Object', locations: [{ file: 'pkg/core.py', line_start: 31, line_end: 33, name: 'many' }], files: ['pkg/core.py'], modules: ['pkg'], score: null, verdict: null, evidence: [{ label: 'parameters', value: 7, op: '>', threshold: 5, met: true }] },
  ],
  findings_truncated: false,
  report: {
    totals: {
      findings: 3, by_severity: { high: 1, medium: 1, low: 1 }, by_category: { code_smell: 2, duplication: 1, architecture: 0 },
      severity_by_category: { code_smell: { high: 1, medium: 0, low: 1 }, duplication: { high: 0, medium: 1, low: 0 }, architecture: { high: 0, medium: 0, low: 0 } },
      files_total: 2, files_affected: 2, modules_total: 1, modules_affected: 1, findings_per_kloc: 60,
    },
    by_kind: [{ kind: 'long_method', label: 'Long Method', category: 'code_smell', count: 1, high: 1, medium: 0, low: 0 }, { kind: 'duplicated_logic', label: 'Duplicated Logic', category: 'duplication', count: 1, high: 0, medium: 1, low: 0 }],
    affected_files: [{ path: 'pkg/core.py', module: 'pkg', total: 3, high: 1, medium: 1, low: 1 }, { path: 'pkg/util.py', module: 'pkg', total: 1, high: 0, medium: 1, low: 0 }],
    modules: [{ module: 'pkg', n_files: 2, loc: 50, n_flagged: 2, internal_edges: 1, out_edges: 0, in_edges: 0, depends_on: [], cohesion: 1, n_findings: 3, high: 1, medium: 1, low: 1, density: 60 }],
    severity_method: 'Heuristic: model smells by score and metric agreement.',
  },
}
