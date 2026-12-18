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
}
