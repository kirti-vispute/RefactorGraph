import { AlertCircle, Box, Braces, ChevronDown, ChevronRight, FileCode2, Folder, FunctionSquare } from 'lucide-react'
import { useState } from 'react'
import { ALL_SMELL_LABELS, COLORS, SMELL_COLORS } from '../constants'

const KIND_ICON = { class: Box, method: FunctionSquare, function: Braces }

function SmellDots({ smells }) {
  const entries = Object.entries(smells || {}).filter(([, n]) => n > 0)
  if (entries.length === 0) return null
  return (
    <span className="ml-auto flex shrink-0 items-center gap-1 pl-2">
      {entries.map(([smell, n]) => (
        <span
          key={smell}
          title={`${n} × ${ALL_SMELL_LABELS[smell] ?? smell}`}
          className="rounded-full px-1.5 text-[10px] font-semibold tabular-nums"
          style={{ backgroundColor: `${SMELL_COLORS[smell]}26`, color: SMELL_COLORS[smell] }}
        >
          {n}
        </span>
      ))}
    </span>
  )
}

function DefNode({ node, depth }) {
  const [open, setOpen] = useState(false)
  const Icon = KIND_ICON[node.kind] ?? Braces
  const hasKids = node.children?.length > 0
  return (
    <li>
      <div className="flex items-center gap-1.5 py-[3px] pr-2 text-[12px]" style={{ paddingLeft: depth * 14 + 8, color: COLORS.textSecondary }}>
        {hasKids ? (
          <button type="button" aria-label={open ? 'Collapse' : 'Expand'} onClick={() => setOpen(!open)} className="shrink-0">
            {open ? <ChevronDown size={12} /> : <ChevronRight size={12} />}
          </button>
        ) : (
          <span className="w-3 shrink-0" />
        )}
        <Icon size={12} className="shrink-0" style={{ color: node.kind === 'class' ? '#4F7A0A' : COLORS.info }} />
        <span className="truncate font-mono" style={{ color: COLORS.textPrimary }}>{node.async ? 'async ' : ''}{node.name}</span>
        <span className="shrink-0 text-[10px]" style={{ color: COLORS.textMuted }}>L{node.line_start}–{node.line_end}</span>
        {(node.smells || []).map((s) => (
          <span
            key={s.smell} className="shrink-0 rounded px-1 text-[9px] font-semibold uppercase"
            style={{ backgroundColor: `${SMELL_COLORS[s.smell]}26`, color: SMELL_COLORS[s.smell] }}
            title={s.detector === 'rule' ? 'rule-based' : s.detector === 'metrics' ? `metrics meet the definition (model ${(s.score * 100).toFixed(1)}%)` : `model score ${(s.score * 100).toFixed(1)}%`}
          >
            {ALL_SMELL_LABELS[s.smell]}
          </span>
        ))}
      </div>
      {hasKids && open && (
        <ul>{node.children.map((c) => <DefNode key={c.id} node={c} depth={depth + 1} />)}</ul>
      )}
    </li>
  )
}

function FileNode({ node, depth, selectedPath, onSelect }) {
  const [open, setOpen] = useState(false)
  const selected = selectedPath === node.path
  const failed = node.status && node.status !== 'ok'
  return (
    <li>
      <div
        className="flex cursor-pointer items-center gap-1.5 border-l-2 py-1 pr-2 text-[13px] transition-colors"
        style={{
          paddingLeft: depth * 14 + 6,
          borderLeftColor: selected ? COLORS.accent : 'transparent',
          backgroundColor: selected ? COLORS.hover : 'transparent',
        }}
        onClick={() => onSelect(node)}
      >
        <button
          type="button" aria-label={open ? 'Collapse definitions' : 'Expand definitions'}
          onClick={(e) => { e.stopPropagation(); setOpen(!open) }} className="shrink-0" disabled={!node.defs?.length}
        >
          {node.defs?.length ? (open ? <ChevronDown size={13} /> : <ChevronRight size={13} />) : <span className="inline-block w-[13px]" />}
        </button>
        {failed ? <AlertCircle size={13} style={{ color: COLORS.danger }} /> : <FileCode2 size={13} style={{ color: COLORS.accent }} />}
        <span className="truncate font-mono" style={{ color: failed ? COLORS.danger : COLORS.textPrimary }}>{node.name}</span>
        <SmellDots smells={node.smells} />
      </div>
      {open && node.defs?.length > 0 && <ul>{node.defs.map((d) => <DefNode key={d.id} node={d} depth={depth + 1} />)}</ul>}
    </li>
  )
}

function DirNode({ node, depth, selectedPath, onSelect }) {
  const [open, setOpen] = useState(depth < 2)
  return (
    <li>
      <button
        type="button" onClick={() => setOpen(!open)}
        className="flex w-full items-center gap-1.5 py-1 pr-2 text-left text-[13px]" style={{ paddingLeft: depth * 14 + 6, color: COLORS.textSecondary }}
      >
        {open ? <ChevronDown size={13} /> : <ChevronRight size={13} />}
        <Folder size={13} style={{ color: COLORS.warning }} />
        <span className="truncate font-mono">{node.name}</span>
      </button>
      {open && (
        <ul>
          {node.children.map((c) => <TreeNode key={c.path} node={c} depth={depth + 1} selectedPath={selectedPath} onSelect={onSelect} />)}
        </ul>
      )}
    </li>
  )
}

function TreeNode(props) {
  return props.node.type === 'dir' ? <DirNode {...props} /> : <FileNode {...props} />
}

export default function RepoTree({ tree, selectedPath, onSelect }) {
  return (
    <ul role="tree" aria-label="Repository syntax tree" className="py-1">
      {tree.children.map((c) => <TreeNode key={c.path} node={c} depth={0} selectedPath={selectedPath} onSelect={onSelect} />)}
    </ul>
  )
}
