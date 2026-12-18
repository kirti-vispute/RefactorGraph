import { FileCode2, GitPullRequest, FolderGit2 } from 'lucide-react'
import { COLORS } from '../constants'

const MODES = [
  { id: 'file', label: 'Single file', icon: FileCode2 },
  { id: 'repo', label: 'Repository', icon: FolderGit2 },
  { id: 'pr', label: 'Pull request', icon: GitPullRequest },
]

// Segmented switch between the three ways to use the tool. Lives above the
// page content; the page headings themselves are unchanged.
export default function ModeNav({ mode, onChange }) {
  return (
    <nav aria-label="Analysis mode" className="mx-auto w-full max-w-5xl px-5 pt-6 sm:px-8">
      <div
        role="tablist"
        className="inline-flex gap-1 rounded-[12px] border p-1 backdrop-blur"
        style={{ backgroundColor: `${COLORS.surface}cc`, borderColor: COLORS.borderDefault }}
      >
        {MODES.map(({ id, label, icon: Icon }) => {
          const active = mode === id
          return (
            <button
              key={id}
              role="tab"
              type="button"
              aria-selected={active}
              onClick={() => onChange(id)}
              className="flex items-center gap-1.5 rounded-[8px] px-3.5 py-1.5 text-[13px] font-medium transition-all duration-150"
              style={{
                color: active ? COLORS.bg : COLORS.textSecondary,
                background: active ? `linear-gradient(135deg, ${COLORS.accentHover}, ${COLORS.info})` : 'transparent',
                boxShadow: active ? `0 4px 16px ${COLORS.glowAccentStrong}` : 'none',
              }}
            >
              <Icon size={14} />
              {label}
            </button>
          )
        })}
      </div>
    </nav>
  )
}
