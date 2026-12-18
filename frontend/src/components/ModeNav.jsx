import { FileCode2, GitPullRequest, FolderGit2 } from 'lucide-react'
import { COLORS } from '../constants'
import Brand from './Brand'

const MODES = [
  { id: 'file', label: 'Single file', icon: FileCode2 },
  { id: 'repo', label: 'Repository', icon: FolderGit2 },
  { id: 'pr', label: 'Pull request', icon: GitPullRequest },
]

// Top bar: brand on the left, the three ways to use the tool on the right.
export default function ModeNav({ mode, onChange }) {
  return (
    <header
      className="sticky top-0 z-20 border-b backdrop-blur"
      style={{ backgroundColor: `${COLORS.bg}ee`, borderColor: COLORS.borderDefault }}
    >
      <nav aria-label="Analysis mode" className="mx-auto flex w-full max-w-6xl flex-wrap items-center justify-between gap-x-4 gap-y-2 px-5 py-2.5 sm:px-8">
        <Brand />
        <div
          role="tablist"
          className="flex w-full gap-1 rounded-[10px] border p-1 sm:inline-flex sm:w-auto"
          style={{ backgroundColor: COLORS.surface, borderColor: COLORS.borderDefault }}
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
                className="flex flex-1 items-center justify-center gap-1.5 whitespace-nowrap rounded-[7px] px-2 py-1.5 text-[13px] font-medium transition-all duration-150 sm:flex-none sm:px-3.5"
                style={{
                  color: active ? '#fff' : COLORS.textSecondary,
                  background: active ? COLORS.accent : 'transparent',
                }}
              >
                <Icon size={14} />
                {label}
              </button>
            )
          })}
        </div>
      </nav>
    </header>
  )
}
