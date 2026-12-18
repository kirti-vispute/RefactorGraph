import { COLORS, SEVERITY_COLORS, SEVERITY_ORDER } from '../constants'
import FindingCard from './FindingCard'
import { SeverityBar } from './Severity'

function Card({ title, children, action, className = '' }) {
  return (
    <section className={`rounded-[10px] border p-4 ${className}`} style={{ backgroundColor: COLORS.surface, borderColor: COLORS.borderDefault }}>
      <div className="mb-3 flex items-baseline justify-between gap-2">
        <h3 className="text-[13px] font-semibold" style={{ color: COLORS.textPrimary }}>{title}</h3>
        {action}
      </div>
      {children}
    </section>
  )
}

function Chip({ children, color = COLORS.textSecondary, title }) {
  return <span title={title} className="rounded-full border px-2 py-0.5 text-[11px]" style={{ borderColor: `${color}55`, color }}>{children}</span>
}

function LinkButton({ onClick, children }) {
  return <button type="button" onClick={onClick} className="text-xs hover:underline" style={{ color: COLORS.info }}>{children}</button>
}

/**
 * Repository-wide report. Each number appears once: severity totals in the
 * first card, the per-kind breakdown below it, then where the problems live
 * (hotspot files, modules). File-level detail is one click away.
 */
export default function RepoOverview({ overview, onSelectFile, onModule, onSeeFindings }) {
  const { report, graph, findings } = overview
  const t = report.totals
  const gs = graph.summary
  const cross = findings.filter((f) => f.category !== 'code_smell')
  const hotspots = [...graph.nodes].filter((n) => n.hotspot_score > 0).sort((a, b) => b.hotspot_score - a.hotspot_score).slice(0, 8)
  const kindsTotal = overview.summary.n_model_detected > 0 || overview.summary.n_metric_only > 0

  return (
    <div className="space-y-4">
      <div className="grid gap-4 md:grid-cols-3">
        <Card title="Findings">
          <div className="flex items-baseline gap-2">
            <span className="text-3xl font-semibold tabular-nums" style={{ color: COLORS.textPrimary }}>{t.findings}</span>
            {t.findings_per_kloc != null && <span className="text-xs" style={{ color: COLORS.textMuted }}>{t.findings_per_kloc} per 1k lines</span>}
          </div>
          <div className="my-3"><SeverityBar counts={t.by_severity} /></div>
          <div className="flex gap-4 text-xs">
            {SEVERITY_ORDER.map((s) => (
              <span key={s} style={{ color: t.by_severity[s] ? SEVERITY_COLORS[s] : COLORS.textDisabled }}>
                <b className="tabular-nums">{t.by_severity[s]}</b> {s}
              </span>
            ))}
          </div>
        </Card>

        <Card title="Where">
          <dl className="space-y-2 text-sm">
            <div className="flex items-baseline justify-between"><dt style={{ color: COLORS.textSecondary }}>Files affected</dt><dd className="tabular-nums" style={{ color: COLORS.textPrimary }}><b className="text-xl font-semibold">{t.files_affected}</b> / {t.files_total}</dd></div>
            <div className="flex items-baseline justify-between"><dt style={{ color: COLORS.textSecondary }}>Modules affected</dt><dd className="tabular-nums" style={{ color: COLORS.textPrimary }}><b className="text-xl font-semibold">{t.modules_affected}</b> / {t.modules_total}</dd></div>
          </dl>
        </Card>

        <Card title="Dependencies">
          <div className="flex items-baseline gap-2">
            <span className="text-3xl font-semibold tabular-nums" style={{ color: COLORS.textPrimary }}>{gs.n_edges}</span>
            <span className="text-xs" style={{ color: COLORS.textMuted }}>links between files</span>
          </div>
          <p className="mt-1 text-xs" style={{ color: COLORS.textMuted }}>
            {gs.n_import_edges} imports · {gs.n_call_edges} with calls · {gs.n_inherit_edges} inheritance
          </p>
          <div className="mt-3 flex flex-wrap gap-1.5">
            <Chip color={gs.n_cycles ? COLORS.danger : COLORS.success}>{gs.n_cycles} import cycle{gs.n_cycles === 1 ? '' : 's'}</Chip>
            <Chip color={gs.n_hubs ? COLORS.warning : COLORS.success}>{gs.n_hubs} hub{gs.n_hubs === 1 ? '' : 's'}</Chip>
            <Chip title="Files nothing imports and that import nothing in the repository">{gs.n_isolated} isolated</Chip>
          </div>
        </Card>
      </div>

      <Card title="By type">
        <ul className="space-y-1.5">
          {report.by_kind.length === 0 && <li className="text-xs" style={{ color: COLORS.success }}>No findings.</li>}
          {report.by_kind.map((k) => (
            <li key={k.kind} className="flex items-center gap-3 text-xs">
              <span className="w-44 shrink-0 truncate" style={{ color: COLORS.textPrimary }}>{k.label}</span>
              <div className="flex-1"><SeverityBar counts={k} height={6} /></div>
              <span className="w-8 text-right tabular-nums" style={{ color: COLORS.textSecondary }}>{k.count}</span>
            </li>
          ))}
        </ul>
        {kindsTotal && (
          <p className="mt-3 text-[11px]" style={{ color: COLORS.textMuted }}>
            Of {overview.summary.n_model_detected} model flags, {overview.summary.n_model_confirmed ?? 0} are confirmed by metrics and {overview.summary.n_model_unconfirmed ?? 0} are lower confidence.{' '}
            {report.severity_method}
          </p>
        )}
      </Card>

      {cross.length > 0 && (
        <Card title="Cross-file & architectural issues" action={cross.length > 4 && <LinkButton onClick={onSeeFindings}>All {cross.length} in Findings →</LinkButton>}>
          <ul className="-mx-4 -mb-4 divide-y border-t" style={{ borderColor: COLORS.divider }}>
            {cross.slice(0, 4).map((f) => <FindingCard key={f.id} f={f} onSelectFile={onSelectFile} />)}
          </ul>
        </Card>
      )}

      {hotspots.length > 0 && (
        <Card title="Hotspot files" action={<span className="text-[11px]" style={{ color: COLORS.textMuted }}>findings + connectivity</span>}>
          <table className="w-full text-left text-xs">
            <thead style={{ color: COLORS.textMuted }}>
              <tr><th className="py-1 font-medium">File</th><th className="py-1 font-medium">Findings</th><th className="py-1 text-right font-medium" title="files that depend on it">Used by</th><th className="py-1 text-right font-medium" title="files it depends on">Uses</th></tr>
            </thead>
            <tbody>
              {hotspots.map((n) => (
                <tr key={n.id} className="border-t" style={{ borderColor: COLORS.divider }}>
                  <td className="max-w-0 py-1.5 pr-3">
                    <button type="button" onClick={() => onSelectFile(n.id)} className="block max-w-full truncate font-mono hover:underline" style={{ color: COLORS.info }}>{n.id}</button>
                  </td>
                  <td className="w-44 py-1.5 pr-3">
                    <div className="flex items-center gap-2"><span className="w-5 tabular-nums" style={{ color: COLORS.textSecondary }}>{n.n_findings}</span><div className="flex-1"><SeverityBar counts={n.severity} height={5} /></div></div>
                  </td>
                  <td className="w-14 py-1.5 text-right tabular-nums">{n.fan_in}</td>
                  <td className="w-14 py-1.5 text-right tabular-nums">{n.fan_out}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </Card>
      )}

      {report.modules.length > 1 && (
        <Card title="Modules" action={<span className="text-[11px]" style={{ color: COLORS.textMuted }}>click to filter findings</span>}>
          <table className="w-full text-left text-xs">
            <thead style={{ color: COLORS.textMuted }}>
              <tr><th className="py-1 font-medium">Directory</th><th className="py-1 text-right font-medium">Files</th><th className="py-1 text-right font-medium">Lines</th><th className="py-1 font-medium pl-4">Findings</th><th className="py-1 text-right font-medium" title="share of its dependencies that stay inside the module">Cohesion</th></tr>
            </thead>
            <tbody>
              {report.modules.map((m) => (
                <tr key={m.module} className="border-t" style={{ borderColor: COLORS.divider }}>
                  <td className="py-1.5"><button type="button" onClick={() => onModule(m.module)} className="font-mono hover:underline" style={{ color: COLORS.info }} title="Show this module's findings">{m.module}</button></td>
                  <td className="py-1.5 text-right tabular-nums">{m.n_files}</td>
                  <td className="py-1.5 text-right tabular-nums">{m.loc.toLocaleString()}</td>
                  <td className="w-44 py-1.5 pl-4"><div className="flex items-center gap-2"><span className="w-5 tabular-nums" style={{ color: COLORS.textSecondary }}>{m.n_findings}</span><div className="flex-1"><SeverityBar counts={m} height={5} /></div></div></td>
                  <td className="py-1.5 text-right tabular-nums">{m.cohesion ?? '–'}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </Card>
      )}
    </div>
  )
}
