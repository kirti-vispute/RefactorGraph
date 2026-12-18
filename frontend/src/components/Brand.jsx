// Logo mark (three joined nodes, same as favicon.svg) + serif wordmark.
export function Mark({ size = 28, className = '' }) {
  return (
      <svg width={size} height={size} className={className} viewBox="0 0 64 64" fill="none" aria-hidden="true">
        <rect width="64" height="64" rx="14" fill="#1B1C18" />
        <path d="M20 20 44 26 32 46Z" stroke="#C8F169" strokeWidth="3" strokeLinejoin="round" />
        <circle cx="20" cy="20" r="6" fill="#C8F169" />
        <circle cx="44" cy="26" r="5" fill="#F2F0E8" />
        <circle cx="32" cy="46" r="5" fill="#C8F169" />
      </svg>
  )
}

export default function Brand({ className = '' }) {
  return (
    <span className={`inline-flex items-center gap-2.5 ${className}`}>
      <Mark />
      <span className="rg-display text-[24px] leading-none">Refactor<em>Graph</em></span>
    </span>
  )
}
