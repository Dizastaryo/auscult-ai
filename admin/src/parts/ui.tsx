import { useEffect, useState, type ReactNode } from 'react'
import type { Verdict } from '../api'
import { VERDICT } from '../format'

// The mark of Tyńda: a shield with a stethoscope (blue shield, white stethoscope on light surfaces).
export const Logo = ({ size = 32 }: { size?: number }) => (
  <svg width={size} height={size} viewBox="0 0 100 100" aria-hidden="true">
    <defs>
      <linearGradient id="lg-admin" x1="0" y1="0" x2="0" y2="1">
        <stop offset="0" stopColor="#2F80ED" />
        <stop offset="1" stopColor="#1D4E89" />
      </linearGradient>
    </defs>
    <path d="M50 8 L84 21 L84 47 C 84 70 70 84 50 93 C 30 84 16 70 16 47 L16 21 Z" fill="url(#lg-admin)" />
    <circle cx="37" cy="27" r="3.6" fill="#fff" />
    <circle cx="63" cy="27" r="3.6" fill="#fff" />
    <path d="M37 30 C 35 44 41 50 50 52 C 59 50 65 44 63 30 M50 52 L50 61 C 50 67 53 70 57.5 70" fill="none" stroke="#fff" strokeWidth="4.6"
          strokeLinecap="round" />
    <circle cx="64" cy="70" r="6.8" fill="none" stroke="#fff" strokeWidth="4.6" />
  </svg>
)

// Icons: one stroke family, 24 grid.
const P: Record<string, string> = {
  overview: 'M4 13h4v7H4zM10 8h4v12h-4zM16 4h4v16h-4z',
  wa: 'M12 3a9 9 0 0 0-7.8 13.5L3 21l4.6-1.2A9 9 0 1 0 12 3Zm-3 5.5c.3-.6.6-.6 1-.6h.5c.2 0 .4 0 .6.5l.8 1.8c.1.2.1.4 0 .6l-.6.8c-.1.2-.1.3 0 .5.6 1 1.4 1.8 2.4 2.4.2.1.3.1.5 0l.8-.7c.2-.1.4-.1.6 0l1.8.8c.4.2.5.3.5.6 0 .4-.2 1.4-.9 1.8-.7.5-1.6.6-2.6.3a10 10 0 0 1-5.5-5.4c-.4-1.1-.2-2.3.1-2.9Z',
  users: 'M9 11a4 4 0 1 0 0-8 4 4 0 0 0 0 8Zm-7 10a7 7 0 0 1 14 0M17 11a3 3 0 1 0 0-6M22 20a5 5 0 0 0-4-5',
  results: 'M3 12h4l2-5 4 11 3-8 2 2h3',
  settings: 'M12 15a3 3 0 1 0 0-6 3 3 0 0 0 0 6Zm7.4-3a7.4 7.4 0 0 0-.1-1.3l2-1.6-2-3.4-2.4 1a7.6 7.6 0 0 0-2.2-1.3L14.4 3h-4l-.4 2.4a7.6 7.6 0 0 0-2.2 1.3l-2.4-1-2 3.4 2 1.6a7.4 7.4 0 0 0 0 2.6l-2 1.6 2 3.4 2.4-1c.7.6 1.4 1 2.2 1.3l.4 2.4h4l.4-2.4c.8-.3 1.5-.7 2.2-1.3l2.4 1 2-3.4-2-1.6c.1-.4.1-.9.1-1.3Z',
  audit: 'M8 6h12M8 12h12M8 18h12M4 6h.01M4 12h.01M4 18h.01',
  out: 'M15 4h4a1 1 0 0 1 1 1v14a1 1 0 0 1-1 1h-4M10 17l5-5-5-5M15 12H3',
  search: 'M11 18a7 7 0 1 0 0-14 7 7 0 0 0 0 14Zm10 3-5-5',
  close: 'M6 6l12 12M18 6 6 18',
  refresh: 'M20 11a8 8 0 1 0-2.3 5.7M20 4v7h-7',
  unlink: 'M10 14a4 4 0 0 0 5.7 0l3-3a4 4 0 0 0-5.7-5.7l-1 1M14 10a4 4 0 0 0-5.7 0l-3 3a4 4 0 0 0 5.7 5.7l1-1M3 3l18 18',
  check: 'M5 12.5l4.5 4.5L19 7.5',
  phone: 'M5 3h3l2 5-2.5 1.5a11 11 0 0 0 5 5L14 12l5 2v3a2 2 0 0 1-2 2A15 15 0 0 1 3 5a2 2 0 0 1 2-2Z',
  lock: 'M6 11h12v9H6zM8.5 11V8a3.5 3.5 0 0 1 7 0v3',
  trash: 'M4 7h16M10 11v6M14 11v6M6 7l1 13h10l1-13M9 7V4h6v3',
  table: 'M3 5h18v14H3zM3 10h18M3 15h18M9 5v14',
  chart: 'M4 20V10M10 20V4M16 20v-7M22 20H2',
}

export function Icon({ name, size = 18, stroke = 1.8 }: { name: string; size?: number; stroke?: number }) {
  const fill = name === 'wa'
  return (
    <svg width={size} height={size} viewBox="0 0 24 24" aria-hidden="true" fill={fill ? 'currentColor' : 'none'} stroke={fill ? 'none' : 'currentColor'}
      strokeWidth={stroke} strokeLinecap="round" strokeLinejoin="round">
      <path d={P[name]} />
    </svg>
  )
}

export function VerdictTag({ v, short = true }: { v: Verdict; short?: boolean }) {
  return (
    <span className={`verdict v-${v}`}>
      <i />
      {short ? VERDICT[v].short : VERDICT[v].label}
    </span>
  )
}

export function Toggle({ on, onChange, disabled, label }: { on: boolean; onChange: (v: boolean) => void; disabled?: boolean; label: string }) {
  return (
    <button type="button" role="switch" aria-checked={on} aria-label={label} className={`toggle${on ? ' on' : ''}`} disabled={disabled} onClick={() => onChange(!on)}>
      <i />
    </button>
  )
}

export function Stat({ label, value, hint, tone }: { label: string; value: ReactNode; hint?: ReactNode; tone?: string }) {
  return (
    <div className={`stat${tone ? ` t-${tone}` : ''}`}>
      <span className="stat-label">{label}</span>
      <b className="stat-value">{value}</b>
      {hint && <span className="stat-hint">{hint}</span>}
    </div>
  )
}

export function Card({ title, aside, children, className = '' }: { title?: ReactNode; aside?: ReactNode; children: ReactNode; className?: string }) {
  return (
    <section className={`card ${className}`}>
      {(title || aside) && (
        <header className="card-head">
          {title && <h3>{title}</h3>}
          {aside}
        </header>
      )}
      {children}
    </section>
  )
}

export function Empty({ children }: { children: ReactNode }) {
  return <div className="empty">{children}</div>
}

export function ErrorLine({ error }: { error: { message: string } | null }) {
  return error ? <div className="error-line">{error.message}</div> : null
}

export function Pager({ page, size, total, onPage }: { page: number; size: number; total: number; onPage: (p: number) => void }) {
  const pages = Math.max(1, Math.ceil(total / size))
  if (pages <= 1) return null
  return (
    <div className="pager">
      <button className="btn ghost sm" disabled={page <= 1} onClick={() => onPage(page - 1)}>Назад</button>
      <span>
        {page} из {pages}
      </span>
      <button className="btn ghost sm" disabled={page >= pages} onClick={() => onPage(page + 1)}>Дальше</button>
    </div>
  )
}

// A confirmation that asks to type a word for destructive actions.
export function Confirm({ title, text, word, action, onCancel, onConfirm }: {
  title: string
  text: ReactNode
  word?: string
  action: string
  onCancel: () => void
  onConfirm: () => Promise<void> | void
}) {
  const [typed, setTyped] = useState('')
  const [busy, setBusy] = useState(false)
  useEffect(() => {
    const k = (e: KeyboardEvent) => e.key === 'Escape' && onCancel()
    window.addEventListener('keydown', k)
    return () => window.removeEventListener('keydown', k)
  }, [onCancel])
  const ok = !word || typed.trim().toLowerCase() === word.toLowerCase()
  return (
    <div className="modal-back" onClick={onCancel}>
      <div className="modal" role="dialog" aria-modal="true" onClick={(e) => e.stopPropagation()}>
        <h3>{title}</h3>
        <div className="modal-text">{text}</div>
        {word && (
          <label className="field">
            <span>Чтобы подтвердить, напишите «{word}»</span>
            <input autoFocus value={typed} onChange={(e) => setTyped(e.target.value)} />
          </label>
        )}
        <div className="modal-actions">
          <button className="btn ghost" onClick={onCancel}>Отмена</button>
          <button className="btn danger" disabled={!ok || busy} onClick={async () => {
            setBusy(true)
            try {
              await onConfirm()
            } finally {
              setBusy(false)
            }
          }}>
            {action}
          </button>
        </div>
      </div>
    </div>
  )
}
