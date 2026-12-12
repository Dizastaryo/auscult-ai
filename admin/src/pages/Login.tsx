import { useState, type FormEvent } from 'react'
import { api, session, type ApiError } from '../api'
import { Logo } from '../parts/ui'

export default function Login({ onIn }: { onIn: (login: string) => void }) {
  const [login, setLogin] = useState('')
  const [password, setPassword] = useState('')
  const [error, setError] = useState<string | null>(null)
  const [busy, setBusy] = useState(false)

  const submit = async (e: FormEvent) => {
    e.preventDefault()
    setBusy(true)
    setError(null)
    try {
      const r = await api<{ token: string; login: string }>('/login', { method: 'POST', json: { login, password } })
      session.set(r.token)
      onIn(r.login)
    } catch (err) {
      setError((err as ApiError).message)
    } finally {
      setBusy(false)
    }
  }

  return (
    <div className="login">
      <div className="login-art" aria-hidden="true">
        <svg viewBox="0 0 600 160" preserveAspectRatio="none">
          <path d="M0 90 H170 l18 -40 26 86 22 -66 14 20 H330 l18 -40 26 86 22 -66 14 20 H600" />
        </svg>
      </div>
      <form className="login-card" onSubmit={submit}>
        <div className="login-brand">
          <Logo size={44} />
          <div>
            <h1>Tyńda</h1>
            <p>Панель управления сервисом</p>
          </div>
        </div>
        <label className="field">
          <span>Логин</span>
          <input type="text" autoComplete="username" autoCapitalize="none" spellCheck={false} required value={login} onChange={(e) => setLogin(e.target.value)} autoFocus />
        </label>
        <label className="field">
          <span>Пароль</span>
          <input type="password" autoComplete="current-password" required value={password} onChange={(e) => setPassword(e.target.value)} />
        </label>
        {error && <div className="error-line">{error}</div>}
        <button className="btn brand wide" disabled={busy}>{busy ? 'Проверяем…' : 'Войти'}</button>
        <p className="login-note">Администратор задаётся на сервере: ADMIN_EMAIL и ADMIN_PASSWORD.</p>
      </form>
    </div>
  )
}
