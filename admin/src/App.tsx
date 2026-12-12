import { useEffect, useState } from 'react'
import { BrowserRouter, NavLink, Navigate, Route, Routes } from 'react-router-dom'
import { api, onLogout, session, useApi, type BridgeStatus } from './api'
import { Icon, Logo } from './parts/ui'
import Login from './pages/Login'
import Overview from './pages/Overview'
import WhatsApp from './pages/WhatsApp'
import Users from './pages/Users'
import Results from './pages/Results'
import SettingsPage from './pages/Settings'
import Audit from './pages/Audit'

const NAV = [
  { to: '/', icon: 'overview', label: 'Обзор', end: true },
  { to: '/whatsapp', icon: 'wa', label: 'WhatsApp' },
  { to: '/users', icon: 'users', label: 'Пользователи' },
  { to: '/results', icon: 'results', label: 'Проверки' },
  { to: '/settings', icon: 'settings', label: 'Настройки' },
  { to: '/audit', icon: 'audit', label: 'Журнал' },
]

const WA_STATE: Record<string, string> = {
  connected: 'подключён',
  qr: 'ждёт QR',
  starting: 'запускается',
  disconnected: 'нет связи',
  unreachable: 'мост недоступен',
}

function Shell({ email, onExit }: { email: string; onExit: () => void }) {
  const wa = useApi<{ bridge: BridgeStatus }>('/whatsapp', 15000)
  const state = wa.data?.bridge.state
  return (
    <div className="shell">
      <aside className="side">
        <div className="brand">
          <Logo size={30} />
          <div>
            <b>Tyńda</b>
            <small>панель управления</small>
          </div>
        </div>
        <nav>
          {NAV.map((n) => (
            <NavLink key={n.to} to={n.to} end={n.end} className={({ isActive }) => (isActive ? 'on' : '')}>
              <Icon name={n.icon} />
              <span>{n.label}</span>
              {n.to === '/whatsapp' && state && <i className={`dot wa-${state}`} title={WA_STATE[state]} />}
            </NavLink>
          ))}
        </nav>
        <div className="side-foot">
          <div className="who">
            <span>{email}</span>
          </div>
          <button className="side-out" onClick={onExit}>
            <Icon name="out" /> Выйти
          </button>
        </div>
      </aside>
      <main className="main">
        <Routes>
          <Route path="/" element={<Overview />} />
          <Route path="/whatsapp" element={<WhatsApp />} />
          <Route path="/users" element={<Users />} />
          <Route path="/users/:id" element={<Users />} />
          <Route path="/results" element={<Results />} />
          <Route path="/results/:id" element={<Results />} />
          <Route path="/settings" element={<SettingsPage />} />
          <Route path="/audit" element={<Audit />} />
          <Route path="*" element={<Navigate to="/" replace />} />
        </Routes>
      </main>
    </div>
  )
}

export default function App() {
  const [email, setEmail] = useState<string | null>(null)
  const [checked, setChecked] = useState(!session.get())

  useEffect(() => onLogout(() => setEmail(null)), [])
  useEffect(() => {
    if (!session.get()) return
    api<{ email: string }>('/me')
      .then((r) => setEmail(r.email))
      .catch(() => session.clear())
      .finally(() => setChecked(true))
  }, [])

  const exit = async () => {
    await api('/logout', { method: 'POST' }).catch(() => {})
    session.clear()
    setEmail(null)
  }

  if (!checked) return <div className="boot"><Logo size={40} /></div>
  return (
    <BrowserRouter basename="/admin">
      {email ? <Shell email={email} onExit={exit} /> : <Login onIn={setEmail} />}
    </BrowserRouter>
  )
}
