// Talking to /admin/api. The session token lives in localStorage; a 401 anywhere sends the person back to the login screen.
import { useCallback, useEffect, useRef, useState } from 'react'

const KEY = 'auscult.admin'
export const BASE = '/admin/api'

export class ApiError extends Error {
  status: number
  code: string
  constructor(status: number, code: string, message: string) {
    super(message)
    this.status = status
    this.code = code
  }
}

export const session = {
  get: () => localStorage.getItem(KEY),
  set: (t: string) => localStorage.setItem(KEY, t),
  clear: () => localStorage.removeItem(KEY),
}

const listeners = new Set<() => void>()
export const onLogout = (f: () => void) => {
  listeners.add(f)
  return () => { listeners.delete(f) }
}

export async function api<T = unknown>(path: string, init: RequestInit & { json?: unknown } = {}): Promise<T> {
  const headers = new Headers(init.headers)
  const t = session.get()
  if (t) headers.set('Authorization', `Bearer ${t}`)
  let body = init.body
  if (init.json !== undefined) {
    headers.set('Content-Type', 'application/json')
    body = JSON.stringify(init.json)
  }
  let r: Response
  try {
    r = await fetch(BASE + path, { ...init, headers, body })
  } catch {
    throw new ApiError(0, 'network', 'Нет связи с сервером.')
  }
  if (r.status === 204) return undefined as T
  const data = await r.json().catch(() => null)
  if (!r.ok) {
    if (r.status === 401 && path !== '/login') {
      session.clear()
      listeners.forEach((f) => f())
    }
    throw new ApiError(r.status, data?.error?.code ?? 'error', data?.error?.message ?? `Ошибка ${r.status}`)
  }
  return data as T
}

// Load on mount and when `path` changes; `every` ms re-polls while the tab is visible.
export function useApi<T>(path: string | null, every?: number) {
  const [data, setData] = useState<T | null>(null)
  const [error, setError] = useState<ApiError | null>(null)
  const [loading, setLoading] = useState(!!path)
  const alive = useRef(true)

  const load = useCallback(async () => {
    if (!path) return
    try {
      const d = await api<T>(path)
      if (alive.current) {
        setData(d)
        setError(null)
      }
    } catch (e) {
      if (alive.current) setError(e as ApiError)
    } finally {
      if (alive.current) setLoading(false)
    }
  }, [path])

  useEffect(() => {
    alive.current = true
    setLoading(true)
    load()
    if (!every) return () => { alive.current = false }
    const id = setInterval(() => document.visibilityState === 'visible' && load(), every)
    return () => {
      alive.current = false
      clearInterval(id)
    }
  }, [load, every])

  return { data, error, loading, reload: load, setData }
}

// ---------- shapes of the answers

export type Verdict = 'no_signs' | 'unclear' | 'signs' | 'urgent'
export type Day = { day: string } & Record<Verdict, number>

export interface Overview {
  users: { total: number; new_7d: number; active_7d: number }
  results: {
    total: number
    period: number
    verdicts: Record<Verdict, number>
    branches: { child: number; adult: number }
    seconds_median: number | null
    seconds_p90: number | null
  }
  series: Day[]
  logins_7d: { started: number; verified: number; expired: number; blocked: number }
  whatsapp: { state: string; phone: string | null }
  models: Record<string, string>
  queue: number
  assistant: boolean
}

export interface BridgeStatus {
  state: 'starting' | 'qr' | 'connected' | 'disconnected' | 'unreachable'
  qr: string | null
  phone: string | null
  since?: string
  error?: string | null
}

export interface WhatsApp {
  bridge: BridgeStatus
  reply: boolean
  fallback_number: string | null
  recent: { at: string; status: string; phone: string }[]
}

export interface UserRow {
  id: string
  phone: string
  name: string | null
  created_at: string
  last_seen_at: string
  blocked: boolean
  is_demo: boolean
  results: number
  people: number
}

export interface Page<T> {
  total: number
  page: number
  size: number
  items: T[]
}

export interface PersonOut {
  id: string
  name: string
  relation: string
  age: string
  model: string
  branch: string | null
  reliability?: string
}

export interface UserCard extends Omit<UserRow, 'people' | 'results'> {
  phone_full: string
  keep_audio: boolean
  sessions: number
  chats: number
  people: PersonOut[]
  results: { id: string; created_at: string; person: string; branch: string; verdict: Verdict; seconds: number }[]
}

export interface ResultRow {
  id: string
  created_at: string
  user_id: string
  branch: 'child' | 'adult'
  verdict: Verdict
  seconds: number
  age_years: number
  reliability: string
  models: Record<string, string>
  recordings: number
  used: number
}

/** One heartbeat as the model heard it: the median of a recording's beats, from the first tone to the next first tone. */
export interface HeartCycle {
  curve: number[]
  murmur: number[]
  s1_end: number
  s2_start: number
  s2_end: number
  cycle_ms: number
  beats: number
}

export interface Recording {
  cycle?: HeartCycle | null
  site: string | null
  duration_s: number
  sample_rate: number
  quality: string[]
  used: boolean
}

export interface ResultCard {
  id: string
  created_at: string
  user_id: string
  verdict: Verdict
  envelopes: number[][]
  analysis: {
    branch: 'child' | 'adult'
    age_years: number
    reliability: string
    urgent_reasons: string[]
    models: Record<string, string>
    seconds: number
    recordings: Recording[]
    child?: { verdict: string; score: number; murmur_probability: number; unreadable_probability: number; defect: { code: string; probability: number } | null } | null
    adult?: {
      rhythm: { verdict: string; probability: number }
      pulse: { bpm: number | null; flag: string | null }
      pump: { verdict: string; score: number | null; ef_estimate: number | null; reason?: string | null }
    } | null
  }
}

export interface Settings {
  demo_login: boolean
  whatsapp_reply: boolean
  analyses_enabled: boolean
  assistant_enabled: boolean
  demo_code_set: boolean
}

export interface System {
  models: Record<string, string>
  quality: Record<string, Record<string, unknown>>
  answers: Record<string, boolean>
  queue: number
  assistant: { enabled: boolean; model: string; effort: string }
  whatsapp: BridgeStatus
  demo_code_set: boolean
  bridge_secret_set: boolean
  database: string
}

export interface AuditRow {
  id: number
  at: string
  actor: string
  action: string
  detail: Record<string, unknown> | null
}
