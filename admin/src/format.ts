import type { Verdict } from './api'

export const VERDICTS: Verdict[] = ['no_signs', 'unclear', 'signs', 'urgent']

export const VERDICT: Record<Verdict, { label: string; short: string }> = {
  no_signs: { label: 'Признаков нет', short: 'нет признаков' },
  unclear: { label: 'Неясно, повторить', short: 'неясно' },
  signs: { label: 'Есть признаки, к кардиологу', short: 'к кардиологу' },
  urgent: { label: 'Срочно, 103', short: 'срочно' },
}

export const BRANCH: Record<string, string> = { child: 'детская', adult: 'взрослая' }
export const SITE: Record<string, string> = { AV: 'Аортальная', PV: 'Лёгочная', TV: 'Трикуспидальная', MV: 'Митральная' }
export const QUALITY: Record<string, string> = {
  ok: 'хорошая',
  too_short: 'короткая',
  silent: 'тихая',
  clipped: 'перегружена',
  weak_rhythm: 'слабый ритм',
  not_heart: 'не похоже на сердце',
  compressed: 'сжатый формат',
}
export const ZONE: Record<string, string> = { no_signs: 'нет признаков', unclear: 'неясно', signs: 'есть признаки', not_available: 'нет модели' }
export const RHYTHM: Record<string, string> = { regular: 'ровный', irregular: 'неровный', unclear: 'неясно' }
export const SYMPTOM: Record<string, string> = {
  chest_pain: 'боль в груди',
  fainting: 'обмороки',
  severe_breathlessness: 'сильная одышка',
  blue_lips: 'синеют губы',
  palpitations: 'сердцебиение',
  swelling: 'отёки',
  breathlessness_on_exertion: 'одышка при нагрузке',
  poor_feeding_or_growth: 'плохо ест / растёт',
  fatigue: 'быстро устаёт',
}

export const ACTION: Record<string, string> = {
  admin_created: 'создан администратор',
  admin_password_changed: 'сменён пароль администратора',
  admin_login: 'вход в панель',
  admin_login_failed: 'неверный пароль в панели',
  signup: 'новый пользователь',
  login: 'вход в приложение',
  analysis: 'проверка',
  user_viewed: 'открыта карточка пользователя',
  user_blocked: 'пользователь заблокирован',
  user_unblocked: 'пользователь разблокирован',
  user_deleted: 'пользователь удалён',
  sessions_revoked: 'сессии завершены',
  account_deleted: 'пользователь удалил аккаунт',
  settings_changed: 'изменены настройки',
  whatsapp_logout: 'номер WhatsApp отвязан',
  whatsapp_restart: 'мост WhatsApp перезапущен',
}

const dt = new Intl.DateTimeFormat('ru-RU', { day: 'numeric', month: 'short', hour: '2-digit', minute: '2-digit' })
const d = new Intl.DateTimeFormat('ru-RU', { day: 'numeric', month: 'short' })
const dy = new Intl.DateTimeFormat('ru-RU', { day: 'numeric', month: 'short', year: 'numeric' })
const nf = new Intl.NumberFormat('ru-RU')

export const when = (iso: string) => dt.format(new Date(iso))
export const day = (iso: string) => d.format(new Date(iso))
export const date = (iso: string) => dy.format(new Date(iso))
export const num = (n: number) => nf.format(n)

export function ago(iso: string | undefined | null): string {
  if (!iso) return '—'
  const s = Math.max(0, (Date.now() - new Date(iso).getTime()) / 1000)
  if (s < 60) return 'только что'
  if (s < 3600) return `${Math.floor(s / 60)} мин назад`
  if (s < 86400) return `${Math.floor(s / 3600)} ч назад`
  if (s < 86400 * 30) return `${Math.floor(s / 86400)} дн назад`
  return date(iso)
}

export function plural(n: number, one: string, few: string, many: string) {
  const a = Math.abs(n) % 100
  const b = a % 10
  if (a > 10 && a < 20) return many
  if (b === 1) return one
  if (b >= 2 && b <= 4) return few
  return many
}

export function phone(p: string | null | undefined) {
  if (!p) return '—'
  const x = p.replace(/\D/g, '')
  if (x.length === 11) return `+${x[0]} ${x.slice(1, 4)} ${x.slice(4, 7)} ${x.slice(7, 9)} ${x.slice(9)}`
  return p.startsWith('+') ? p : `+${x}`
}
