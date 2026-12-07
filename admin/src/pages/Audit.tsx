import { useState } from 'react'
import { useApi, type AuditRow, type Page } from '../api'
import { ACTION, BRANCH, VERDICT, when } from '../format'
import type { Verdict } from '../api'
import { Card, Empty, ErrorLine, Pager } from '../parts/ui'

function detail(a: AuditRow): string {
  const d = a.detail ?? {}
  if (a.action === 'analysis') return `${BRANCH[d.branch as string] ?? ''} · ${VERDICT[d.verdict as Verdict]?.short ?? d.verdict} · ${d.seconds} с`
  if (a.action === 'settings_changed') return Object.entries(d).map(([k, v]) => `${k}: ${v ? 'вкл' : 'выкл'}`).join(', ')
  if (a.action === 'login') return d.via === 'demo' ? 'демо-вход' : 'через WhatsApp'
  if ('ip' in d) return `IP ${d.ip}`
  if ('count' in d) return `${d.count}`
  return ''
}

export default function Audit() {
  const [page, setPage] = useState(1)
  const { data, error, loading } = useApi<Page<AuditRow>>(`/audit?page=${page}&size=50`, 20000)
  return (
    <div className="page">
      <header className="page-head">
        <div>
          <h1>Журнал</h1>
          <p>Входы, регистрации, проверки и действия администраторов. Тексты сообщений и результаты сюда не пишутся.</p>
        </div>
      </header>
      <ErrorLine error={error} />
      <Card className="flush">
        {data?.items.length ? (
          <table className="grid">
            <thead><tr><th>Когда</th><th>Кто</th><th>Что</th><th>Подробности</th></tr></thead>
            <tbody>
              {data.items.map((a) => (
                <tr key={a.id}>
                  <td className="nowrap">{when(a.at)}</td>
                  <td className="mono small">{a.actor === 'app' ? 'приложение' : a.actor === 'user' ? 'пользователь' : a.actor}</td>
                  <td>{ACTION[a.action] ?? a.action}</td>
                  <td className="muted small">{detail(a)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        ) : !loading && <Empty>Журнал пуст</Empty>}
        {data && <Pager page={page} size={data.size} total={data.total} onPage={setPage} />}
      </Card>
    </div>
  )
}
