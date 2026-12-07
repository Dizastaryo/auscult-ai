import { useEffect, useState } from 'react'
import { Link, useNavigate, useParams } from 'react-router-dom'
import { api, useApi, type ApiError, type Page, type UserCard, type UserRow } from '../api'
import { BRANCH, ago, date, day, phone, when } from '../format'
import { Card, Confirm, Empty, ErrorLine, Icon, Pager, VerdictTag } from '../parts/ui'

export default function Users() {
  const { id } = useParams()
  const nav = useNavigate()
  const [q, setQ] = useState('')
  const [query, setQuery] = useState('')
  const [page, setPage] = useState(1)
  const list = useApi<Page<UserRow>>(`/users?q=${encodeURIComponent(query)}&page=${page}&size=25`)

  useEffect(() => {
    const t = setTimeout(() => { setQuery(q); setPage(1) }, 300)
    return () => clearTimeout(t)
  }, [q])

  return (
    <div className="page">
      <header className="page-head">
        <div>
          <h1>Пользователи</h1>
          <p>Аккаунты по номерам WhatsApp. Номер полностью виден только в карточке, а каждое открытие карточки попадает в журнал.</p>
        </div>
        <label className="search">
          <Icon name="search" />
          <input placeholder="Имя или цифры номера" value={q} onChange={(e) => setQ(e.target.value)} />
        </label>
      </header>
      <ErrorLine error={list.error} />
      <div className={`split-view${id ? ' open' : ''}`}>
        <Card className="flush">
          {list.data?.items.length ? (
            <table className="grid hover">
              <thead><tr><th>Номер</th><th>Имя</th><th className="r">Семья</th><th className="r">Проверок</th><th>Был</th><th>С нами с</th></tr></thead>
              <tbody>
                {list.data.items.map((u) => (
                  <tr key={u.id} className={u.id === id ? 'sel' : ''} onClick={() => nav(`/users/${u.id}`)}>
                    <td className="mono nowrap">{u.phone}{u.is_demo && <span className="pill sm">демо</span>}{u.blocked && <span className="pill sm bad">заблокирован</span>}</td>
                    <td>{u.name ?? <span className="muted">—</span>}</td>
                    <td className="r mono">{u.people}</td>
                    <td className="r mono">{u.results}</td>
                    <td className="nowrap">{ago(u.last_seen_at)}</td>
                    <td className="nowrap">{day(u.created_at)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          ) : !list.loading && <Empty>{query ? 'Никого не нашли' : 'Пока никто не зарегистрировался'}</Empty>}
          {list.data && <Pager page={page} size={list.data.size} total={list.data.total} onPage={setPage} />}
        </Card>
        {id && <UserPanel id={id} onClose={() => nav('/users')} onChanged={list.reload} />}
      </div>
    </div>
  )
}

function UserPanel({ id, onClose, onChanged }: { id: string; onClose: () => void; onChanged: () => void }) {
  const { data: u, error, reload } = useApi<UserCard>(`/users/${id}`)
  const [confirm, setConfirm] = useState<'delete' | 'block' | null>(null)
  const [fail, setFail] = useState<string | null>(null)

  const act = async (f: () => Promise<unknown>) => {
    setFail(null)
    try {
      await f()
      await reload()
      onChanged()
    } catch (e) {
      setFail((e as ApiError).message)
    }
  }

  return (
    <aside className="panel">
      <header className="panel-head">
        <h2>{u?.name ?? 'Без имени'}</h2>
        <button className="icon-btn" onClick={onClose} aria-label="Закрыть"><Icon name="close" /></button>
      </header>
      <ErrorLine error={error} />
      {fail && <div className="error-line">{fail}</div>}
      {u && (
        <>
          <div className="panel-phone mono"><Icon name="phone" size={16} /> {phone(u.phone_full)}</div>
          <div className="kv">
            <span>с нами с</span><b>{date(u.created_at)}</b>
            <span>был в приложении</span><b>{ago(u.last_seen_at)}</b>
            <span>активных сессий</span><b className="mono">{u.sessions}</b>
            <span>чатов</span><b className="mono">{u.chats}</b>
            <span>хранит записи</span><b>{u.keep_audio ? 'да' : 'нет'}</b>
          </div>

          <h4>Семья</h4>
          {u.people.length ? (
            <ul className="people">
              {u.people.map((p) => (
                <li key={p.id}><span className="avatar">{p.name[0]}</span><div><b>{p.name}</b><small>{p.age}</small></div>
                  <span className={`tag-model ${p.branch ?? 'none'}`}>{p.model}</span></li>
              ))}
            </ul>
          ) : <p className="muted small">Никого не добавил</p>}

          <h4>Проверки</h4>
          {u.results.length ? (
            <ul className="mini-results">
              {u.results.map((r) => (
                <li key={r.id}><Link to={`/results/${r.id}`}><span>{when(r.created_at)}</span><span>{r.person} · {BRANCH[r.branch]}</span><VerdictTag v={r.verdict} /></Link></li>
              ))}
            </ul>
          ) : <p className="muted small">Проверок ещё не было</p>}

          <div className="panel-actions">
            <button className="btn ghost" onClick={() => act(() => api(`/users/${id}/sessions/revoke`, { method: 'POST' }))} disabled={!u.sessions}>
              <Icon name="out" /> Завершить сессии
            </button>
            {u.blocked
              ? <button className="btn ghost" onClick={() => act(() => api(`/users/${id}/block`, { method: 'POST', json: { blocked: false } }))}><Icon name="lock" /> Разблокировать</button>
              : <button className="btn danger-ghost" onClick={() => setConfirm('block')}><Icon name="lock" /> Заблокировать</button>}
            <button className="btn danger-ghost" onClick={() => setConfirm('delete')}><Icon name="trash" /> Удалить всё</button>
          </div>
        </>
      )}
      {confirm === 'block' && (
        <Confirm title="Заблокировать?" action="Заблокировать" onCancel={() => setConfirm(null)}
          onConfirm={() => act(() => api(`/users/${id}/block`, { method: 'POST', json: { blocked: true } })).then(() => setConfirm(null))}
          text="Все сессии закроются, войти с этого номера будет нельзя. Данные останутся." />
      )}
      {confirm === 'delete' && (
        <Confirm title="Удалить пользователя и все данные?" action="Удалить навсегда" word="удалить" onCancel={() => setConfirm(null)}
          onConfirm={async () => {
            try {
              await api(`/users/${id}`, { method: 'DELETE' })
              setConfirm(null)
              onChanged()
              onClose()
            } catch (e) {
              setFail((e as ApiError).message)
              setConfirm(null)
            }
          }}
          text="Аккаунт, семья, чаты, результаты и сохранённые записи удаляются без возможности восстановить." />
      )}
    </aside>
  )
}
