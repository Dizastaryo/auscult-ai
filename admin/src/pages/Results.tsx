import { useState } from 'react'
import { Link, useNavigate, useParams } from 'react-router-dom'
import { useApi, type Page, type ResultCard, type ResultRow, type Verdict } from '../api'
import { BRANCH, QUALITY, RHYTHM, SITE, SYMPTOM, VERDICT, VERDICTS, ZONE, when } from '../format'
import { Envelope, Heartbeat } from '../parts/charts'
import { Card, Empty, ErrorLine, Icon, Pager, VerdictTag } from '../parts/ui'

export default function Results() {
  const { id } = useParams()
  const nav = useNavigate()
  const [verdict, setVerdict] = useState<Verdict | ''>('')
  const [branch, setBranch] = useState('')
  const [page, setPage] = useState(1)
  const list = useApi<Page<ResultRow>>(`/results?verdict=${verdict}&branch=${branch}&page=${page}&size=25`)

  return (
    <div className="page">
      <header className="page-head">
        <div>
          <h1>Проверки</h1>
          <p>Ответы моделей в виде кодов. Ни разговоров, ни имён: только вердикт, возраст и качество записей.</p>
        </div>
      </header>
      <div className="filters">
        <div className="seg">
          <button className={verdict === '' ? 'on' : ''} onClick={() => { setVerdict(''); setPage(1) }}>Все</button>
          {VERDICTS.map((v) => (
            <button key={v} className={verdict === v ? 'on' : ''} onClick={() => { setVerdict(v); setPage(1) }}><i className={`sw v-${v}`} />{VERDICT[v].short}</button>
          ))}
        </div>
        <div className="seg">
          {[['', 'обе модели'], ['child', 'детская'], ['adult', 'взрослая']].map(([k, l]) => (
            <button key={k} className={branch === k ? 'on' : ''} onClick={() => { setBranch(k); setPage(1) }}>{l}</button>
          ))}
        </div>
        {list.data && <span className="muted small">{list.data.total} найдено</span>}
      </div>
      <ErrorLine error={list.error} />
      <div className={`split-view${id ? ' open' : ''}`}>
        <Card className="flush">
          {list.data?.items.length ? (
            <table className="grid hover">
              <thead><tr><th>Когда</th><th>Модель</th><th className="r">Возраст</th><th>Вердикт</th><th className="r">Записи</th><th className="r">Время</th></tr></thead>
              <tbody>
                {list.data.items.map((r) => (
                  <tr key={r.id} className={r.id === id ? 'sel' : ''} onClick={() => nav(`/results/${r.id}`)}>
                    <td className="nowrap">{when(r.created_at)}</td>
                    <td className="nowrap">{BRANCH[r.branch]}{r.reliability === 'limited' && <span className="pill sm" title="Возраст, на котором модель надёжна меньше">огранич.</span>}</td>
                    <td className="r mono">{r.age_years.toFixed(1)}</td>
                    <td className="nowrap"><VerdictTag v={r.verdict} /></td>
                    <td className="r mono">{r.used}/{r.recordings}</td>
                    <td className="r mono">{r.seconds.toFixed(1)} с</td>
                  </tr>
                ))}
              </tbody>
            </table>
          ) : !list.loading && <Empty>Проверок с такими условиями нет</Empty>}
          {list.data && <Pager page={page} size={list.data.size} total={list.data.total} onPage={setPage} />}
        </Card>
        {id && <ResultPanel id={id} onClose={() => nav('/results')} />}
      </div>
    </div>
  )
}

function ResultPanel({ id, onClose }: { id: string; onClose: () => void }) {
  const { data: r, error } = useApi<ResultCard>(`/results/${id}`)
  const a = r?.analysis
  return (
    <aside className="panel">
      <header className="panel-head">
        <h2>Проверка</h2>
        <button className="icon-btn" onClick={onClose} aria-label="Закрыть"><Icon name="close" /></button>
      </header>
      <ErrorLine error={error} />
      {r && a && (
        <>
          <div className={`verdict-card v-${r.verdict}`}>
            <span>{BRANCH[a.branch]} модель · {a.age_years} лет{a.reliability === 'limited' ? ' · надёжность ограничена' : ''}</span>
            <b>{VERDICT[r.verdict].label}</b>
          </div>
          {a.urgent_reasons.length > 0 && <p className="muted small">Опасные симптомы: {a.urgent_reasons.map((s) => SYMPTOM[s] ?? s).join(', ')}</p>}
          <div className="kv">
            {a.child && (
              <>
                <span>признаки порока</span><b>{ZONE[a.child.verdict]}</b>
                <span>оценка модели</span><b className="mono">{a.child.score.toFixed(2)}</b>
                <span>шум слышен</span><b className="mono">{Math.round(a.child.murmur_probability * 100)}%</b>
                <span>похоже на</span><b>{a.child.defect ? `${a.child.defect.code === 'other' ? 'другой порок' : a.child.defect.code} (${Math.round(a.child.defect.probability * 100)}%)` : '—'}</b>
              </>
            )}
            {a.adult && (
              <>
                <span>насосная функция</span><b>{a.adult.pump.reason === 'under_40' ? 'до 40 лет не оцениваем' : ZONE[a.adult.pump.verdict]}</b>
                <span>ритм</span><b>{RHYTHM[a.adult.rhythm.verdict] ?? a.adult.rhythm.verdict}</b>
                <span>пульс</span><b className="mono">{a.adult.pulse.bpm ? `${Math.round(a.adult.pulse.bpm)} уд/мин` : '—'}{a.adult.pulse.flag ? ` · ${a.adult.pulse.flag === 'slow' ? 'редкий' : 'частый'}` : ''}</b>
              </>
            )}
            <span>время анализа</span><b className="mono">{a.seconds.toFixed(1)} с</b>
            <span>когда</span><b>{when(r.created_at)}</b>
          </div>
          <h4>Записи</h4>
          <ul className="recs">
            {a.recordings.map((rec, i) => (
              <li key={i} className={rec.used ? '' : 'unused'}>
                <div className="rec-head">
                  <b>{rec.site ? SITE[rec.site] : `Запись ${i + 1}`}</b>
                  <span className="mono small">{rec.duration_s} с · {Math.round(rec.sample_rate / 1000)} кГц</span>
                  <span className={`q ${rec.quality.includes('ok') ? 'good' : rec.used ? 'warn' : 'bad'}`}>{rec.quality.map((q) => QUALITY[q] ?? q).join(', ')}</span>
                </div>
                {r.envelopes[i] && <Envelope values={r.envelopes[i]} attention={(rec as { attention?: number[] }).attention} />}
                {rec.cycle && <Heartbeat beat={rec.cycle} murmur={(a.child?.murmur_probability ?? 0) >= 0.5} />}
              </li>
            ))}
          </ul>
          {a.branch === 'child' && <p className="muted small">Подсветка: где детская модель слушала внимательнее всего. Оранжевым в ударе отмечен шум, если модель его слышит.</p>}
          <div className="kv models">
            {Object.entries(a.models).map(([k, v]) => <span key={k} className="mono small">{k}: {v}</span>)}
          </div>
          <Link className="link small" to={`/users/${r.user_id}`}>Открыть пользователя</Link>
        </>
      )}
    </aside>
  )
}
