import { Fragment, useState } from 'react'
import { api, useApi, type ApiError, type Settings as S, type System } from '../api'
import { Card, ErrorLine, Toggle } from '../parts/ui'

const ITEMS: { key: keyof Omit<S, 'demo_code_set'>; title: string; text: string }[] = [
  { key: 'analyses_enabled', title: 'Приём проверок', text: 'Выключите на время обновления моделей: приложение скажет, что проверки временно приостановлены.' },
  { key: 'assistant_enabled', title: 'ИИ-помощник', text: 'Без помощника проверка идёт по кнопкам, а результат объясняется готовыми текстами.' },
  { key: 'whatsapp_reply', title: 'Ответ в WhatsApp', text: 'Мост отвечает на код: «номер подтверждён, вернитесь в приложение».' },
  { key: 'demo_login', title: 'Демо-вход', text: 'Вход без WhatsApp по коду DEMO_CODE: для защиты диплома и проверки в App Store.' },
]

const METRIC: Record<string, string> = { auroc: 'AUROC', sensitivity: 'чувствительность', specificity: 'специфичность' }

// children: {dataset: {auroc, sensitivity, specificity}}; adult_pump: {auroc}
function QualityTable({ q }: { q: Record<string, unknown> }) {
  const rows: [string, Record<string, number>][] = Object.values(q).every((v) => typeof v === 'number')
    ? [['перекрёстная проверка', q as Record<string, number>]]
    : (Object.entries(q) as [string, Record<string, number>][])
  return (
    <table className="grid compact">
      <thead><tr><th>Данные</th>{Object.keys(METRIC).map((m) => <th key={m} className="r">{METRIC[m]}</th>)}</tr></thead>
      <tbody>
        {rows.map(([name, v]) => (
          <tr key={name}><td>{name}</td>{Object.keys(METRIC).map((m) => <td key={m} className="r mono">{v[m] != null ? v[m].toFixed(3) : '—'}</td>)}</tr>
        ))}
      </tbody>
    </table>
  )
}

const QUALITY_NAME: Record<string, string> = { children: 'Детская модель', adult_pump: 'Насосная функция' }

export default function Settings() {
  const s = useApi<S>('/settings')
  const sys = useApi<System>('/system')
  const [fail, setFail] = useState<string | null>(null)

  const set = async (key: string, v: boolean) => {
    if (!s.data) return
    setFail(null)
    s.setData({ ...s.data, [key]: v })
    try {
      await api('/settings', { method: 'PUT', json: { [key]: v } })
    } catch (e) {
      setFail((e as ApiError).message)
      s.reload()
    }
  }

  return (
    <div className="page">
      <header className="page-head">
        <div>
          <h1>Настройки</h1>
          <p>Переключатели действуют сразу и попадают в журнал.</p>
        </div>
      </header>
      <ErrorLine error={s.error} />
      {fail && <div className="error-line">{fail}</div>}
      <div className="cols">
        <Card title="Сервис" className="wide">
          {s.data && ITEMS.map((it) => (
            <div className="setting" key={it.key}>
              <div>
                <b>{it.title}</b>
                <p className="muted small">{it.text}{it.key === 'demo_login' && !s.data!.demo_code_set ? ' Сейчас DEMO_CODE не задан, поэтому демо-вход не работает.' : ''}</p>
              </div>
              <Toggle label={it.title} on={!!s.data![it.key]} onChange={(v) => set(it.key, v)} />
            </div>
          ))}
        </Card>
        <Card title="Система">
          {sys.data && (
            <div className="kv">
              <span>ИИ-модель</span><b className="mono small">{sys.data.assistant.enabled ? `${sys.data.assistant.model} · ${sys.data.assistant.effort}` : 'нет ключа'}</b>
              <span>база данных</span><b className="mono small">{sys.data.database}</b>
              <span>секрет моста</span><b>{sys.data.bridge_secret_set ? 'задан' : <span className="bad-text">не задан</span>}</b>
              <span>очередь анализа</span><b className="mono">{sys.data.queue}</b>
              {Object.entries(sys.data.models).map(([k, v]) => (
                <Fragment key={k}><span>{k}</span><b className="mono small">{v}</b></Fragment>
              ))}
            </div>
          )}
        </Card>
      </div>
      {sys.data && Object.keys(sys.data.quality).length > 0 && (
        <Card title="Качество моделей (измерено при обучении)">
          <div className="quality">
            {Object.entries(sys.data.quality).map(([k, q]) => (
              <div key={k}>
                <b>{QUALITY_NAME[k] ?? k}</b>
                <QualityTable q={q} />
              </div>
            ))}
          </div>
        </Card>
      )}
    </div>
  )
}
