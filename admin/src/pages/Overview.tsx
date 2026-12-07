import { Fragment, useState } from 'react'
import { Link } from 'react-router-dom'
import { useApi, type Overview as O } from '../api'
import { num, phone, plural } from '../format'
import { DailyChart, Split } from '../parts/charts'
import { Card, ErrorLine, Icon, Stat } from '../parts/ui'

const PERIODS = [7, 14, 30, 90]

export default function Overview() {
  const [days, setDays] = useState(14)
  const { data: o, error } = useApi<O>(`/overview?days=${days}`, 30000)

  return (
    <div className="page">
      <header className="page-head">
        <div>
          <h1>Обзор</h1>
          <p>Как работает сервис: люди, проверки, вход через WhatsApp.</p>
        </div>
        <div className="seg" role="group" aria-label="Период">
          {PERIODS.map((d) => (
            <button key={d} className={d === days ? 'on' : ''} onClick={() => setDays(d)}>{d} дн</button>
          ))}
        </div>
      </header>
      <ErrorLine error={error} />
      {o && (
        <>
          <div className="stats">
            <Stat label="Пользователей" value={num(o.users.total)} hint={`+${o.users.new_7d} за неделю`} />
            <Stat label="Активны за 7 дней" value={num(o.users.active_7d)} hint={o.users.total ? `${Math.round((o.users.active_7d / o.users.total) * 100)}% от всех` : '—'} />
            <Stat label={`Проверок за ${days} дн`} value={num(o.results.period)} hint={`всего ${num(o.results.total)}`} />
            <Stat label="Время анализа" value={o.results.seconds_median != null ? <>{o.results.seconds_median.toFixed(1)}<small> с</small></> : '—'}
              hint={o.results.seconds_p90 != null ? `90% быстрее ${o.results.seconds_p90.toFixed(1)} с` : 'медиана'} />
          </div>

          <div className="cols">
            <Card title="Проверки по дням" className="wide">
              <DailyChart series={o.series} />
            </Card>
            <Card title="Вердикты" aside={<span className="muted small">{days} дн</span>}>
              <Split counts={o.results.verdicts} />
              <div className="branches">
                <div><span>детская модель</span><b className="mono">{o.results.branches.child}</b></div>
                <div><span>взрослая модель</span><b className="mono">{o.results.branches.adult}</b></div>
              </div>
            </Card>
          </div>

          <div className="cols three">
            <Card title="WhatsApp" aside={<Link to="/whatsapp" className="link">Открыть</Link>}>
              <div className={`wa-line wa-${o.whatsapp.state}`}>
                <Icon name="wa" size={22} />
                <div>
                  <b>{o.whatsapp.state === 'connected' ? phone(o.whatsapp.phone) : o.whatsapp.state === 'qr' ? 'Номер не привязан' : 'Нет связи с мостом'}</b>
                  <small>{o.whatsapp.state === 'connected' ? 'на этот номер приходят коды входа' : 'вход в приложение сейчас не работает'}</small>
                </div>
              </div>
              <div className="kv">
                <span>входов начато за 7 дней</span><b className="mono">{o.logins_7d.started}</b>
                <span>подтверждено</span><b className="mono">{o.logins_7d.verified}</b>
                <span>истекло</span><b className="mono">{o.logins_7d.expired}</b>
              </div>
            </Card>
            <Card title="Модели">
              <div className="kv">
                {Object.entries(o.models).map(([k, v]) => (
                  <Fragment key={k}><span>{k === 'children' ? 'детская' : k === 'adult_rhythm' ? 'ритм' : 'насосная функция'}</span><b className="mono small">{v}</b></Fragment>
                ))}
                <span>в очереди сейчас</span><b className="mono">{o.queue}</b>
              </div>
            </Card>
            <Card title="ИИ-помощник">
              <div className={`pill ${o.assistant ? 'ok' : 'off'}`}>{o.assistant ? 'подключён' : 'выключен: нет ключа ANTHROPIC_API_KEY'}</div>
              <p className="muted small top8">
                Помощник ведёт разговор и объясняет результат. Вердикт выдают только наши модели, срочные симптомы определяет код.
                Тексты чатов в панели не показываются.
              </p>
            </Card>
          </div>
          <p className="muted small">Обновляется раз в 30 секунд · {o.results.period} {plural(o.results.period, 'проверка', 'проверки', 'проверок')} в периоде</p>
        </>
      )}
    </div>
  )
}
