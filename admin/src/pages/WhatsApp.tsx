import { useState } from 'react'
import { QRCodeSVG } from 'qrcode.react'
import { api, useApi, type ApiError, type WhatsApp as W } from '../api'
import { ago, phone, when } from '../format'
import { Card, Confirm, Empty, ErrorLine, Icon, Toggle } from '../parts/ui'

const LOGIN: Record<string, string> = { pending: 'ждём', verified: 'подтверждён', used: 'вошёл', expired: 'истёк', blocked: 'заблокирован' }

export default function WhatsApp() {
  const { data, error, reload, setData } = useApi<W>('/whatsapp', 3000)
  const [ask, setAsk] = useState(false)
  const [fail, setFail] = useState<string | null>(null)
  const [busy, setBusy] = useState(false)
  const b = data?.bridge

  const command = async (name: 'logout' | 'restart') => {
    setBusy(true)
    setFail(null)
    try {
      await api(`/whatsapp/${name}`, { method: 'POST' })
      await reload()
    } catch (e) {
      setFail((e as ApiError).message)
    } finally {
      setBusy(false)
      setAsk(false)
    }
  }

  const setReply = async (v: boolean) => {
    if (!data) return
    setData({ ...data, reply: v })
    await api('/settings', { method: 'PUT', json: { whatsapp_reply: v } }).catch(() => reload())
  }

  return (
    <div className="page">
      <header className="page-head">
        <div>
          <h1>WhatsApp</h1>
          <p>Служебный номер, на который люди отправляют код входа. Привязывается как связанное устройство, по QR-коду.</p>
        </div>
      </header>
      <ErrorLine error={error} />
      {fail && <div className="error-line">{fail}</div>}
      {b && (
        <div className="cols">
          <Card className="wide wa-card">
            {b.state === 'connected' && (
              <div className="wa-connected">
                <div className="wa-badge"><Icon name="wa" size={34} /></div>
                <div>
                  <span className="pill ok">подключён</span>
                  <h2 className="mono">{phone(b.phone)}</h2>
                  <p className="muted">Связан {ago(b.since)}. Сюда приходят сообщения с кодами входа; другие чаты мост не читает и никуда не передаёт.</p>
                  <div className="row-actions">
                    <button className="btn ghost" disabled={busy} onClick={() => command('restart')}><Icon name="refresh" /> Переподключить</button>
                    <button className="btn danger-ghost" disabled={busy} onClick={() => setAsk(true)}><Icon name="unlink" /> Отвязать номер</button>
                  </div>
                </div>
              </div>
            )}
            {b.state === 'qr' && b.qr && (
              <div className="wa-qr">
                <div className="qr-box">
                  <QRCodeSVG value={b.qr} size={232} level="M" marginSize={2} bgColor="#FFFFFF" fgColor="#0F1B2A" />
                  <span className="qr-live">код обновляется сам</span>
                </div>
                <div>
                  <span className="pill warn">номер не привязан</span>
                  <h2>Привяжите служебный номер</h2>
                  <ol className="steps">
                    <li>Откройте WhatsApp на телефоне со служебным номером.</li>
                    <li>Настройки → <b>Связанные устройства</b> → <b>Привязать устройство</b>.</li>
                    <li>Наведите камеру на этот код.</li>
                  </ol>
                  <p className="muted small">
                    Возьмите отдельный номер, не личный: WhatsApp может ограничить номер, который используется сервисом.
                    Телефон с номером должен хотя бы раз в 14 дней выходить в сеть.
                  </p>
                </div>
              </div>
            )}
            {(b.state === 'starting' || (b.state === 'qr' && !b.qr)) && <Empty>Мост подключается к WhatsApp…</Empty>}
            {(b.state === 'disconnected' || b.state === 'unreachable') && (
              <div className="wa-down">
                <span className="pill bad">{b.state === 'unreachable' ? 'мост недоступен' : 'нет связи'}</span>
                <h2>{b.state === 'unreachable' ? 'Сервер не видит мост WhatsApp' : 'Мост потерял связь с WhatsApp'}</h2>
                <p className="muted">
                  {b.state === 'unreachable'
                    ? 'Проверьте, что контейнер bridge запущен и BRIDGE_SECRET одинаковый у сервера и моста.'
                    : `Мост переподключается сам. Причина: ${b.error ?? 'неизвестна'}.`}
                </p>
                <button className="btn ghost" disabled={busy || b.state === 'unreachable'} onClick={() => command('restart')}><Icon name="refresh" /> Переподключить</button>
              </div>
            )}
          </Card>
          <Card title="Ответ в WhatsApp">
            <div className="setting">
              <div>
                <b>Отвечать на код</b>
                <p className="muted small">«Готово, номер подтверждён. Вернитесь в приложение». Без ответа человек не знает, дошло ли сообщение.</p>
              </div>
              <Toggle label="Отвечать на код" on={data.reply} onChange={setReply} />
            </div>
            <div className="divider" />
            <p className="muted small">
              Как работает вход: приложение показывает код и открывает WhatsApp с готовым текстом. Человек отправляет его со своего номера,
              мост передаёт серверу только номер отправителя и шесть цифр. Код живёт 2 минуты, сессию получает только приложение, которое начало вход.
            </p>
          </Card>
        </div>
      )}
      <Card title="Последние попытки входа">
        {data?.recent.length ? (
          <table className="grid">
            <thead><tr><th>Когда</th><th>Номер</th><th>Итог</th></tr></thead>
            <tbody>
              {data.recent.map((r, i) => (
                <tr key={i}><td>{when(r.at)}</td><td className="mono">{r.phone}</td><td><span className={`pill sm l-${r.status}`}>{LOGIN[r.status] ?? r.status}</span></td></tr>
              ))}
            </tbody>
          </table>
        ) : <Empty>Попыток входа ещё не было</Empty>}
      </Card>
      {ask && (
        <Confirm title="Отвязать номер?" action="Отвязать" word="отвязать" onCancel={() => setAsk(false)} onConfirm={() => command('logout')}
          text={<>Пока новый номер не привязан, войти в приложение через WhatsApp нельзя. Уже вошедшие люди продолжат работать.</>} />
      )}
    </div>
  )
}
