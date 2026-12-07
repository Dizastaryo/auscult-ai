// WhatsApp bridge of Auscult.
//
// Links one service number as a "linked device" (QR code shown in the admin panel). People log in to the app by sending
// "Код входа в Auscult: 123456" to this number. The bridge reads only such messages, passes (sender's number, code) to the server
// and, if the server says so, answers in the same chat. It never forwards any other message and stores no texts.
//
// Internal HTTP (only for the server, header x-bridge-secret):
//   GET  /status   {state: starting|qr|connected|disconnected, qr, phone, since, error}
//   POST /logout   unlink the number; a fresh QR follows
//   POST /restart  reconnect
//
// Settings: SERVER_URL, BRIDGE_SECRET, AUTH_DIR (./auth), PORT (8090), HOST (0.0.0.0)
import { createServer } from 'node:http'
import { rm } from 'node:fs/promises'
import { timingSafeEqual } from 'node:crypto'
import makeWASocket, { Browsers, DisconnectReason, fetchLatestBaileysVersion, useMultiFileAuthState } from 'baileys'
import pino from 'pino'
import { backoff, findCode, messageText, phoneFromJid, senderPhone } from './logic.js'

const SERVER_URL = (process.env.SERVER_URL || 'http://127.0.0.1:8000').replace(/\/$/, '')
const SECRET = process.env.BRIDGE_SECRET || ''
const AUTH_DIR = process.env.AUTH_DIR || './auth'
const PORT = Number(process.env.PORT || 8090)
const HOST = process.env.HOST || '0.0.0.0'
if (!SECRET) {
  console.error('BRIDGE_SECRET is not set')
  process.exit(1)
}

const logger = pino({ level: process.env.LOG_LEVEL || 'warn' })
const state = { state: 'starting', qr: null, phone: null, since: new Date().toISOString(), error: null }
const seen = new Set() // message ids already handled (WhatsApp may deliver twice)
let sock = null
let attempt = 0
let stopping = false

function set(patch) {
  Object.assign(state, patch, { since: new Date().toISOString() })
  logger.warn({ state: state.state, phone: state.phone, error: state.error }, 'state')
}

async function connect() {
  const { state: auth, saveCreds } = await useMultiFileAuthState(AUTH_DIR)
  let version
  try {
    ;({ version } = await fetchLatestBaileysVersion())
  } catch {
    version = undefined // the library's built-in version
  }
  stopping = false
  sock = makeWASocket({
    auth,
    version,
    logger,
    browser: Browsers.ubuntu('Auscult'),
    markOnlineOnConnect: false, // the phone keeps getting its notifications
    syncFullHistory: false, // only the recent sync WhatsApp requires: it carries the LID -> number mappings; nothing of it is kept
  })
  const current = sock
  current.ev.on('creds.update', saveCreds)
  current.ev.on('connection.update', async (u) => {
    if (current !== sock) return
    if (u.qr) set({ state: 'qr', qr: u.qr, error: null })
    if (u.connection === 'open') {
      attempt = 0
      set({ state: 'connected', qr: null, phone: phoneFromJid(current.user?.id), error: null })
    }
    if (u.connection === 'close') {
      const code = u.lastDisconnect?.error?.output?.statusCode
      if (stopping) return
      if (code === DisconnectReason.loggedOut) {
        // unlinked from the phone: forget the keys and offer a new QR
        set({ state: 'disconnected', qr: null, phone: null, error: 'logged_out' })
        await rm(AUTH_DIR, { recursive: true, force: true })
        attempt = 0
        setTimeout(connect, 1000)
        return
      }
      set({ state: 'disconnected', qr: null, error: String(code ?? u.lastDisconnect?.error?.message ?? 'closed') })
      setTimeout(connect, code === DisconnectReason.restartRequired ? 0 : backoff(attempt++))
    }
  })
  current.ev.on('messages.upsert', async ({ messages, type }) => {
    if (type !== 'notify') return
    for (const msg of messages) {
      try {
        await handle(current, msg)
      } catch (e) {
        logger.error({ err: e?.message }, 'message failed')
      }
    }
  })
}

async function handle(s, msg) {
  if (!msg?.key || msg.key.fromMe) return
  const code = findCode(messageText(msg.message))
  if (!code) return // not a login message: never read further, never forwarded
  const id = msg.key.id
  if (seen.has(id)) return
  seen.add(id)
  if (seen.size > 5000) seen.clear()
  const phone = await senderPhone(msg.key, (lid) => s.signalRepository.lidMapping.getPNForLID(lid))
  if (!phone) {
    await reply(s, msg, 'Не удалось определить ваш номер. Обновите WhatsApp и попробуйте снова.')
    return
  }
  const r = await fetch(`${SERVER_URL}/internal/whatsapp/incoming`, {
    method: 'POST',
    headers: { 'content-type': 'application/json', 'x-bridge-secret': SECRET },
    body: JSON.stringify({ phone, code, message_id: id }),
    signal: AbortSignal.timeout(10_000),
  })
  if (!r.ok) {
    logger.error({ status: r.status }, 'server refused')
    return
  }
  const answer = await r.json()
  if (answer.reply) await reply(s, msg, answer.reply)
}

async function reply(s, msg, text) {
  await s.readMessages([msg.key]).catch(() => {})
  await s.sendMessage(msg.key.remoteJid, { text }, { quoted: msg })
}

// ---------- internal HTTP

function authorized(req) {
  const got = Buffer.from(String(req.headers['x-bridge-secret'] || ''))
  const want = Buffer.from(SECRET)
  return got.length === want.length && timingSafeEqual(got, want)
}

function send(res, status, body) {
  res.writeHead(status, { 'content-type': 'application/json' })
  res.end(JSON.stringify(body))
}

async function stop() {
  stopping = true
  try {
    sock?.end(undefined)
  } catch {}
  sock = null
}

const server = createServer(async (req, res) => {
  if (req.url === '/health') return send(res, 200, { ok: true })
  if (!authorized(req)) return send(res, 401, { error: 'unauthorized' })
  try {
    if (req.method === 'GET' && req.url === '/status') return send(res, 200, state)
    if (req.method === 'POST' && req.url === '/logout') {
      try {
        await sock?.logout()
      } catch {}
      await stop()
      await rm(AUTH_DIR, { recursive: true, force: true })
      set({ state: 'starting', qr: null, phone: null, error: null })
      connect()
      return send(res, 200, { ok: true })
    }
    if (req.method === 'POST' && req.url === '/restart') {
      await stop()
      set({ state: 'starting', qr: null, error: null })
      connect()
      return send(res, 200, { ok: true })
    }
    return send(res, 404, { error: 'not_found' })
  } catch (e) {
    return send(res, 500, { error: e?.message || 'failed' })
  }
})

server.listen(PORT, HOST, () => logger.warn({ port: PORT }, 'bridge listening'))
connect().catch((e) => set({ state: 'disconnected', error: e?.message || 'failed to start' }))
for (const sig of ['SIGINT', 'SIGTERM']) process.on(sig, async () => { await stop(); process.exit(0) })
