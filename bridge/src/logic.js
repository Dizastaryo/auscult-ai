// Pure helpers of the bridge, kept apart so they can be tested without WhatsApp.
import { isLidUser, isPnUser, jidDecode } from 'baileys'

// A login message is "Код входа в Tyńda: 123456". Six digits standing alone; nothing else leaves the bridge.
export function findCode(text) {
  if (typeof text !== 'string' || text.length > 200) return null
  const m = text.match(/(?<!\d)(\d{6})(?!\d)/)
  return m ? m[1] : null
}

export function messageText(message) {
  if (!message) return null
  return message.conversation ?? message.extendedTextMessage?.text ?? null
}

// "77011234567@s.whatsapp.net" or "77011234567:12@s.whatsapp.net" -> "+77011234567"
export function phoneFromJid(jid) {
  if (!jid || !isPnUser(jid)) return null
  const user = jidDecode(jid)?.user
  return user && /^\d{8,15}$/.test(user) ? `+${user}` : null
}

// The sender's phone number. WhatsApp may address a chat by a LID (a hidden id) instead of the number:
// then the number is in key.remoteJidAlt, or Baileys knows the mapping.
export async function senderPhone(key, lidToPn) {
  const jid = key?.remoteJid
  if (!jid) return null
  if (isPnUser(jid)) return phoneFromJid(jid)
  if (isLidUser(jid)) {
    const alt = phoneFromJid(key.remoteJidAlt)
    if (alt) return alt
    try {
      return phoneFromJid(await lidToPn(jid))
    } catch {
      return null
    }
  }
  return null // groups, broadcasts, channels
}

export function backoff(attempt) {
  return Math.min(60_000, 1000 * 2 ** Math.min(attempt, 6))
}
