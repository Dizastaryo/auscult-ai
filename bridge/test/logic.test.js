import { test } from 'node:test'
import assert from 'node:assert/strict'
import { backoff, findCode, messageText, phoneFromJid, senderPhone } from '../src/logic.js'

test('finds the six-digit code and nothing else', () => {
  assert.equal(findCode('Код входа в Tyńda: 482913'), '482913')
  assert.equal(findCode('482913'), '482913')
  assert.equal(findCode('позвоните 87011234567'), null) // part of a longer number
  assert.equal(findCode('код 12345'), null)
  assert.equal(findCode(null), null)
  assert.equal(findCode('x'.repeat(300) + ' 123456'), null) // long texts are not login messages
})

test('reads plain and extended text', () => {
  assert.equal(messageText({ conversation: 'a' }), 'a')
  assert.equal(messageText({ extendedTextMessage: { text: 'b' } }), 'b')
  assert.equal(messageText({ imageMessage: {} }), null)
})

test('phone from a phone JID, with or without a device', () => {
  assert.equal(phoneFromJid('77011234567@s.whatsapp.net'), '+77011234567')
  assert.equal(phoneFromJid('77011234567:12@s.whatsapp.net'), '+77011234567')
  assert.equal(phoneFromJid('120363@g.us'), null)
  assert.equal(phoneFromJid('123@lid'), null)
})

test('sender behind a LID is resolved through the alternative JID or the mapping', async () => {
  const never = async () => { throw new Error('should not be asked') }
  assert.equal(await senderPhone({ remoteJid: '77011234567@s.whatsapp.net' }, never), '+77011234567')
  assert.equal(await senderPhone({ remoteJid: '9988@lid', remoteJidAlt: '77019998877@s.whatsapp.net' }, never), '+77019998877')
  assert.equal(await senderPhone({ remoteJid: '9988@lid' }, async () => '77015554433@s.whatsapp.net'), '+77015554433')
  assert.equal(await senderPhone({ remoteJid: '9988@lid' }, async () => null), null)
  assert.equal(await senderPhone({ remoteJid: '9988@lid' }, async () => { throw new Error('x') }), null)
  assert.equal(await senderPhone({ remoteJid: '120363@g.us' }, never), null)
})

test('backoff grows and stops at a minute', () => {
  assert.equal(backoff(0), 1000)
  assert.equal(backoff(3), 8000)
  assert.equal(backoff(20), 60000)
})
