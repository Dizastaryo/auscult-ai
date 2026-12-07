/* Два режима: «Все экраны» (галерея по группам) и «Прототип» (один телефон, нажатия ведут по экранам). */
const byId = Object.fromEntries(SCREENS.map(s => [s.id, s]));
const phone = (id) => `<div class="phone"><div class="screen" data-screen="${id}">${byId[id].html()}</div></div>`;
const num = (id) => String(SCREENS.findIndex(s => s.id === id) + 1).padStart(2, '0');
const groups = [...new Set(SCREENS.map(s => s.group))];

function settle(root) {           // чат открывается внизу, как в настоящем приложении
  root.querySelectorAll('.messages').forEach(m => {
    const a = m.querySelector('[data-anchor]');        // новый результат: экран встаёт на начало карточки
    m.scrollTop = a ? a.offsetTop - m.offsetTop - 8 : m.scrollHeight;
  });
}

// ---------- галерея ----------
const gallery = document.getElementById('gallery');
gallery.innerHTML = groups.map(g => {
  const list = SCREENS.filter(s => s.group === g);
  return `<section class="group"><h2>${g}<small>${list.length} экр.</small></h2><div class="row">${list.map(s => `
    <figure class="shot"><div class="num">${num(s.id)}</div><h3>${s.title}</h3>
      <div data-open="${s.id}">${phone(s.id)}</div><p class="note">${s.note}</p></figure>`).join('')}</div></section>`;
}).join('');
settle(gallery);
gallery.addEventListener('click', e => {
  const t = e.target.closest('[data-open]');
  if (t) { e.preventDefault(); setMode('proto'); go(t.dataset.open, true); }
}, true);

// ---------- прототип ----------
const stage = document.getElementById('stage'), side = document.getElementById('side'), nav = document.getElementById('nav');
let current = 'login', history = [], timer = null;
nav.innerHTML = groups.map(g => `<h4>${g}</h4>` + SCREENS.filter(s => s.group === g)
  .map(s => `<button data-nav="${s.id}"><span style="font-family:var(--mono);opacity:.5;margin-right:8px">${num(s.id)}</span>${s.title}</button>`).join('')).join('');
nav.addEventListener('click', e => { const b = e.target.closest('[data-nav]'); if (b) go(b.dataset.nav, true); });

const AUTO = { 'login-ok': ['chat-new', 1400], 'chat-child-2': null };   // успех входа сам ведёт в чат

function go(id, reset = false) {
  if (!byId[id]) return;
  clearTimeout(timer);
  if (reset) history = []; else if (current !== id) history.push(current);
  current = id;
  stage.innerHTML = phone(id);
  settle(stage);
  const s = byId[id];
  side.innerHTML = `<div class="num">${num(id)} · ${s.group}</div><h3>${s.title}</h3><p>${s.note}</p>
    <div class="hint">Нажимайте на кнопки внутри телефона: варианты ответа, карточки, ☰ меню, ✎ новая проверка, стрелка назад. Слева можно открыть любой экран.</div>`;
  nav.querySelectorAll('[data-nav]').forEach(b => b.classList.toggle('on', b.dataset.nav === id));
  const a = AUTO[id];
  if (a) timer = setTimeout(() => go(a[0]), a[1]);
}

stage.addEventListener('click', e => {
  const t = e.target.closest('[data-go],[data-back]');
  if (!t) return;
  e.stopPropagation();
  if (t.hasAttribute('data-back')) { go(history.pop() || 'chat-new'); history.pop(); }
  else go(t.dataset.go);
});

// ---------- режимы ----------
function setMode(m) {
  document.getElementById('gallery').classList.toggle('hidden', m !== 'gallery');
  document.getElementById('proto').classList.toggle('hidden', m !== 'proto');
  document.querySelectorAll('.modes button').forEach(b => b.classList.toggle('on', b.dataset.mode === m));
  if (m === 'proto' && !stage.innerHTML) go('login', true);
  window.scrollTo({ top: 0 });
}
document.querySelectorAll('.modes button').forEach(b => b.addEventListener('click', () => setMode(b.dataset.mode)));
const want = new URLSearchParams(location.search).get('s');      // index.html?s=detail открывает экран в прототипе
setMode(want || location.hash === '#proto' ? 'proto' : 'gallery');
if (want) go(want, true);
document.fonts && document.fonts.ready.then(() => { settle(gallery); settle(stage); });
