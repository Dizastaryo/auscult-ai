/* Экраны макета. Каждый экран — HTML-строка; галерея и прототип рисуют одни и те же экраны. */

// ---------- иконки (линейные, 24×24) ----------
const P = {
  menu: '<path d="M4 7h16M4 12h10M4 17h16"/>',
  edit: '<path d="M12 3H5a2 2 0 0 0-2 2v14a2 2 0 0 0 2 2h14a2 2 0 0 0 2-2v-7"/><path d="M18.4 2.6a1 1 0 0 1 3 3l-9 9a2 2 0 0 1-.85.5l-2.87.84a.5.5 0 0 1-.62-.62l.84-2.87a2 2 0 0 1 .5-.85z"/>',
  clip: '<path d="m21.44 11.05-9.19 9.19a6 6 0 0 1-8.49-8.49l8.57-8.57A4 4 0 1 1 18 8.84l-8.59 8.57a2 2 0 0 1-2.83-2.83l8.49-8.48"/>',
  up: '<path d="m5 12 7-7 7 7"/><path d="M12 19V5"/>',
  heart: '<path d="M19 14c1.49-1.46 3-3.21 3-5.5A5.5 5.5 0 0 0 16.5 3c-1.76 0-3 .5-4.5 2-1.5-1.5-2.74-2-4.5-2A5.5 5.5 0 0 0 2 8.5c0 2.3 1.5 4.05 3 5.5l7 7Z"/>',
  pulse: '<path d="M22 12h-4l-3 9L9 3l-3 9H2"/>',
  play: '<path d="M7 4.5v15l12-7.5z" fill="currentColor" stroke="none"/>',
  check: '<path d="M20 6 9 17l-5-5"/>',
  alert: '<path d="m21.73 18-8-14a2 2 0 0 0-3.48 0l-8 14A2 2 0 0 0 4 21h16a2 2 0 0 0 1.73-3"/><path d="M12 9v4M12 17h.01"/>',
  phone: '<path d="M22 16.92v3a2 2 0 0 1-2.18 2 19.8 19.8 0 0 1-8.63-3.07 19.5 19.5 0 0 1-6-6A19.8 19.8 0 0 1 2.12 4.18 2 2 0 0 1 4.11 2h3a2 2 0 0 1 2 1.72c.13.96.36 1.9.7 2.81a2 2 0 0 1-.45 2.11L8.09 9.91a16 16 0 0 0 6 6l1.27-1.27a2 2 0 0 1 2.11-.45c.9.34 1.85.57 2.81.7A2 2 0 0 1 22 16.92z"/>',
  file: '<path d="M15 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V7Z"/><path d="M14 2v4a2 2 0 0 0 2 2h4M16 13H8M16 17H8M10 9H8"/>',
  right: '<path d="m9 18 6-6-6-6"/>',
  left: '<path d="m15 18-6-6 6-6"/>',
  x: '<path d="M18 6 6 18M6 6l12 12"/>',
  user: '<path d="M19 21v-2a4 4 0 0 0-4-4H9a4 4 0 0 0-4 4v2"/><circle cx="12" cy="7" r="4"/>',
  info: '<circle cx="12" cy="12" r="10"/><path d="M12 16v-4M12 8h.01"/>',
  out: '<path d="M9 21H5a2 2 0 0 1-2-2V5a2 2 0 0 1 2-2h4"/><path d="m16 17 5-5-5-5M21 12H9"/>',
  share: '<path d="M4 12v8a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2v-8"/><path d="m16 6-4-4-4 4M12 2v13"/>',
  shield: '<path d="M20 13c0 5-3.5 7.5-7.66 8.95a1 1 0 0 1-.67-.01C7.5 20.5 4 18 4 13V6a1 1 0 0 1 1-1c2 0 4.5-1.2 6.24-2.72a1.17 1.17 0 0 1 1.52 0C14.51 3.81 17 5 19 5a1 1 0 0 1 1 1z"/><path d="m9 12 2 2 4-4"/>',
  face: '<path d="M3 7V5a2 2 0 0 1 2-2h2M17 3h2a2 2 0 0 1 2 2v2M21 17v2a2 2 0 0 1-2 2h-2M7 21H5a2 2 0 0 1-2-2v-2"/><path d="M8 14s1.5 2 4 2 4-2 4-2M9 9h.01M15 9h.01"/>',
  trash: '<path d="M3 6h18M19 6v14c0 1-1 2-2 2H7c-1 0-2-1-2-2V6M8 6V4c0-1 1-2 2-2h4c1 0 2 1 2 2v2"/>',
  search: '<circle cx="11" cy="11" r="8"/><path d="m21 21-4.3-4.3"/>',
  plus: '<path d="M5 12h14M12 5v14"/>',
  wifioff: '<path d="M12 20h.01M8.5 16.43a5 5 0 0 1 7 0M5 12.86a10 10 0 0 1 5.17-2.69M19 12.86a10 10 0 0 0-2-1.52M2 8.82a15 15 0 0 1 4.18-2.64M22 8.82a15 15 0 0 0-11.29-3.76M2 2l20 20"/>',
  quiet: '<path d="M11 4.7a.7.7 0 0 0-1.2-.5L6.4 7.59A1.4 1.4 0 0 1 5.42 8H3a1 1 0 0 0-1 1v6a1 1 0 0 0 1 1h2.42a1.4 1.4 0 0 1 1 .41l3.38 3.39a.7.7 0 0 0 1.2-.5z"/><path d="m22 9-6 6M16 9l6 6"/>',
  book: '<path d="M12 7v14M3 18a1 1 0 0 1-1-1V4a1 1 0 0 1 1-1h5a4 4 0 0 1 4 4 4 4 0 0 1 4-4h5a1 1 0 0 1 1 1v13a1 1 0 0 1-1 1h-6a3 3 0 0 0-3 3 3 3 0 0 0-3-3z"/>',
  steth: '<path d="M11 2v2M5 2v2M5 3H4a2 2 0 0 0-2 2v4a6 6 0 0 0 12 0V5a2 2 0 0 0-2-2h-1"/><path d="M8 15a6 6 0 0 0 12 0v-3"/><circle cx="20" cy="10" r="2"/>',
  wave: '<path d="M2 12h3l2-6 3 12 3-9 2 5 2-2h5"/>',
  chat: '<path d="M7.9 20A9 9 0 1 0 4 16.1L2 22Z"/>',
  lock: '<rect width="18" height="11" x="3" y="11" rx="2"/><path d="M7 11V7a5 5 0 0 1 10 0v4"/>',
  users: '<path d="M16 21v-2a4 4 0 0 0-4-4H6a4 4 0 0 0-4 4v2"/><circle cx="9" cy="7" r="4"/><path d="M22 21v-2a4 4 0 0 0-3-3.87M16 3.13a4 4 0 0 1 0 7.75"/>',
  cpu: '<rect width="16" height="16" x="4" y="4" rx="2"/><rect width="6" height="6" x="9" y="9" rx="1"/><path d="M15 2v2M15 20v2M2 15h2M2 9h2M20 15h2M20 9h2M9 2v2M9 20v2"/>',
  spark: '<path d="M12 3v3M12 18v3M3 12h3M18 12h3M5.6 5.6l2.1 2.1M16.3 16.3l2.1 2.1M5.6 18.4l2.1-2.1M16.3 7.7l2.1-2.1"/>',
};
const icon = (n, s = 22, w = 1.8) =>
  `<svg class="ic" width="${s}" height="${s}" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="${w}" stroke-linecap="round" stroke-linejoin="round">${P[n]}</svg>`;

const waIcon = (s = 22) => `<svg width="${s}" height="${s}" viewBox="0 0 24 24"><path fill="#fff" d="M12 2a10 10 0 0 0-8.6 15.1L2 22l5-1.3A10 10 0 1 0 12 2Zm0 18.2a8.2 8.2 0 0 1-4.2-1.15l-.3-.18-3 .78.8-2.9-.2-.3A8.2 8.2 0 1 1 12 20.2Zm4.5-6.1c-.25-.12-1.46-.72-1.69-.8-.23-.09-.39-.13-.56.12-.16.25-.64.8-.79.97-.14.16-.29.18-.54.06a6.7 6.7 0 0 1-3.32-2.9c-.25-.43.25-.4.72-1.33.08-.16.04-.3-.02-.42l-.76-1.83c-.2-.48-.4-.41-.56-.42h-.47a.9.9 0 0 0-.66.31 2.77 2.77 0 0 0-.86 2.06 4.8 4.8 0 0 0 1 2.56 11 11 0 0 0 4.2 3.7c1.56.68 2.17.73 2.95.62.48-.07 1.46-.6 1.67-1.18.2-.58.2-1.07.14-1.18-.06-.1-.22-.16-.47-.28Z"/></svg>`;

let uid = 0;   // свой id у каждого градиента: ссылка на градиент в скрытой копии экрана не рисуется
const logo = (s = 40, id = `lg${++uid}`) => `<svg width="${s}" height="${s}" viewBox="0 0 48 48"><defs><linearGradient id="${id}" x1="0" y1="0" x2="1" y2="1"><stop offset="0" stop-color="#C02E58"/><stop offset="1" stop-color="#7A1535"/></linearGradient></defs><path d="M24 42C10 32 4.5 24.5 4.5 16.8A9.8 9.8 0 0 1 24 12.6a9.8 9.8 0 0 1 19.5 4.2C43.5 24.5 38 32 24 42Z" fill="url(#${id})"/><path d="M9.5 22.5h7.5l3-6.5 4.2 12 3.2-7.5 2.1 2h9" fill="none" stroke="#FFF6EE" stroke-width="2.4" stroke-linecap="round" stroke-linejoin="round"/></svg>`;

const statusBar = (light = false, island = true) => `${island ? '<div class="island"></div>' : ''}<div class="status ${light ? 'light' : ''}"><span>9:41</span><span class="si">
<svg width="18" height="12" viewBox="0 0 18 12" fill="currentColor"><rect x="0" y="8" width="3" height="4" rx="1"/><rect x="5" y="5.5" width="3" height="6.5" rx="1"/><rect x="10" y="3" width="3" height="9" rx="1"/><rect x="15" y="0" width="3" height="12" rx="1"/></svg>
<svg width="16" height="12" viewBox="0 0 16 12" fill="currentColor"><path d="M8 2.2c2.3 0 4.4.9 6 2.4l1.1-1.1A10 10 0 0 0 8 .6 10 10 0 0 0 .9 3.5L2 4.6a8.4 8.4 0 0 1 6-2.4Zm0 3.3c1.4 0 2.7.5 3.7 1.4l1.1-1.1A7 7 0 0 0 8 3.9a7 7 0 0 0-4.8 1.9l1.1 1.1c1-.9 2.3-1.4 3.7-1.4Zm0 3.2c.6 0 1.1.2 1.5.6L8 10.8 6.5 9.3c.4-.4.9-.6 1.5-.6Z"/></svg>
<svg width="27" height="13" viewBox="0 0 27 13"><rect x=".5" y=".5" width="23" height="12" rx="3.5" fill="none" stroke="currentColor" opacity=".4"/><rect x="2" y="2" width="18" height="9" rx="2" fill="currentColor"/><path d="M25 4.5v4c.8-.3 1.3-1.1 1.3-2s-.5-1.7-1.3-2Z" fill="currentColor" opacity=".45"/></svg></span></div>`;

// ---------- волна записи: полоски, где «горячие» — места, которые слушала модель ----------
function rand(a) { return () => { a |= 0; a = a + 0x6D2B79F5 | 0; let t = Math.imul(a ^ a >>> 15, 1 | a); t = t + Math.imul(t ^ t >>> 7, 61 | t) ^ t; return ((t ^ t >>> 14) >>> 0) / 4294967296; }; }
function wave({ n = 120, seed = 1, bpm = 84, murmur = false, hot = [], h = 44, bw = 1.9, gap = 1.3 } = {}) {
  const r = rand(seed), per = n / (6 * bpm / 60), W = n * (bw + gap);
  let out = '';
  for (let i = 0; i < n; i++) {
    const ph = (i % per) / per;
    let v = 0.07 + 0.05 * r(), inMurmur = false;
    if (ph < 0.06) v = 0.95;
    else if (ph > 0.36 && ph < 0.42) v = 0.68;
    else if (murmur && ph >= 0.08 && ph <= 0.33) { v = 0.3 + 0.22 * r(); inMurmur = true; }
    v = Math.min(1, v * (0.85 + 0.3 * r()));
    const bh = Math.max(3, v * h), x = i * (bw + gap), f = i / n;
    const isHot = inMurmur && hot.some(([a, b]) => f >= a && f <= b);     // подсвечен шум между тонами, а не сами тоны
    out += `<rect class="b${isHot ? ' hot' : ''}" x="${x.toFixed(1)}" y="${((h - bh) / 2).toFixed(1)}" width="${bw}" height="${bh.toFixed(1)}" rx="${bw / 2}"/>`;
  }
  return `<svg class="wave" width="100%" height="${h}" viewBox="0 0 ${W} ${h}" preserveAspectRatio="none">${out}</svg>`;
}

// ---------- схема груди с четырьмя точками выслушивания (вид спереди: правая сторона человека — слева) ----------
const POINTS = [
  { k: 'AV', n: 1, x: 92, y: 72, name: 'Аортальная', where: '2-е межреберье справа от грудины' },
  { k: 'PV', n: 2, x: 128, y: 72, name: 'Лёгочная', where: '2-е межреберье слева от грудины' },
  { k: 'TV', n: 3, x: 119, y: 118, name: 'Трикуспидальная', where: '4-е межреберье слева у грудины' },
  { k: 'MV', n: 4, x: 148, y: 134, name: 'Митральная', where: 'верхушка: 5-е межреберье, под соском' },
];
function chest({ done = [], w = 170 } = {}) {
  const id = `sk${++uid}`;
  const pts = POINTS.map(p => {
    const on = done.includes(p.k);
    return `<g><circle cx="${p.x}" cy="${p.y}" r="11" fill="${on ? '#8E1B3F' : '#FFFCF7'}" stroke="${on ? '#8E1B3F' : 'rgba(31,26,28,.35)'}" stroke-width="1.5" ${on ? '' : 'stroke-dasharray="3 2.5"'}/>
      ${on ? `<circle cx="${p.x}" cy="${p.y}" r="17" fill="none" stroke="#8E1B3F" stroke-opacity=".18" stroke-width="5"/>` : ''}
      <text x="${p.x}" y="${p.y + 4}" text-anchor="middle" font-family="JetBrains Mono" font-size="11" fill="${on ? '#fff' : 'rgba(31,26,28,.6)'}">${p.n}</text></g>`;
  }).join('');
  return `<svg width="${w}" viewBox="0 0 220 200"><defs><linearGradient id="${id}" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stop-color="#EFE2D6"/><stop offset="1" stop-color="#F6EEE6"/></linearGradient></defs>
    <path d="M94 8v20M126 8v20" stroke="rgba(31,26,28,.18)" stroke-width="1.5" fill="none"/>
    <path d="M44 56C50 40 76 32 94 28c8 7 24 7 32 0 18 4 44 12 50 28l10 140H34Z" fill="url(#${id})" stroke="rgba(31,26,28,.16)" stroke-width="1.5"/>
    <path d="M66 48q20 8 38 2M116 50q18 6 38-2" stroke="rgba(31,26,28,.16)" stroke-width="1.5" fill="none" stroke-linecap="round"/>
    <path d="M110 46v104" stroke="rgba(31,26,28,.14)" stroke-width="5" stroke-linecap="round"/>
    <path d="M70 92q20 10 34 6M116 98q16 4 36-6M72 120q18 10 32 6M116 126q16 4 34-6" stroke="rgba(31,26,28,.07)" stroke-width="1.5" fill="none"/>
    ${pts}</svg>`;
}

// ---------- общие куски ----------
const topbar = (title = 'Auscult', sub = 'ИИ-проверка сердца') => `<div class="topbar">
  <button class="icbtn" data-go="drawer" aria-label="Меню">${icon('menu')}</button>
  <div class="tb-title"><span class="wordmark">${title}</span><span class="tb-sub">${sub}</span></div>
  <button class="icbtn" data-go="chat-new" aria-label="Новая проверка">${icon('edit')}</button></div>`;
const composer = (placeholder = 'Сообщение', active = false) => `<div class="composer">
  <button class="icbtn" data-go="howto" aria-label="Прикрепить">${icon('clip')}</button>
  <div class="input">${placeholder}</div>
  <button class="send ${active ? '' : 'off'}">${icon('up', 20, 2.2)}</button></div><div class="home-ind"></div>`;
const ai = (html, anchor = false) => `<div class="msg ai"${anchor ? ' data-anchor' : ''}><div class="ai-av">${logo(20)}</div><div class="ai-body">${html}</div></div>`;
const me = (html) => `<div class="msg me"><div class="bubble">${html}</div></div>`;
const chat = (msgs, { suggest = '', foot = composer(), extra = '' } = {}) =>
  `${statusBar()}${topbar()}<div class="messages">${msgs}</div>${suggest}${extra}${foot}`;
const navbar = (title, right = '') => `<div class="navbar"><button class="icbtn" data-back aria-label="Назад">${icon('left')}</button><div class="nb-title">${title}</div><div style="width:44px">${right}</div></div>`;
const provenance = `<div class="res-foot">${icon('cpu', 16)}<span>Вердикт выдала обученная модель по звуку. ИИ-помощник только объясняет его. Это не диагноз.</span></div>`;

const childResult = `<div class="result signs">
  <div class="res-kicker"><i></i>Детская модель · Алия, 6 лет</div>
  <div class="res-title">Есть признаки. Покажите ребёнка кардиологу</div>
  <div class="scale"><div class="tick"></div><div class="mark" style="left:91%"></div></div>
  <div class="scale-l"><span>признаков нет</span><span>порог</span><span>есть признаки</span></div>
  <div class="res-rows">
    <div class="r"><span>Шум в записях</span><b>слышен</b></div>
    <div class="r"><span>Похоже на</span><b>дефект межжелудочковой перегородки</b></div>
    <div class="r"><span>Записи</span><b>2 из 2 подошли</b></div>
  </div>
  <div class="res-actions">
    <button class="btn ghost" data-go="detail">Подробнее ${icon('right', 16)}</button>
    <button class="btn ghost" data-go="report">${icon('file', 16)} Для врача</button>
  </div>${provenance}</div>`;

// ---------- экраны ----------
const SCREENS = [
  // ===== вход =====
  {
    id: 'login', group: 'Вход', title: 'Вход через WhatsApp',
    note: 'Первое, что видит человек. Одна кнопка: номер подтверждает сам WhatsApp, СМС и пароль не нужны. Согласие одной строкой, как в любом ИИ-приложении.',
    html: () => `${statusBar()}<div class="login">
      <div class="hero">
        <div class="logo-ring">${logo(64)}</div>
        <h1>Auscult</h1>
        <p class="tag">Проверка сердца по записи стетоскопа. Слушают обученные модели, объясняет ИИ.</p>
        <svg class="pulse-line" width="220" height="40" viewBox="0 0 220 40"><path d="M0 20h70l8-14 10 28 9-22 6 8h117" fill="none" stroke="#8E1B3F" stroke-opacity=".35" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"/></svg>
      </div>
      <button class="btn wa" data-go="login-wait">${waIcon()} Войти через WhatsApp</button>
      <p class="small fine">Откроется WhatsApp с готовым сообщением. Просто отправьте его.<br>Продолжая, вы принимаете <a>Условия</a> и <a>обработку данных о здоровье</a>.</p>
      <p class="demo" data-go="chat-new">Демо-вход для защиты</p>
    </div><div class="home-ind"></div>`,
  },
  {
    id: 'login-wait', group: 'Вход', title: 'Ждём сообщение',
    note: 'Человек вернулся из WhatsApp. Путь виден по шагам. Код живёт 2 минуты, и предупреждение «не пересылайте» уже есть в самом сообщении.',
    html: () => `${statusBar()}<div class="login">
      <div class="hero">
        <div class="logo-ring" style="width:80px;height:80px;border-radius:26px;margin-bottom:24px">${logo(44)}</div>
        <div class="wait-card">
          <h2>Подтверждаем номер</h2>
          <p class="small">Отправьте сообщение в WhatsApp, мы его сразу увидим.</p>
          <ul class="steps">
            <li class="done"><span class="st">${icon('check', 14, 3)}</span>WhatsApp открыт</li>
            <li class="now" data-go="login-ok"><span class="st"></span>Ждём ваше сообщение…</li>
            <li><span class="st">3</span>Вход в приложение</li>
          </ul>
          <span class="code-pill">${icon('lock', 14)} Код HRT-4821 · 1:42</span>
        </div>
      </div>
      <button class="btn wa" data-go="login-ok">${waIcon()} Открыть WhatsApp ещё раз</button>
      <p class="demo" data-back>Отмена</p>
    </div><div class="home-ind"></div>`,
  },
  {
    id: 'login-ok', group: 'Вход', title: 'Номер подтверждён',
    note: 'Короткая пауза успеха (около секунды), потом сразу чат. Анкет нет: имя и возраст ИИ-помощник спросит сам в разговоре.',
    html: () => `${statusBar()}<div class="login" data-go="chat-new">
      <div class="hero">
        <div class="ok-big">${icon('check', 46, 2.6)}</div>
        <h2 class="big-title" style="margin-top:40px">Номер подтверждён</h2>
        <p class="sub" style="font-family:var(--mono)">+7 701 ••• 21 45</p>
      </div>
    </div><div class="home-ind"></div>`,
  },

  // ===== чат =====
  {
    id: 'chat-new', group: 'Чат с ИИ', title: 'Первый разговор',
    note: 'Главный экран — чат. Помощник сразу говорит, кто он, что умеет и что ему нужно. Подсказки над полем ввода снимают страх пустого экрана.',
    html: () => chat(
      ai(`<p>Здравствуйте! Я <b>ИИ-помощник Auscult</b>. Помогаю проверить сердце по записи электронного стетоскопа.</p>
          <p>Сам звук я не слушаю: его анализируют две медицинские модели, <b>детская</b> (от 3 месяцев до 17 лет) и <b>взрослая</b>. Я собираю нужное, отправляю запись и объясняю результат простыми словами.</p>
          <p>Как к вам обращаться и сколько вам лет?</p>`),
      {
        suggest: `<div class="suggest"><button class="chip" data-go="chat-child-1">${icon('heart', 15)} Проверить ребёнка</button><button class="chip">Что нужно для проверки?</button><button class="chip" data-go="about">Насколько это точно?</button></div>`,
      }),
  },
  {
    id: 'chat-child-1', group: 'Чат с ИИ', title: 'Для кого и самочувствие',
    note: 'Ответы — нажатием на варианты, а не вводом. Возраст берётся из семьи, и он сам выбирает модель. Опасные симптомы распознаёт код, а не ИИ.',
    html: () => chat(
      me('Меня зовут Айгерим, мне 34. Хочу проверить дочку') +
      ai(`<p>Приятно познакомиться, Айгерим! Для кого проверка?</p>
          <div class="chips"><button class="chip">${icon('user', 15)} Я <span class="age">34</span></button><button class="chip on">Алия <span class="age">6 лет</span></button><button class="chip add">${icon('plus', 15)} Добавить</button></div>`) +
      ai(`<p>Алии 6 лет, поэтому запись послушает <b>детская модель</b>. Замечали ли вы что-то из этого?</p>
          <div class="chips"><button class="chip on">Быстро устаёт</button><button class="chip">Одышка при игре</button><button class="chip">Плохо набирает вес</button><button class="chip">Синеют губы</button><button class="chip">Обмороки</button><button class="chip">Ничего из этого</button></div>`),
      { suggest: `<div class="suggest"><button class="chip on" data-go="chat-child-2">Готово, дальше ${icon('right', 15)}</button></div>`, foot: composer('Или ответьте своими словами', false) }),
  },
  {
    id: 'chat-child-2', group: 'Чат с ИИ', title: 'Записи и анализ',
    note: 'Карточка со схемой груди: к каждой из 4 точек свой файл. Качество проверяется сразу. Хватит и одной записи, но четыре точнее. Затем этапы анализа.',
    html: () => chat(
      ai(`<p>Понятно, отмечу «быстро устаёт». Теперь прикрепите записи стетоскопа. Лучше все 4 точки, но хватит и одной.</p>
        <div class="card">
          <div class="k">Записи · Алия</div>
          <div class="chest-wrap">${chest({ done: ['PV', 'MV'], w: 150 })}</div>
          <ul class="points">
            <li><span class="pnum">1</span><div class="pinfo"><b>Аортальная</b><span>не обязательно</span></div><span class="attach" data-go="howto">${icon('plus', 16)} Файл</span></li>
            <li class="has"><span class="pnum">2</span><div class="pinfo"><b>Лёгочная</b><span>pv_alia.wav · 22 с</span></div><span class="q good">хорошая</span></li>
            <li><span class="pnum">3</span><div class="pinfo"><b>Трикуспидальная</b><span>не обязательно</span></div><span class="attach">${icon('plus', 16)} Файл</span></li>
            <li class="has"><span class="pnum">4</span><div class="pinfo"><b>Митральная</b><span>mv_alia.wav · 18 с</span></div><span class="q good">хорошая</span></li>
          </ul>
          <button class="btn brand" style="height:48px;margin-top:8px;font-size:16px" data-go="chat-child-result">Отправить на анализ · 2 записи</button>
        </div>`) +
      me('Отправила 2 записи') +
      ai(`<div class="card analysis" data-go="chat-child-result">
          <div class="k">Анализ · детская модель</div>
          <ul class="steps">
            <li class="done"><span class="st">${icon('check', 14, 3)}</span>Записи получены</li>
            <li class="done"><span class="st">${icon('check', 14, 3)}</span>Качество: обе подходят</li>
            <li class="now"><span class="st"></span>Модель слушает сердце…</li>
            <li><span class="st">4</span>Готовлю объяснение</li>
          </ul>
          <div class="bar"><i></i></div>
        </div>`),
      { foot: composer() }),
  },
  {
    id: 'chat-child-result', group: 'Чат с ИИ', title: 'Результат: ребёнок',
    note: 'Пик всего пути. Вердикт — карточка, нарисованная из кодов модели: ИИ не может её изменить. Ниже человеческое объяснение и что делать по шагам. Никогда «у вас порок».',
    html: () => chat(
      ai(childResult, true) +
      ai(`<p>Айгерим, модель услышала в записях Алии <b>шум</b>, который стоит показать детскому кардиологу.</p>
          <p>Это <b>не диагноз</b>. Шумы бывают у многих детей, и чаще всего они безобидны. Разобраться точно может только УЗИ сердца.</p>
          <ol><li>Запишитесь к детскому кардиологу в ближайшие недели.</li><li>Возьмите отчёт: в нём всё, что нужно врачу.</li><li>Если появится одышка в покое или посинеют губы, звоните 103.</li></ol>`),
      { suggest: `<div class="suggest"><button class="chip">Это опасно?</button><button class="chip">Что такое дефект перегородки?</button><button class="chip" data-go="chat-adult">Проверить меня</button></div>` }),
  },
  {
    id: 'chat-adult', group: 'Чат с ИИ', title: 'Результат: взрослый',
    note: 'У взрослых три ответа: ритм, пульс, насосная функция. Честная пометка о надёжности: до 40 лет у модели меньше данных, и это сказано прямо.',
    html: () => chat(
      me(`Теперь меня, вот 4 записи <span style="color:var(--ink-3)">${icon('clip', 14)}</span>`) +
      ai(`<div class="result ok">
          <div class="res-kicker"><i></i>Взрослая модель · Айгерим, 34</div>
          <div class="res-title">Признаков проблем не найдено</div>
          <div class="res-rows">
            <div class="r"><span>Ритм</span><b class="v-ok">ровный ${icon('check', 15, 2.4)}</b></div>
            <div class="r"><span>Пульс</span><b class="mono">72 <small style="font-family:var(--sans);font-weight:400;color:var(--ink-3)">уд/мин</small></b></div>
            <div class="r"><span>Насосная функция</span><b class="v-ok">снижения нет</b></div>
          </div>
          <div class="notice" style="background:var(--unclear-soft);color:#3c4b5e;margin-top:14px;padding:10px 12px;font-size:13px">${icon('info', 16)}<span>Модель для взрослых точнее всего после 40 лет. Для вас результат <b>ориентировочный</b>.</span></div>
          ${provenance}</div>`, true) +
      ai(`<p>Хорошие новости: ритм ровный, пульс спокойный, признаков ослабления сердца нет.</p><p>Если появятся перебои, одышка или отёки, сделайте новую проверку или обратитесь к терапевту.</p>`),
      { suggest: `<div class="suggest"><button class="chip">Какой пульс нормальный?</button><button class="chip" data-go="detail">Подробнее</button></div>` }),
  },
  {
    id: 'chat-urgent', group: 'Чат с ИИ', title: 'Срочный симптом',
    note: 'Красный цвет есть в приложении только здесь. Карточку вызывает код по списку опасных симптомов, а не догадка ИИ. Кнопка звонка — главное действие экрана.',
    html: () => chat(
      me('Давит в груди уже минут 30, отдаёт в руку. Проверь сердце') +
      ai(`<div class="urgent-card">
          <div class="k">${icon('alert', 16, 2.2)} Не ждите проверки</div>
          <h4>Вызовите скорую прямо сейчас</h4>
          <p>Давящая боль в груди дольше 15 минут может быть сердечным приступом. Запись стетоскопа этого не исключит.</p>
          <div class="two"><button class="btn urgent">${icon('phone', 18)} Позвонить 103</button><button class="btn ghost" style="height:56px">112</button></div>
        </div>`, true) +
      ai(`<p>Пожалуйста, позвоните сейчас. Пока ждёте: сядьте, не ходите, откройте входную дверь и держите телефон рядом.</p><p>Проверку сделаем потом, когда врачи вас осмотрят.</p>`),
      { suggest: '' }),
  },
  {
    id: 'chat-errors', group: 'Чат с ИИ', title: 'Ошибки и вопросы не по теме',
    note: 'Ошибки — обычные сообщения в чате, и в каждом есть действие: «Как записать», «Заменить файл». На вопросы не по теме помощник вежливо отказывает и возвращает к проверке.',
    html: () => chat(
      ai(`<div class="notice warn">${icon('quiet', 20)}<span><b>Запись «Аортальная» слишком тихая.</b> Модель её не услышит. Остальные записи в порядке.</span></div>
          <div class="res-actions" style="margin-top:8px"><button class="btn ghost" data-go="howto">${icon('book', 16)} Как записать</button><button class="btn ghost">Заменить файл</button></div>`) +
      me('А какой сейчас курс доллара?') +
      ai(`<p>С этим я не помогу: я умею только проверять сердце по записи стетоскопа и объяснять результат.</p><p>Заменим тихую запись или отправим те, что есть?</p>`),
      {
        extra: `<div class="notice net">${icon('wifioff', 18)}<span>Нет соединения. Отправлю, как только появится сеть.</span></div>`,
        suggest: `<div class="suggest"><button class="chip">Отправить 3 записи</button><button class="chip">Заменить тихую</button></div>`,
      }),
  },

  // ===== меню и профиль =====
  {
    id: 'drawer', group: 'Меню и профиль', title: 'Меню слева',
    note: 'Как в привычных ИИ-приложениях: новая проверка, история по датам с цветной точкой вердикта, внизу профиль и выход. Поиск по проверкам.',
    html: () => `${SCREENS.find(s => s.id === 'chat-child-result').html()}<div class="scrim" data-back></div>
      <div class="drawer">${statusBar(false, false)}<div class="in">
        <div class="search">${icon('search', 18)} Поиск по проверкам</div>
        <button class="newchat" data-go="chat-new"><span class="ni">${icon('plus', 18, 2.4)}</span>Новая проверка</button>
        <div class="hist">
          <h5>Сегодня</h5>
          <button class="cur" data-go="chat-child-result"><span class="dot" style="background:var(--signs)"></span><span class="t">Алия, сердце<small>есть признаки · 14:32</small></span></button>
          <button data-go="chat-adult"><span class="dot" style="background:var(--ok)"></span><span class="t">Я, ритм и пульс<small>признаков нет · 14:40</small></span></button>
          <h5>Вчера</h5>
          <button data-go="chat-errors"><span class="dot" style="background:var(--unclear)"></span><span class="t">Алия, первая попытка<small>запись тихая · 21:05</small></span></button>
          <h5>Ноябрь</h5>
          <button data-go="chat-adult"><span class="dot" style="background:var(--ok)"></span><span class="t">Мама, ритм<small>ровный · 18 ноя</small></span></button>
          <button data-go="chat-urgent"><span class="dot" style="background:var(--urgent)"></span><span class="t">Я, боль в груди<small>срочно · 2 ноя</small></span></button>
        </div>
        <div class="drawer-links"><button data-go="about">${icon('info', 18)} О системе</button><button class="out" data-go="login">${icon('out', 18)} Выйти</button></div>
        <div class="me-row" data-go="profile"><div class="avatar">А</div><div class="t">Айгерим<small>+7 701 ••• 21 45</small></div><span class="chev">${icon('right', 18)}</span></div>
      </div></div><div class="home-ind"></div>`,
  },
  {
    id: 'profile', group: 'Меню и профиль', title: 'Профиль и семья',
    note: 'Семья — главное в профиле: у каждого своя дата рождения, а значит, своя модель. Здесь же Face ID, хранение записей и полное удаление данных.',
    html: () => `${statusBar()}${navbar('Профиль')}<div class="body">
      <div class="profile-head"><div class="avatar">А</div><h2>Айгерим</h2><small>+7 701 ••• 21 45</small></div>
      <div class="sec"><h5>Семья</h5><div class="list">
        <div class="it"><div class="avatar" style="width:36px;height:36px;font-size:14px">А</div><div class="t">Я<small>34 года · 12.05.1992</small></div><span class="tag-model adult">взрослая</span></div>
        <div class="it"><div class="avatar" style="width:36px;height:36px;font-size:14px;background:linear-gradient(135deg,#F3D9C9,#E7B99E)">А</div><div class="t">Алия, дочь<small>6 лет · 03.03.2020</small></div><span class="tag-model">детская</span></div>
        <div class="it"><div class="avatar" style="width:36px;height:36px;font-size:14px;background:linear-gradient(135deg,#DCD3E6,#BFB2D1);color:#3E2F57">Г</div><div class="t">Мама<small>61 год · 19.08.1965</small></div><span class="tag-model adult">взрослая</span></div>
        <div class="it" style="color:var(--brand)"><span class="ico" style="background:var(--brand-soft);color:var(--brand)">${icon('plus', 18)}</span><div class="t">Добавить близкого</div></div>
      </div></div>
      <div class="sec"><h5>Безопасность и данные</h5><div class="list">
        <div class="it"><span class="ico">${icon('face', 18)}</span><div class="t">Вход по Face ID</div><span class="toggle"></span></div>
        <div class="it"><span class="ico">${icon('wave', 18)}</span><div class="t">Хранить записи<small>чтобы переслушать и перепроверить</small></div><span class="toggle"></span></div>
        <div class="it" data-go="about"><span class="ico">${icon('info', 18)}</span><div class="t">О системе и точности</div><span class="chev">${icon('right', 18)}</span></div>
      </div></div>
      <div class="sec"><div class="list">
        <div class="it" data-go="login"><span class="ico">${icon('out', 18)}</span><div class="t">Выйти</div></div>
        <div class="it danger"><span class="ico">${icon('trash', 18)}</span><div class="t">Удалить аккаунт и все данные<small style="color:rgba(210,35,42,.7)">записи, проверки, семья — без возврата</small></div></div>
      </div></div>
    </div><div class="home-ind"></div>`,
  },

  // ===== результат и отчёт =====
  {
    id: 'detail', group: 'Результат и отчёт', title: 'Подробный результат',
    note: 'Открывается из карточки. Видно, где именно модель услышала шум: оранжевые участки на записи можно прослушать. Точность указана честно, в процентах на незнакомых детях.',
    html: () => `${statusBar()}${navbar('Результат', `<button class="icbtn">${icon('share', 20)}</button>`)}<div class="body">
      <div class="sub" style="margin:0 4px">Алия, 6 лет · 4 декабря, 14:32</div>
      <div class="verdict-banner signs">
        <div class="res-kicker"><i></i>Детская модель</div>
        <div class="res-title">Есть признаки. Нужен осмотр кардиолога и УЗИ сердца</div>
        <div class="scale"><div class="tick"></div><div class="mark" style="left:91%"></div></div>
        <div class="scale-l"><span>признаков нет</span><span>есть признаки</span></div>
      </div>
      <div class="sec"><h5>Где модель услышала шум</h5>
        <div class="rec"><div class="rec-top"><span class="play">${icon('play', 14)}</span><div class="t"><b>2 · Лёгочная</b><small>22 с · качество хорошее</small></div><span class="q bad">шум</span></div>
          ${wave({ seed: 3, murmur: true, hot: [[0, 1]] })}</div>
        <div class="rec"><div class="rec-top"><span class="play">${icon('play', 14)}</span><div class="t"><b>4 · Митральная</b><small>18 с · качество хорошее</small></div><span class="q bad">шум</span></div>
          ${wave({ seed: 9, murmur: true, hot: [[0.25, 1]], bpm: 92 })}</div>
        <div class="wave-legend"><span><i style="background:var(--signs)"></i>здесь модель слышит шум</span><span><i style="background:var(--ink-4)"></i>тоны сердца</span></div>
      </div>
      <div class="sec"><h5>Детали</h5><div class="list">
        <div class="it"><div class="t">Похоже на<small>дефект межжелудочковой перегородки (VSD)</small></div><b style="font-family:var(--mono);font-weight:500">78%</b></div>
        <div class="it"><div class="t">Шум слышен<small>в обеих записях</small></div><b style="font-family:var(--mono);font-weight:500">92%</b></div>
        <div class="it"><div class="t">Симптомы<small>быстро устаёт</small></div></div>
      </div></div>
      <div class="sec"><h5>Насколько можно доверять</h5>
        <div class="stats"><div class="stat"><b>87%</b><span>детей с пороком модель находит</span></div><div class="stat"><b>1%</b><span>здоровых детей встревожит зря</span></div></div>
        <p class="small" style="margin:10px 4px 0">Проверено на 340 детях, которых модель никогда не слышала. Подтвердить или снять подозрение может только УЗИ сердца.</p>
      </div>
    </div><div class="bottom-cta"><button class="btn dark" data-go="report">${icon('file', 18)} Отчёт для врача</button></div><div class="home-ind"></div>`,
  },
  {
    id: 'report', group: 'Результат и отчёт', title: 'Отчёт для врача (PDF)',
    note: 'Одна страница для кардиолога: кто, когда, какие записи, что сказала модель и с какой точностью, ограничения метода. Отправить в WhatsApp или распечатать.',
    html: () => `${statusBar()}${navbar('Отчёт для врача')}<div class="pdf-bg"><div class="sheet">
      <div class="sh-top"><b>Auscult</b><span>Автоматический анализ звуков сердца</span></div>
      <h6>Пациент</h6>
      <table><tr><td>Имя</td><td>Алия</td></tr><tr><td>Дата рождения</td><td>03.03.2020 (6 лет)</td></tr><tr><td>Дата проверки</td><td>04.12.2026, 14:32</td></tr><tr><td>Жалобы (со слов родителя)</td><td>быстро устаёт</td></tr></table>
      <h6>Записи</h6>
      <table><tr><td>Лёгочная точка (2)</td><td>22 с, 4000 Гц, качество хорошее</td></tr><tr><td>Митральная точка (4)</td><td>18 с, 4000 Гц, качество хорошее</td></tr></table>
      <div class="vbox"><b>Есть признаки патологии: рекомендована ЭхоКГ</b>Оценка 0,91 (порог 0,48). Шум выявлен в обеих записях. Наиболее вероятно: дефект межжелудочковой перегородки (78%).</div>
      <h6>Метод и точность</h6>
      <p>Нейросеть M2D (ViT), обучена на 1 358 детях (CirCor, ZCHSound). На закрытом тесте из 340 детей: AUROC 0,98, чувствительность 87%, специфичность 99% для VSD/ASD/PDA.</p>
      <h6>Ограничения</h6>
      <p>Не является медицинским заключением. Не исключает патологию без слышимого шума. Не предназначен для детей младше 3 месяцев.</p>
      <div class="foot">ID проверки 7f3c9a1e · модель children/m2d_zoom · auscult</div>
    </div></div>
    <div class="pdf-actions"><button class="btn ghost" style="height:52px">${icon('file', 18)} Сохранить</button><button class="btn dark" style="height:52px">${icon('share', 18)} Отправить</button></div><div class="home-ind"></div>`,
  },
  {
    id: 'howto', group: 'Результат и отчёт', title: 'Как записать',
    note: 'Шторка поверх чата. Помощник открывает её сам при плохой записи или по скрепке. Схема точек та же, что в карточке записей: человек узнаёт её.',
    html: () => `${SCREENS.find(s => s.id === 'chat-errors').html()}<div class="scrim" data-back></div>
      <div class="sheet-modal"><div class="grab"></div><div class="body" style="padding-top:8px">
        <div class="big-title">Как записать сердце</div>
        <p class="sub">Электронный стетоскоп, 20–30 секунд в каждой точке</p>
        <div class="chest-wrap" style="margin-top:16px">${chest({ done: ['AV', 'PV', 'TV', 'MV'], w: 210 })}</div>
        <ul class="points" style="margin-top:4px">${POINTS.map(p => `<li class="has"><span class="pnum">${p.n}</span><div class="pinfo"><b>${p.name}</b><span style="font-family:var(--sans)">${p.where}</span></div></li>`).join('')}</ul>
        <ul class="how">
          <li><span class="n">1</span><div><b>Тишина и покой</b><p>Человек спокойно сидит или лежит, не разговаривает. Ребёнка можно держать на руках.</p></div></li>
          <li><span class="n">2</span><div><b>Прямо на кожу</b><p>Мембрану прижмите плотно, не через одежду, и не двигайте во время записи.</p></div></li>
          <li><span class="n">3</span><div><b>Файл</b><p>WAV или FLAC, от 5 секунд до 2 минут. Подойдёт файл из приложения стетоскопа.</p></div></li>
        </ul>
        <button class="btn dark" style="margin-top:16px" data-back>Понятно</button>
      </div></div>`,
  },
  {
    id: 'about', group: 'Результат и отчёт', title: 'О системе',
    note: 'Честный ответ на вопрос «а как это работает и можно ли верить». Путь записи по шагам, кто за что отвечает, точность на закрытых проверках и ограничения.',
    html: () => `${statusBar()}${navbar('О системе')}<div class="body">
      <div class="big-title">Как это работает</div>
      <ul class="pipe" style="margin-top:16px">
        <li><span class="pi">${icon('steth', 20)}</span><div><span class="who">вы</span><b>Запись стетоскопа</b><p>До 4 точек, от 5 секунд до 2 минут.</p></div></li>
        <li><span class="pi">${icon('shield', 20)}</span><div><span class="who">сервер</span><b>Проверка качества</b><p>Тихие, короткие и перегруженные записи не идут в анализ.</p></div></li>
        <li><span class="pi">${icon('cpu', 20)}</span><div><span class="who">наши модели</span><b>Анализ звука</b><p>По возрасту: детская модель (3 мес – 17 лет) или взрослая (ритм, пульс, насосная функция).</p></div></li>
        <li><span class="pi">${icon('chat', 20)}</span><div><span class="who">ИИ-помощник</span><b>Объяснение</b><p>ИИ на основе Claude объясняет готовый результат. Звук он не слышит и вердикт не меняет.</p></div></li>
      </ul>
      <div class="sec"><h5>Детская модель · 340 незнакомых детей</h5><div class="stats">
        <div class="stat"><b>87%</b><span>находит детей с пороком (VSD, ASD, PDA)</span></div>
        <div class="stat"><b>1%</b><span>ложных тревог у здоровых</span></div>
        <div class="stat"><b>0,98</b><span>AUROC, качество разделения</span></div>
        <div class="stat"><b>87%</b><span>верно называет тип порока</span></div>
      </div></div>
      <div class="sec"><h5>Взрослая модель · ритм</h5><div class="stats">
        <div class="stat"><b>88%</b><span>находит неровный ритм</span></div>
        <div class="stat"><b>2%</b><span>ложных тревог при ровном ритме</span></div>
      </div></div>
      <div class="sec"><h5>Ограничения</h5><p class="prose">Auscult <b>не ставит диагноз</b> и не заменяет врача. Не подходит для детей младше 3 месяцев. Не услышит болезнь, которая не даёт шума. Нужна запись электронного стетоскопа, а не микрофона телефона.</p></div>
      <p class="small" style="margin-top:24px;text-align:center">Auscult 1.0 · дипломный проект · модели обучены автором</p>
    </div><div class="home-ind"></div>`,
  },
];
