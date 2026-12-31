"""The package for registering the program with the copyright register: the source listing (PDF) and the abstract (DOCX).

    .venv/Scripts/python.exe docs/copyright/build.py        (needs reportlab and python-docx)

Only our own code goes into the listing: no keys (.env), no model weights, no datasets, no third-party libraries or fonts, no tests.
Names in square brackets are filled in docs/copyright/people.json.
    python docs/copyright/build.py [project root] [output folder]
"""
import json
import sys
from datetime import date
from pathlib import Path

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Cm, Pt
from reportlab.lib.pagesizes import A4
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen import canvas

ROOT = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else Path(__file__).resolve().parents[2]
OUT = Path(sys.argv[2]) if len(sys.argv) > 2 else ROOT / "out" / "copyright"
FOLDERS = {"server": "backend", "ios": "tynda-app", "admin": "admin-panel", "bridge": "whatsapp-bridge"}   # the release's names


def here(folder: str) -> str:
    """A folder of the working copy, or its name in the release."""
    top, _, rest = folder.partition("/")
    return folder if (ROOT / top).exists() else "/".join(filter(None, [FOLDERS.get(top, top), rest]))
TITLE = "Tyńda — мобильная интеллектуальная система раннего выявления патологий сердца на основе глубокого обучения"
SHORT = "Tyńda"
VERSION = "1.0"

PARTS = [
    ("Серверная часть: API, вход, чат с ИИ-помощником, клинические правила", "server/heartapi", (".py",)),
    ("Модели глубокого обучения: данные, обучение, дистилляция, оценка", "ml/cardio", (".py",)),
    ("Мобильное приложение: логика (Swift-пакет AuscultKit)", "ios/AuscultKit/Sources", (".swift",)),
    ("Мобильное приложение: интерфейс iPhone (SwiftUI)", "ios/App", (".swift",)),
    ("Панель администратора (React, TypeScript)", "admin/src", (".ts", ".tsx", ".css")),
    ("Мост WhatsApp для входа по номеру (Node.js)", "bridge/src", (".js",)),
]

PEOPLE = {"authors": "[ФИО автора полностью]", "holder": "[Правообладатель: ФИО или наименование организации]",
          "city": "[Город]", "supervisor": "[ФИО научного руководителя, если соавтор]"}


def count(n: int, one: str, few: str, many: str) -> str:
    """A number with its Russian noun: 1 файл, 93 файла, 17 261 строка, 246 страниц."""
    word = one if n % 10 == 1 and n % 100 != 11 else few if 2 <= n % 10 <= 4 and not 12 <= n % 100 <= 14 else many
    return f"{n:,}".replace(",", "\u00a0") + " " + word


def people() -> dict:
    f = Path(__file__).with_name("people.json")
    return {**PEOPLE, **(json.loads(f.read_text(encoding="utf-8")) if f.exists() else {})}


def files() -> list[tuple[str, list[Path]]]:
    skip = {"node_modules", "dist", "build", ".build", "__pycache__", "DerivedData", "Tests", "tests"}
    out = []
    for title, folder, ext in PARTS:
        chosen = sorted(p for p in (ROOT / here(folder)).rglob("*")
                        if p.is_file() and p.suffix in ext and not skip & set(p.relative_to(ROOT).parts))
        out.append((title, chosen))
    return out


# ---------- the listing

FONT, SIZE, LEAD = "Mono", 7.4, 9.2
MARGIN_X, TOP, BOTTOM = 42, 50, 46
W, H = A4
COLS = int((W - 2 * MARGIN_X - 34) / (SIZE * 0.6))          # characters per line after the line number


def layout(parts) -> list[list[tuple[str, str]]]:
    """Pages of (kind, text) lines: kind is part | file | code | gap."""
    rows: list[tuple[str, str]] = []
    for i, (title, paths) in enumerate(parts, 1):
        rows += [("part", f"{i}. {title}"), ("gap", "")]
        for p in paths:
            rel = p.relative_to(ROOT).as_posix()
            text = p.read_text(encoding="utf-8").expandtabs(4).splitlines()
            rows += [("file", f"Файл: {rel}  ({len(text)} строк)")]
            for n, line in enumerate(text, 1):
                chunks = [line[k:k + COLS] for k in range(0, max(len(line), 1), COLS)] or [""]
                rows.append(("code", f"{n:5d}  {chunks[0]}"))
                rows += [("code", f"     ↳ {c}") for c in chunks[1:]]
            rows.append(("gap", ""))
    per_page = int((H - TOP - BOTTOM) / LEAD)
    pages, page = [], []
    for kind, text in rows:
        if kind in ("part", "file") and len(page) > per_page - 4:      # a heading never sits at the bottom of a page
            pages.append(page)
            page = []
        if len(page) >= per_page:
            pages.append(page)
            page = []
        if kind == "gap" and not page:
            continue
        page.append((kind, text))
    if page:
        pages.append(page)
    return pages


def listing(parts, who: dict) -> Path:
    pdfmetrics.registerFont(TTFont("Mono", str(ROOT / here("ios/App/Fonts") / "JetBrainsMono.ttf")))
    pdfmetrics.registerFont(TTFont("Serif", str(ROOT / here("ios/App/Fonts") / "Literata.ttf")))
    pdfmetrics.registerFont(TTFont("Sans", str(ROOT / here("ios/App/Fonts") / "Onest.ttf")))
    pages = layout(parts)
    first_code = 3                                                        # 1 title, 2 contents
    starts, seen = {}, set()
    for i, page in enumerate(pages):
        for kind, text in page:
            if kind in ("part", "file") and text not in seen:
                seen.add(text)
                starts[text] = i + first_code
    total = len(pages) + first_code - 1
    lines = sum(len(p.read_text(encoding="utf-8").splitlines()) for _, ps in parts for p in ps)
    nfiles = sum(len(ps) for _, ps in parts)

    path = OUT / f"{SHORT} — листинг программы.pdf"
    c = canvas.Canvas(str(path), pagesize=A4)
    c.setTitle(f"{SHORT} — листинг программы для ЭВМ")
    c.setAuthor(who["authors"])

    def footer(n):
        c.setFont("Sans", 8)
        c.setFillGray(0.45)
        c.drawString(MARGIN_X, 26, f"{SHORT} {VERSION} · листинг программы для ЭВМ")
        c.drawRightString(W - MARGIN_X, 26, f"Страница {n} из {total}")
        c.setFillGray(0)

    # 1. title
    c.setFont("Sans", 11)
    c.drawCentredString(W / 2, H - 120, "ЛИСТИНГ ПРОГРАММЫ ДЛЯ ЭВМ")
    c.setFont("Serif", 18)
    y = H - 200
    for part in wrap(TITLE, 46):
        c.drawCentredString(W / 2, y, part)
        y -= 26
    c.setFont("Sans", 11)
    y -= 30
    for label, value in [("Версия", VERSION), ("Автор", who["authors"]), ("Правообладатель", who["holder"]),
                         ("Языки программирования", "Python, Swift, TypeScript, JavaScript"),
                         ("Объём", f"{count(nfiles, 'файл', 'файла', 'файлов')}, {count(lines, 'строка', 'строки', 'строк')} исходного текста, "
                                    f"{count(total, 'страница', 'страницы', 'страниц')}"),
                         ("Дата создания", date.today().strftime("%d.%m.%Y"))]:
        c.setFillGray(0.45)
        c.drawString(90, y, label)
        c.setFillGray(0)
        for k, part in enumerate(wrap(value, 52)):
            c.drawString(250, y - 16 * k, part)
        y -= 16 * max(1, len(wrap(value, 52))) + 10
    c.setFont("Sans", 11)
    c.drawCentredString(W / 2, 80, f"{who['city']}, {date.today().year}")
    footer(1)
    c.showPage()

    # 2. contents
    c.setFont("Serif", 15)
    c.drawString(MARGIN_X, H - 60, "Содержание")
    y = H - 90
    for i, (title, paths) in enumerate(parts, 1):
        key = f"{i}. {title}"
        c.setFont("Sans", 9.5)
        c.drawString(MARGIN_X, y, key)
        c.drawRightString(W - MARGIN_X, y, str(starts.get(key, "")))
        y -= 14
        c.setFont("Sans", 8)
        c.setFillGray(0.4)
        for line in wrap(f"{len(paths)} файлов: " + ", ".join(p.name for p in paths), 125):
            c.drawString(MARGIN_X + 14, y, line)
            y -= 11
        c.setFillGray(0)
        y -= 9
    c.setFont("Sans", 8.5)
    c.setFillGray(0.35)
    y -= 6
    for line in wrap("В листинг включён только исходный текст, написанный для этой программы. Не включены: ключи доступа, веса "
                     "обученных моделей, наборы данных, тесты, шрифты и сторонние библиотеки (PyTorch, FastAPI, SwiftUI, React, "
                     "Baileys и др.), которые программа использует по их лицензиям.", 120):
        c.drawString(MARGIN_X, y, line)
        y -= 12
    c.setFillGray(0)
    footer(2)
    c.showPage()

    # 3.. code
    for i, page in enumerate(pages):
        y = H - TOP
        for kind, text in page:
            if kind == "part":
                c.setFont("Sans", 10.5)
                c.drawString(MARGIN_X, y, text)
                c.setLineWidth(0.6)
                c.line(MARGIN_X, y - 3, W - MARGIN_X, y - 3)
            elif kind == "file":
                c.setFillGray(0.93)
                c.rect(MARGIN_X - 2, y - 2.5, W - 2 * MARGIN_X + 4, LEAD, stroke=0, fill=1)
                c.setFillGray(0)
                c.setFont("Sans", 8)
                c.drawString(MARGIN_X, y, text)
            elif kind == "code":
                c.setFont(FONT, SIZE)
                c.setFillGray(0.55)
                c.drawString(MARGIN_X, y, text[:5])
                c.setFillGray(0)
                c.drawString(MARGIN_X + 34, y, text[7:])
            y -= LEAD
        footer(i + first_code)
        c.showPage()
    c.save()
    return path, lines, nfiles, total


def wrap(s: str, n: int) -> list[str]:
    out, line = [], ""
    for w in s.split():
        if line and len(line) + 1 + len(w) > n:
            out.append(line)
            line = w
        else:
            line = f"{line} {w}".strip()
    return out + ([line] if line else [])


# ---------- the abstract

ABSTRACT = [
    ("Название программы для ЭВМ", TITLE),
    ("Версия", VERSION),
    ("Автор", "{authors}"),
    ("Правообладатель", "{holder}"),
    ("Дата создания", "{today}"),
    ("Область применения",
     "Здравоохранение, кардиология, скрининг (предварительная проверка) заболеваний сердца у детей от 3 месяцев и взрослых; "
     "домашнее использование с электронным стетоскопом; телемедицина; учебные задачи медицинской информатики."),
    ("Назначение",
     "Раннее выявление признаков патологий сердца по записи звуков сердца (фонокардиограмме) с помощью собственных моделей "
     "глубокого обучения и подготовка понятного человеку объяснения и плана дальнейших обследований. Программа не ставит "
     "диагноз и не заменяет врача: она подсказывает, нужно ли обратиться к кардиологу и какие обследования пройти."),
    ("Функциональные возможности", "\n".join([
        "— вход по номеру телефона через WhatsApp (обратный одноразовый код) и демо-вход;",
        "— семья пользователя: несколько человек разного возраста, автоматический выбор модели по возрасту;",
        "— приём записей электронного стетоскопа или телефона (WAV, FLAC, MP3, M4A) до четырёх точек аускультации; проверка, что это "
        "звук сердца; оценка качества каждой записи по согласованности ударов и объяснение ответа «неясно» (шумная запись или "
        "пограничный звук);",
        "— разметка сердечного цикла: каждый удар (тоны S1 и S2, систола, диастола), пульс, ровность ритма, громкость шума по Левину;",
        "— детская модель (3 месяца — 17 лет): признаки врождённого порока сердца, требующего УЗИ, и тип порока "
        "(дефект межжелудочковой или межпредсердной перегородки, другой порок); ответ «есть признаки / нет признаков / неясно» "
        "с гарантией доли ошибок (конформное предсказание);",
        "— взрослая модель (от 18 лет): вероятность снижения насосной функции сердца (фракции выброса ≤ 40 %), "
        "ровность ритма и частота пульса;",
        "— ИИ-помощник в чате: расспрос о жалобах и факторах риска, объяснение результата простыми словами, план: срок, "
        "специалист, обследования с причиной каждого; говорит только о здоровье сердца;",
        "— клинические правила безопасности: срочные симптомы и минимально необходимые обследования определяет программа, "
        "ИИ-помощник может предложить больше, но не меньше;",
        "— история проверок, карточка результата с визуализацией записей, отчёт для врача в PDF;",
        "— защита данных: согласие на обработку данных о здоровье, вход по Face ID, удаление аккаунта и всех данных;",
        "— панель администратора: привязка служебного номера WhatsApp по QR-коду, пользователи, проверки, настройки, журнал."])),
    ("Основные технические характеристики", "\n".join([
        "— архитектура «клиент — сервер»: мобильное приложение iPhone, сервер REST API, веб-панель администратора, мост WhatsApp;",
        "— собственная фундаментальная модель звуков сердца: трансформер M2D (ViT-Base), дообученный без разметки на 60 часах "
        "записей сердца из пяти наборов данных (маскированное предсказание с шумоподавлением);",
        "— модели сервера: свёрточные нейросети, полученные дистилляцией из модели-учителя, в том числе с шумоподавлением "
        "(устойчивость к бытовому шуму); анализ четырёх записей занимает несколько секунд на обычном процессоре без видеокарты;",
        "— сегментация сердечного цикла: свёрточно-рекуррентная нейросеть и полумарковская модель длительностей; пульс совпадает "
        "с ЭКГ в пределах 5 уд/мин у 96 % взрослых;",
        "— точность детской модели на закрытой тестовой выборке (340 детей, для каждой сети открывается один раз), дети с пороком, который слышен, против "
        "здоровых: AUROC 0,98 в обеих клиниках (ZCHSound 0,980, CirCor 0,976); при обещанной доле ошибок 5 % пропущено 3,5 % больных, "
        "ложных тревог 4,7 %; верное название типа порока — 77 % (случайно — 57 %);",
        "— взрослая модель: AUROC 0,90 для сниженной фракции выброса; неровный ритм по звуку против ЭКГ — AUROC 0,99;",
        "— обучение на открытых научных наборах данных: записи сердца CirCor DigiScope, ZCHSound, PhysioNet 2016, BMD-HS, HFrEF "
        "(фракция выброса по УЗИ и синхронная ЭКГ); бытовой шум и речь для устойчивости — ESC-50, FSDD;",
        "— хранение данных: реляционная база данных (SQLite или PostgreSQL), сессии с хешированием, журнал действий;",
        "— объём исходного текста: {files}, {lines}."])),
    ("Язык программирования", "Python 3.10+ (сервер, модели: PyTorch, FastAPI, SQLAlchemy); Swift 5.9 (iOS, SwiftUI); "
                              "TypeScript (React); JavaScript (Node.js)."),
    ("Тип реализующей ЭВМ",
     "Сервер: ЭВМ с процессором x86-64 или ARM64, ОС Linux или Windows, ОЗУ от 2 ГБ. Клиент: смартфон Apple iPhone с iOS 17 и новее. "
     "Панель администратора: ПЭВМ с современным веб-браузером."),
    ("Используемые внешние компоненты",
     "Сторонние библиотеки с открытыми лицензиями (PyTorch, timm, FastAPI, SwiftUI, React, Baileys и др.); предобученная "
     "звуковая модель M2D (NTT, Япония; лицензия для исследований) — начальные веса, которые дообучены на звуках сердца; "
     "языковая модель Claude (Anthropic) через API для текста объяснений. Анализ звука выполняют собственные модели программы; "
     "в API языковой модели звук и номер телефона не передаются."),
]


def abstract(who: dict, lines: int, nfiles: int) -> Path:
    d = Document()
    for s in d.sections:
        s.left_margin = s.right_margin = Cm(2)
        s.top_margin = s.bottom_margin = Cm(2)
    style = d.styles["Normal"]
    style.font.name = "Times New Roman"
    style.font.size = Pt(12)
    h = d.add_paragraph()
    h.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = h.add_run("РЕФЕРАТ ПРОГРАММЫ ДЛЯ ЭВМ")
    r.bold = True
    r.font.size = Pt(14)
    values = {**who, "today": date.today().strftime("%d.%m.%Y"), "lines": count(lines, "строка", "строки", "строк"),
              "files": count(nfiles, "файл", "файла", "файлов")}
    for label, text in ABSTRACT:
        p = d.add_paragraph()
        p.paragraph_format.space_before = Pt(8)
        p.add_run(label + ": ").bold = True
        body = text.format(**values)
        first, *rest = body.split("\n")
        p.add_run(first)
        for line in rest:
            q = d.add_paragraph(line)
            q.paragraph_format.left_indent = Cm(0.6)
            q.paragraph_format.space_before = Pt(0)
    path = OUT / f"{SHORT} — реферат программы.docx"
    d.save(path)
    return path


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    who = people()
    parts = files()
    pdf, lines, nfiles, total = listing(parts, who)
    doc = abstract(who, lines, nfiles)
    print(f"{pdf.name}: {total} pages, {nfiles} files, {lines} lines")
    print(doc.name)
