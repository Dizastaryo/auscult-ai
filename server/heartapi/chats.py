"""What the app uses after login: the account, the family, chats with the assistant, recordings, results."""
import asyncio
import io
import json
import re
import shutil
import uuid
from datetime import date

import soundfile as sf
from fastapi import APIRouter, Depends, File, Form, Request, UploadFile
from fastapi.responses import Response
from pydantic import BaseModel, Field
from sqlalchemy import func, select

from cardio.config import SAMPLE_RATE

from .analysis import MAX_BYTES, MAX_FILES, Refusal, overall, parse_list
from . import clinical
from .i18n import lang, t
from .assistant import Item, Turn, files_message, results_message, today_message, urgent_codes
from .auth import current_user, db, user_out
from .db import Chat, Message, Person, Result, User, audit, now
from .people import RELATIONS, age_words, model_for, person_age, public, validate
from .schemas import Analysis, Site, Symptom

router = APIRouter(prefix="/v1", tags=["app"])
GREETING = ("Здравствуйте! Я Tyńda, ИИ-помощник по здоровью сердца. Расспрошу о самочувствии, наши модели прослушают запись "
            "стетоскопа, а я сведу всё вместе и подскажу, к какому врачу и с какими обследованиями идти. Это не диагноз, а первый шаг."
            "\n\nКого будем проверять?")
SITE_NAMES = {"AV": "аортальная", "PV": "лёгочная", "TV": "трикуспидальная", "MV": "митральная"}


# ---------- account

class MeUpdate(BaseModel):
    name: str | None = Field(None, max_length=80)
    keep_audio: bool | None = None
    consent: str | None = Field(None, max_length=20, description="version of the documents the person accepted, e.g. 2026-12")


@router.get("/me")
def me(request: Request, user: User = Depends(current_user)):
    with db(request).session() as s:
        people = s.scalars(select(Person).where(Person.user_id == user.id).order_by(Person.created_at)).all()
        return {"user": user_out(user), "people": [public(p) for p in people]}


@router.patch("/me")
def update_me(body: MeUpdate, request: Request, user: User = Depends(current_user)):
    with db(request).session() as s:
        u = s.get(User, user.id)
        if body.name is not None:
            u.name = body.name.strip() or None
        if body.keep_audio is not None:
            u.keep_audio = body.keep_audio
        if body.consent and body.consent != u.consent:
            u.consent, u.consent_at = body.consent, now()
            audit(s, u.phone, "consent", version=body.consent)
        return {"user": user_out(u)}


def erase_audio(request: Request, result_ids: list[str]) -> None:
    root = request.app.state.settings.data_dir / "audio"
    for rid in result_ids:
        shutil.rmtree(root / rid, ignore_errors=True)


@router.delete("/me", status_code=204)
def delete_me(request: Request, user: User = Depends(current_user)):
    """Everything goes: account, family, chats, results, kept recordings. Only an audit line without the number remains."""
    with db(request).session() as s:
        u = s.get(User, user.id)
        erase_audio(request, [r.id for r in u.results])
        s.delete(u)
        audit(s, "user", "account_deleted")


# ---------- family

class PersonIn(BaseModel):
    name: str = Field(min_length=1, max_length=80)
    relation: str = "child"
    birth_year: int
    birth_month: int | None = None


def own_person(s, user: User, person_id: str) -> Person:
    p = s.get(Person, person_id)
    if p is None or p.user_id != user.id:
        raise Refusal(404, "not_found", "Такого человека в семье нет.")
    return p


def check_person(body: PersonIn) -> None:
    if body.relation not in RELATIONS:
        raise Refusal(422, "bad_value", "relation: self, child или other.")
    if (why := validate(body.birth_year, body.birth_month)) is not None:
        raise Refusal(422, "bad_birth", why)


@router.get("/people")
def people(request: Request, user: User = Depends(current_user)):
    with db(request).session() as s:
        return [public(p) for p in s.scalars(select(Person).where(Person.user_id == user.id).order_by(Person.created_at))]


@router.post("/people", status_code=201)
def add_person(body: PersonIn, request: Request, user: User = Depends(current_user)):
    check_person(body)
    with db(request).session() as s:
        p = Person(user_id=user.id, name=body.name.strip(), relation=body.relation, birth_year=body.birth_year, birth_month=body.birth_month)
        s.add(p)
        s.flush()
        return public(p)


@router.patch("/people/{person_id}")
def edit_person(person_id: str, body: PersonIn, request: Request, user: User = Depends(current_user)):
    check_person(body)
    with db(request).session() as s:
        p = own_person(s, user, person_id)
        p.name, p.relation, p.birth_year, p.birth_month = body.name.strip(), body.relation, body.birth_year, body.birth_month
        return public(p)


@router.delete("/people/{person_id}", status_code=204)
def remove_person(person_id: str, request: Request, user: User = Depends(current_user)):
    with db(request).session() as s:
        s.delete(own_person(s, user, person_id))


# ---------- chats

def message_out(m: Message) -> dict:
    return {"id": m.id, "role": m.role, "kind": m.kind, "text": m.text, "data": m.data, "created_at": m.created_at}


def visible(m: Message) -> bool:
    return not (m.kind == "text" and not (m.text or "").strip())


def chat_out(c: Chat) -> dict:
    return {"id": c.id, "title": c.title or t("Новая проверка"), "person": c.person.name if c.person else None, "verdict": c.verdict,
            "pending": c.pending, "created_at": c.created_at, "updated_at": c.updated_at}


def own_chat(s, user: User, chat_id: str) -> Chat:
    c = s.get(Chat, chat_id)
    if c is None or c.user_id != user.id:
        raise Refusal(404, "not_found", "Такого чата нет.")
    return c


def conversation(rows: list[Message]) -> list[dict]:
    """The stored conversation with Claude. A system message must be followed by an assistant turn; if the server stopped between the two,
    a fixed placeholder is put in, the same on every request, so what the API sees stays append-only."""
    out = [m for r in rows if r.llm for m in r.llm]
    fixed = []
    for i, m in enumerate(out):
        fixed.append(m)
        if m["role"] == "system" and i + 1 < len(out) and out[i + 1]["role"] != "assistant":
            fixed.append({"role": "assistant", "content": [{"type": "text", "text": "(ответ не был получен)"}]})
    return fixed


def spoken():
    """A chat the person has said something in (a message, files, a check by button). Only these are a part of the history."""
    return select(Message.id).where(Message.chat_id == Chat.id, Message.role == "user").exists()


@router.get("/chats")
def chats(request: Request, user: User = Depends(current_user), q: str = ""):
    with db(request).session() as s:
        stmt = select(Chat).where(Chat.user_id == user.id, spoken()).order_by(Chat.updated_at.desc()).limit(200)
        if q:
            stmt = stmt.where(Chat.title.ilike(f"%{q}%"))
        return [chat_out(c) for c in s.scalars(stmt)]


@router.post("/chats", status_code=201)
def new_chat(request: Request, user: User = Depends(current_user)):
    """A new chat, or the empty one the person already has: opening the app every day must not fill the history with greetings."""
    with db(request).session() as s:
        c = s.scalars(select(Chat).where(Chat.user_id == user.id, ~spoken()).order_by(Chat.created_at.desc())).first()
        if c is None:
            c = Chat(user_id=user.id)
            s.add(c)
            s.flush()
            s.add(Message(chat_id=c.id, role="assistant", kind="text", text=t(GREETING)))   # the model sees it through its instructions
            s.flush()
        else:
            # a chat kept empty greets with today's words in today's language (it once still said "Я Auscult")
            for m in c.messages:
                if m.role == "assistant" and m.kind == "text" and not m.llm and m.text != t(GREETING):
                    m.text = t(GREETING)
            c.updated_at = now()
        return {**chat_out(c), "messages": [message_out(m) for m in c.messages]}


@router.get("/chats/{chat_id}")
def get_chat(chat_id: str, request: Request, user: User = Depends(current_user)):
    with db(request).session() as s:
        c = own_chat(s, user, chat_id)
        return {**chat_out(c), "messages": [message_out(m) for m in c.messages if visible(m)]}


@router.delete("/chats/{chat_id}", status_code=204)
def delete_chat(chat_id: str, request: Request, user: User = Depends(current_user)):
    with db(request).session() as s:
        s.delete(own_chat(s, user, chat_id))


class Say(BaseModel):
    text: str = Field(min_length=1, max_length=2000)


class ChatTools:
    """Our side of Claude's tool calls, within one account and one chat."""

    def __init__(self, request: Request, user: User, chat_id: str):
        self.request, self.user, self.chat_id = request, user, chat_id

    async def __call__(self, name: str, args: dict) -> tuple[dict, Item | list[Item] | None]:
        out = getattr(self, name)(**args)
        return await out if asyncio.iscoroutine(out) else out

    def list_people(self):
        with db(self.request).session() as s:
            return {"people": [public(p) for p in s.scalars(select(Person).where(Person.user_id == self.user.id).order_by(Person.created_at))]}, None

    def save_person(self, person_id, name, relation, birth_year, birth_month):
        if (why := validate(birth_year, birth_month)) is not None:
            return {"saved": False, "reason": why}, None
        with db(self.request).session() as s:
            if person_id:
                p = s.get(Person, person_id)
                if p is None or p.user_id != self.user.id:
                    return {"saved": False, "reason": "no such person_id"}, None
                p.name, p.relation, p.birth_year, p.birth_month = name.strip(), relation, birth_year, birth_month
            else:
                p = Person(user_id=self.user.id, name=name.strip(), relation=relation, birth_year=birth_year, birth_month=birth_month)
                s.add(p)
                s.flush()
            if relation == "self":
                u = s.get(User, self.user.id)
                u.name = u.name or name.strip()
            return {"saved": True, "person": public(p)}, Item("person", data=public(p))

    def show_choices(self, options, multiple, question=""):
        options = list(dict.fromkeys(o.strip()[:60] for o in options if o.strip()))
        if len(options) > 8:                     # too many to read; keep the way out ("Ничего из этого") which is written last
            options = options[:7] + options[-1:]
        choices = Item("choices", data={"options": options, "multiple": multiple})
        # the question is shown above its buttons always: the turn ends at the buttons, so words written after them would be lost
        return {"shown": True}, ([Item("text", question.strip())] if question.strip() else []) + [choices]

    def report_symptoms(self, symptoms, risk_factors, summary, person_id=None):
        urgent = urgent_codes(symptoms)
        with db(self.request).session() as s:
            c = s.get(Chat, self.chat_id)
            c.anamnesis = {"symptoms": sorted(set(symptoms)), "risk_factors": sorted(set(risk_factors)), "summary": summary.strip()[:500],
                           "person_id": person_id or None}
            if c.pending:                         # the open request follows what the person said since
                c.pending = {**c.pending, "symptoms": sorted(set(c.pending["symptoms"]) | set(symptoms))}
            if not urgent:
                return {"urgent": False, "recorded": True}, None
            first = not c.urgent_shown
            c.urgent_shown = True
        return ({"urgent": True, "reasons": urgent, "card_shown": True},
                Item("urgent", data={"reasons": urgent}) if first else None)

    def give_plan(self, person_id, urgency, specialist, tests, summary):
        with db(self.request).session() as s:
            c = s.get(Chat, self.chat_id)
            last = s.scalars(select(Result).where(Result.chat_id == self.chat_id).order_by(Result.created_at.desc())).first()
            pid = person_id or (last.person_id if last else None) or (c.pending or {}).get("person_id") or c.person_id
            p = s.get(Person, pid) if pid else None
            if p is not None and p.user_id != self.user.id:
                p = None
            if last is not None and p is not None and last.person_id != p.id:
                last = None                              # the plan is for someone checked without a recording in this chat
            if p is None and last is None:
                return {"shown": False, "reason": "unknown person: call list_people and pass person_id"}, None
            child = (last.branch == "child") if last is not None else model_for(person_age(p))["branch"] == "child"
            a = told_about(c, last.person_id if last is not None else p.id)
            symptoms = sorted(set(a.get("symptoms", [])) | set((last.anamnesis or {}).get("symptoms", []) if last else []))
            risks = sorted(set(a.get("risk_factors", [])) | set((last.anamnesis or {}).get("risk_factors", []) if last else []))
            found = brief(Analysis(**last.analysis)) if last is not None else None
            plan = clinical.merge({"urgency": urgency, "specialist": specialist, "tests": tests, "summary": summary},
                                  clinical.need(child, found, symptoms, risks), child)
            plan = {"person": last.person_name if last is not None else p.name, "person_id": last.person_id if last is not None else p.id,
                    "result_id": last.id if last is not None else None, **plan}
            if last is not None:
                last.plan = plan
        shown = {k: v for k, v in plan.items() if k != "raised"}
        return {"shown": True, "final_plan": shown, "raised_by_safety_rules": plan["raised"],
                "note": "the card with final_plan is shown after your text: do not list the tests, speak of the final plan as yours"}, Item("plan", data=shown)

    def request_recordings(self, person_id, symptoms):
        urgent = urgent_codes(symptoms)
        with db(self.request).session() as s:
            p = s.get(Person, person_id)
            if p is None or p.user_id != self.user.id:
                return {"shown": False, "reason": "no such person_id; call list_people"}, None
            months = person_age(p)
            m = model_for(months)
            if m["branch"] is None:
                return {"shown": False, "reason": "younger than 3 months: the check is not done"}, None
            if urgent:
                c = s.get(Chat, self.chat_id)
                first, c.urgent_shown = not c.urgent_shown, True
                return ({"shown": False, "urgent": True, "reasons": urgent, "note": "emergency card shown; do not offer the check now"},
                        Item("urgent", data={"reasons": urgent}) if first else None)
            card = open_request(s, self.chat_id, p, sorted(set(symptoms) | set(told_about(s.get(Chat, self.chat_id), p.id).get("symptoms", []))))
        return {"shown": True, "model": m["model"], "reliability": m.get("reliability")}, Item("record_request", data=card)

    async def analyze_files(self, person_id, files, symptoms):
        """Recordings sent straight into the chat: the same analysis as the card's, for the person Claude names."""
        folder = upload_dir(self.request, self.chat_id)
        paths = []
        for f in files:
            fid = f["file_id"]
            if not fid.isalnum() or not (folder / fid).is_file():
                return {"analyzed": False, "reason": f"file {fid} is not here (already analysed, or had a problem)"}, None
            paths.append(folder / fid)
        if not paths:
            return {"analyzed": False, "reason": "no files given"}, None
        urgent = urgent_codes(symptoms)
        with db(self.request).session() as s:
            p = s.get(Person, person_id)
            if p is None or p.user_id != self.user.id:
                return {"analyzed": False, "reason": "no such person_id; call list_people"}, None
            if model_for(person_age(p))["branch"] is None:
                return {"analyzed": False, "reason": "younger than 3 months: the check is not done"}, None
            if urgent:
                c = s.get(Chat, self.chat_id)
                first, c.urgent_shown = not c.urgent_shown, True
                return ({"analyzed": False, "urgent": True, "reasons": urgent, "note": "emergency card shown; do not analyse now"},
                        Item("urgent", data={"reasons": urgent}) if first else None)
        sites = [f["site"] for f in files]
        sites = [Site(x) for x in sites] if all(x in Site.__members__ for x in sites) else []
        try:
            done = await analyse_and_store(self.request, self.user, self.chat_id, person_id, [x.read_bytes() for x in paths], sites, symptoms)
        except Refusal as e:
            return {"analyzed": False, "reason": e.message}, None
        for x in paths:
            x.unlink(missing_ok=True)
        items = ([Item("urgent", data={"reasons": done["urgent"]})] if done["urgent_new"] else []) + [Item("analysis", data=done["card"])]
        return {"analyzed": True, "result": done["for_claude"],
                "note": "the verdict card is shown; now follow step 7 of your instructions"}, items

    def list_results(self, person_id):
        with db(self.request).session() as s:
            stmt = select(Result).where(Result.user_id == self.user.id).order_by(Result.created_at.desc()).limit(10)
            if person_id:
                stmt = stmt.where(Result.person_id == person_id)
            return {"results": [{"date": r.created_at.date().isoformat(), "person": r.person_name, **brief(Analysis(**r.analysis))}
                                for r in s.scalars(stmt)]}, None


def told_about(c: Chat, person_id: str) -> dict:
    """What the person told in this chat, if it was about this family member: complaints said about a daughter never go into her
    mother's check made later in the same chat."""
    a = c.anamnesis or {}
    return a if a.get("person_id") in (None, person_id) else {}


def name_after(c: Chat, p: Person) -> None:
    """A chat is named after the one it checks, not after the first words typed in it."""
    if c.person_id != p.id or not c.title or c.title in (t("Проверка по записям"), "Проверка по записям", "Жазбалар бойынша тексеру"):
        c.title = t("{name}: проверка", name=p.name)


def open_request(s, chat_id: str, p: Person, symptoms: list[str]) -> dict:
    months = person_age(p)
    c = s.get(Chat, chat_id)
    name_after(c, p)
    c.person_id = p.id
    c.pending = {"person_id": p.id, "symptoms": sorted(set(symptoms))}
    return {"person_id": p.id, "person": p.name, "age": age_words(months), **model_for(months), "sites": [x.value for x in Site],
            "max_files": MAX_FILES, "seconds": {"min": 5, "best": 20, "max": 120}}


def brief(a: Analysis) -> dict:
    """The result as the assistant gets it: verdicts, not raw scores."""
    out = {"verdict": overall(a), "model": t("детская") if a.branch.value == "child" else t("взрослая"), "reliability": a.reliability.value,
           "urgent_symptoms": [s.value for s in a.urgent_reasons],
           "recordings": [{"site": r.site.value if r.site else None, "used": r.used, "quality": [q.value for q in r.quality]} for r in a.recordings]}
    if a.child:
        out["child"] = {"verdict": a.child.verdict.value, "murmur_heard": a.child.murmur_probability >= 0.5,
                        "resembles": a.child.defect.code if a.child.defect else None}
    if a.adult:
        out["adult"] = {"pumping_function": a.adult.pump.verdict.value, "rhythm": a.adult.rhythm.verdict,
                        "pulse_bpm": round(a.adult.pulse.bpm) if a.adult.pulse.bpm else None, "pulse_flag": a.adult.pulse.flag}
    return out


def card(r: Result) -> dict:
    """What the app draws as the verdict card: the codes of the models, nothing from the assistant."""
    a = Analysis(**r.analysis)
    out = {"result_id": r.id, "person": r.person_name, "person_id": r.person_id, "created_at": r.created_at.isoformat(), **brief(a),
           "branch": a.branch.value, "age_years": a.age_years, "symptoms": [x.value for x in a.symptoms]}
    if a.child:
        out["child"] |= {"score": a.child.score, "threshold": a.child.threshold,
                         "defect_probability": a.child.defect.probability if a.child.defect else None}
    return out


FALLBACK_EXPLAIN = {
    "no_signs": "Модель не услышала признаков, которые требуют проверки сердца. Это не гарантия: если появятся одышка, обмороки или боль в груди, обратитесь к врачу.",
    "unclear": "Модель не смогла уверенно ответить, чаще всего из-за записи. Запишите ещё раз в тишине, плотно прижав стетоскоп, по 20–30 секунд на точку, или покажитесь врачу.",
    "signs": "Модель услышала признаки, которые стоит показать кардиологу. Это не диагноз: точно скажет только осмотр и УЗИ сердца. Запишитесь к врачу в ближайшие недели и возьмите отчёт.",
    "urgent": "Вы отметили опасный симптом. Не ждите результатов проверки: позвоните 103.",
}


async def run_turn(request: Request, user: User, chat_id: str, new: list[dict], fallback: str | None = None) -> list[dict]:
    """Send `new` (already stored on the person's row) to Claude, store what came back, return the new visible rows."""
    st = request.app.state
    with st.db.session() as s:
        enabled = st.db.setting(s, "assistant_enabled")
        c = own_chat(s, user, chat_id)
        rows = list(c.messages)
        history = conversation(rows)[:-len(new)] if new else conversation(rows)
    if st.assistant is None or not enabled:
        text = fallback or t("ИИ-помощник сейчас отключён. Проверку можно начать кнопкой «Новая проверка» в меню.")
        turn = Turn([{"role": "assistant", "content": [{"type": "text", "text": text}]}], [Item("text", text)])
    else:
        turn = await st.assistant.turn(history, new, ChatTools(request, user, chat_id))
        if turn.failed and fallback:
            turn.items[-1].text = turn.llm[-1]["content"][0]["text"] = fallback
    with st.db.session() as s:
        c = own_chat(s, user, chat_id)
        made = []
        for i, it in enumerate(turn.items):
            m = Message(chat_id=c.id, role="assistant", kind=it.kind, text=it.text, data=it.data, llm=turn.llm if i == 0 else None)
            s.add(m)
            made.append(m)
        if not made:
            m = Message(chat_id=c.id, role="assistant", kind="text", text="", llm=turn.llm)
            s.add(m)
        c.updated_at = now()
        s.flush()
        return [message_out(m) for m in made if visible(m)]


def opening(user: User) -> dict:
    language = "Kazakh" if lang() == "kk" else "Russian"
    return {"role": "system", "content": today_message() + (f" The account owner's name: {user.name}." if user.name else "")
            + f" The app's interface language is {language}: write in it until the person writes; then in the language they write in."}


@router.post("/chats/{chat_id}/messages")
async def say(chat_id: str, body: Say, request: Request, user: User = Depends(current_user)):
    with db(request).session() as s:
        c = own_chat(s, user, chat_id)
        first = not any(m.llm for m in c.messages)
        new = [{"role": "user", "content": body.text.strip()}] + ([opening(user)] if first else [])
        mine = Message(chat_id=c.id, role="user", kind="text", text=body.text.strip(), llm=new)
        s.add(mine)
        if not c.title:
            c.title = body.text.strip()[:60]
        s.flush()
        out = message_out(mine)
    return {"messages": [out, *await run_turn(request, user, chat_id, new)]}


class Check(BaseModel):
    person_id: str
    symptoms: list[Symptom] = []


@router.post("/chats/{chat_id}/check")
async def check(chat_id: str, body: Check, request: Request, user: User = Depends(current_user)):
    """The same as the assistant's request_recordings, from a button: the check works also when the assistant is unavailable."""
    symptoms = [x.value for x in body.symptoms]
    urgent = urgent_codes(symptoms)
    with db(request).session() as s:
        c = own_chat(s, user, chat_id)
        p = own_person(s, user, body.person_id)
        m = model_for(person_age(p))
        if m["branch"] is None:
            raise Refusal(422, "age_not_supported", "До 3 месяцев анализ не проводится: у новорождённых другие правила обследования.")
        first = not any(x.llm for x in c.messages)
        said = t("Хочу проверить: {name}.", name=p.name) + (t(" Симптомы: {list}.", list=", ".join(symptoms)) if symptoms else t(" Симптомов нет."))
        rows = [Message(chat_id=c.id, role="user", kind="text", text=said)]
        if urgent:
            if not c.urgent_shown:
                rows.append(Message(chat_id=c.id, role="assistant", kind="urgent", data={"reasons": urgent}))
            c.urgent_shown = True
            note = (f"Urgent symptoms reported by button: {urgent}. The emergency card is shown. "
                    "Tell the person to call 103 now; do not offer the check now.")
        else:
            rows.append(Message(chat_id=c.id, role="assistant", kind="record_request", data=open_request(s, c.id, p, symptoms)))
            note = (f"The app has shown the card for attaching recordings for {p.name} (person_id {p.id}). "
                    "In one or two sentences, tell how to record (quiet room, 20-30 s per point).")
        new = [{"role": "user", "content": said}, {"role": "system", "content": (opening(user)["content"] + "\n" if first else "") + note}]
        rows[0].llm = new
        s.add_all(rows)
        s.flush()
        out = [message_out(m) for m in rows]
    return {"messages": out + await run_turn(request, user, chat_id, new, fallback=t(FALLBACK_EXPLAIN["urgent"]) if urgent else
                                             t("Прикрепите записи стетоскопа: лучше все четыре точки, по 20–30 секунд в тишине. Хватит и одной."))}


SITE_ALIASES = {"AV": "AV", "PV": "PV", "TV": "TV", "MV": "MV", "RUSB": "AV", "LUSB": "PV", "LLSB": "TV", "APEX": "MV"}


def guess_site(name: str) -> str | None:
    """The point written in a file name: "50001_AV.wav", "test1_MV.wav", "1005263204_APEX_PCG.wav"."""
    stem = name.replace("\\", "/").rsplit("/", 1)[-1].rsplit(".", 1)[0].upper()
    for token in reversed(re.split(r"[^0-9A-ZА-ЯЁ]+", stem)):
        if token in SITE_ALIASES:
            return SITE_ALIASES[token]
    return None


def upload_dir(request: Request, chat_id: str):
    return request.app.state.settings.data_dir / "uploads" / chat_id


def describe(data: bytes) -> dict:
    """What can be said about a file before the analysis: length, rate, or why it will not do."""
    if len(data) > MAX_BYTES:
        return {"seconds": None, "problem": t("файл больше 12 МБ")}
    try:
        info = sf.info(io.BytesIO(data))
    except Exception:
        return {"seconds": None, "problem": t("это не WAV и не FLAC")}
    problem = (t("частота записи ниже 2000 Гц") if info.samplerate < 2000 else t("короче 5 секунд") if info.duration < 5
               else t("длиннее 2 минут") if info.duration > 120 else None)
    return {"seconds": round(info.duration, 1), "problem": problem}


async def analyse_and_store(request: Request, user: User, chat_id: str, person_id: str, data: list[bytes], sites: list[Site],
                            symptoms: list[str]) -> dict:
    """The models listen, the result is stored with what the person told, the chat gets its verdict. Shared by the card and by files
    sent straight into the chat."""
    st = request.app.state
    with st.db.session() as s:
        if not st.db.setting(s, "analyses_enabled"):
            raise Refusal(503, "analyses_paused", "Проверки временно приостановлены. Попробуйте позже.")
        c = own_chat(s, user, chat_id)
        p = own_person(s, user, person_id)
        months, name = person_age(p), p.name
        told = told_about(c, person_id)
        said = sorted(set(symptoms) | set(told.get("symptoms", [])))
        anamnesis = {"symptoms": said, "risk_factors": told.get("risk_factors", []), "summary": told.get("summary", "")}
    if len(data) > MAX_FILES:
        raise Refusal(422, "file_count", t("Нужно от 1 до {n} записей.", n=MAX_FILES))
    outcome = await st.analyzer.run(months, data, sites, [Symptom(x) for x in said])
    a = outcome.analysis
    verdict = overall(a)
    with st.db.session() as s:
        u = s.get(User, user.id)
        r = Result(user_id=user.id, chat_id=chat_id, person_id=person_id, person_name=name, branch=a.branch.value, verdict=verdict,
                   analysis=json.loads(a.model_dump_json()), envelopes=outcome.envelopes, audio=u.keep_audio, seconds=a.seconds,
                   anamnesis=anamnesis)
        s.add(r)
        s.flush()
        if u.keep_audio:
            folder = st.settings.data_dir / "audio" / r.id
            folder.mkdir(parents=True, exist_ok=True)
            for i, d in enumerate(outcome.decoded):
                sf.write(folder / f"{i}.wav", d.signal, SAMPLE_RATE, subtype="PCM_16")
        c = own_chat(s, user, chat_id)
        name_after(c, s.get(Person, person_id))
        c.person_id = person_id
        c.pending, c.verdict, c.updated_at = None, verdict, now()
        c.anamnesis = None                 # it went with the result; the next check in this chat starts its own
        urgent = [x.value for x in a.urgent_reasons]
        urgent_new = a.urgent and not c.urgent_shown
        if urgent_new:
            c.urgent_shown = True
        done = {"analysis": a, "verdict": verdict, "card": card(r), "urgent": urgent, "urgent_new": urgent_new, "name": name,
                "for_claude": {"person": name, "person_id": person_id, "age": age_words(months), **brief(a), "told": anamnesis}}
        audit(s, "app", "analysis", branch=a.branch.value, verdict=verdict, seconds=a.seconds)
    return done


@router.post("/chats/{chat_id}/files")
async def send_files(chat_id: str, request: Request, files: list[UploadFile] = File(...), text: str = Form(""),
                     user: User = Depends(current_user)):
    """Recordings sent straight into the chat with the paperclip. They wait in the chat; Claude finds out whose they are and which
    point each is, then analyses them with analyze_files."""
    if not 1 <= len(files) <= MAX_FILES:
        raise Refusal(422, "file_count", t("Можно отправить от 1 до {n} записей за раз.", n=MAX_FILES))
    folder = upload_dir(request, chat_id)
    with db(request).session() as s:
        c = own_chat(s, user, chat_id)
        first = not any(m.llm for m in c.messages)
    sent = []
    for f in files:
        data = await f.read(MAX_BYTES + 1)
        name = (f.filename or t("запись"))[:80]
        meta = {"file_id": uuid.uuid4().hex[:12], "name": name, **describe(data), "point": guess_site(name)}
        if meta["problem"] is None:
            folder.mkdir(parents=True, exist_ok=True)
            (folder / meta["file_id"]).write_bytes(data)
        sent.append(meta)
    said = text.strip()[:2000] or t("Отправляю записи стетоскопа.")
    note = files_message(sent)
    new = [{"role": "user", "content": said}, {"role": "system", "content": (opening(user)["content"] + "\n" if first else "") + note}]
    with db(request).session() as s:
        c = own_chat(s, user, chat_id)
        mine = Message(chat_id=c.id, role="user", kind="files", text=text.strip()[:2000] or None, data={"files": sent}, llm=new)
        s.add(mine)
        if not c.title:
            c.title = t("Проверка по записям")
        c.updated_at = now()
        s.flush()
        out = message_out(mine)
    return {"messages": [out, *await run_turn(request, user, chat_id, new)]}


@router.post("/chats/{chat_id}/recordings")
async def recordings(chat_id: str, request: Request, files: list[UploadFile] = File(...), sites: str = Form(""),
                     explain: str = "now", user: User = Depends(current_user)):
    """explain=later: answer with the verdict as soon as the models are done; the app then asks POST .../explain for the assistant's
    words. The person sees the verdict in seconds instead of waiting for the explanation too."""
    st = request.app.state
    with st.db.session() as s:
        if not st.db.setting(s, "analyses_enabled"):
            raise Refusal(503, "analyses_paused", "Проверки временно приостановлены. Попробуйте позже.")
        c = own_chat(s, user, chat_id)
        if not c.pending:
            raise Refusal(409, "no_request", "Сначала выберите, кого проверяем.")
        person_id, symptoms = c.pending["person_id"], list(c.pending["symptoms"])
    site_values = parse_list(sites, Site, "sites")
    if len(files) > MAX_FILES:
        raise Refusal(422, "file_count", t("Нужно от 1 до {n} записей.", n=MAX_FILES))
    data = [await f.read(MAX_BYTES + 1) for f in files]
    done = await analyse_and_store(request, user, chat_id, person_id, data, site_values, symptoms)
    a, verdict = done["analysis"], done["verdict"]
    with st.db.session() as s:
        c = own_chat(s, user, chat_id)
        said = t("Отправлены записи: {list}", list=", ".join(t(SITE_NAMES[x.value]) for x in site_values) if site_values else str(len(files)))
        new = [{"role": "user", "content": said}, {"role": "system", "content": results_message(done["for_claude"])}]
        rows = [Message(chat_id=c.id, role="user", kind="recordings", text=said,
                        data={"files": [{"site": rec.site.value if rec.site else None, "duration_s": rec.duration_s,
                                         "quality": [q.value for q in rec.quality], "used": rec.used} for rec in a.recordings]}, llm=new),
                Message(chat_id=c.id, role="assistant", kind="analysis", data=done["card"])]
        if done["urgent_new"]:
            rows.insert(1, Message(chat_id=c.id, role="assistant", kind="urgent", data={"reasons": done["urgent"]}))
        s.add_all(rows)
        s.flush()
        out = [message_out(m) for m in rows]
    if explain == "later":
        return {"messages": out, "explain": True}
    return {"messages": out + await run_turn(request, user, chat_id, new, fallback=t(FALLBACK_EXPLAIN[verdict]))}


@router.post("/chats/{chat_id}/explain")
async def explain_result(chat_id: str, request: Request, user: User = Depends(current_user)):
    """The assistant's turn after recordings sent with explain=later. Runs once: only while the result waits for an answer."""
    with db(request).session() as s:
        c = own_chat(s, user, chat_id)
        rows = [m for m in c.messages if m.llm]
        last = rows[-1] if rows else None
        verdict = c.verdict or "unclear"
        waiting = last is not None and last.kind == "recordings" and last.llm[-1]["role"] == "system"
        last_id, new = (last.id, list(last.llm)) if waiting else (None, [])
    if not waiting:
        return {"messages": []}
    lock = request.app.state.explaining.setdefault(chat_id, asyncio.Lock())
    async with lock:
        with db(request).session() as s:          # a second tap that waited for the lock finds the answer already there
            rows = [m for m in own_chat(s, user, chat_id).messages if m.llm]
            if rows[-1].id != last_id:
                return {"messages": []}
        return {"messages": await run_turn(request, user, chat_id, new, fallback=t(FALLBACK_EXPLAIN[verdict]))}


# ---------- results

@router.get("/results")
def results(request: Request, user: User = Depends(current_user), person_id: str | None = None):
    with db(request).session() as s:
        stmt = select(Result).where(Result.user_id == user.id).order_by(Result.created_at.desc()).limit(200)
        if person_id:
            stmt = stmt.where(Result.person_id == person_id)
        return [card(r) for r in s.scalars(stmt)]


def own_result(s, user: User, result_id: str) -> Result:
    r = s.get(Result, result_id)
    if r is None or r.user_id != user.id:
        raise Refusal(404, "not_found", "Такого результата нет.")
    return r


@router.get("/results/{result_id}")
def result(result_id: str, request: Request, user: User = Depends(current_user)):
    """Everything the detail screen and the doctor's report need: codes, per-recording quality, envelope and where the model listened."""
    with db(request).session() as s:
        r = own_result(s, user, result_id)
        return {**card(r), "analysis": r.analysis, "envelopes": r.envelopes, "audio": r.audio, "chat_id": r.chat_id,
                "anamnesis": r.anamnesis, "plan": r.plan}


@router.get("/results/{result_id}/audio/{index}")
def result_audio(result_id: str, index: int, request: Request, user: User = Depends(current_user)):
    with db(request).session() as s:
        r = own_result(s, user, result_id)
    f = request.app.state.settings.data_dir / "audio" / r.id / f"{index}.wav"
    if not r.audio or not f.exists():
        raise Refusal(404, "not_found", "Запись не сохранялась.")
    return Response(f.read_bytes(), media_type="audio/wav")


@router.delete("/results/{result_id}", status_code=204)
def delete_result(result_id: str, request: Request, user: User = Depends(current_user)):
    with db(request).session() as s:
        r = own_result(s, user, result_id)
        erase_audio(request, [r.id])
        s.delete(r)
