"""What the app uses after login: the account, the family, chats with the assistant, recordings, results."""
import asyncio
import json
import re
import shutil
import uuid
from datetime import date, timedelta

import soundfile as sf
from fastapi import APIRouter, Depends, File, Form, Request, UploadFile
from fastapi.responses import Response
from pydantic import BaseModel, Field
from sqlalchemy import func, select

from cardio.config import SAMPLE_RATE
from cardio.quality import judge as judge_clarity

from .analysis import MAX_BYTES, MAX_FILES, Refusal, overall, parse_list
from . import clinical
from .audio import AudioError, decode, problem as file_problem
from .i18n import lang, speaking, t
from .assistant import Item, Turn, files_message, results_message, today_message, urgent_codes
from .questions import build as build_question
from .auth import current_user, db, user_out
from .db import Chat, Message, Person, Result, User, audit, now
from .people import RELATIONS, age_words, model_for, person_age, public, validate
from .schemas import Analysis, Quality, Site, Symptom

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
            repeated = last is not None and earlier_unclear(s, self.user.id, last.person_id, last.created_at, exclude=last.id)
            plan = clinical.merge({"urgency": urgency, "specialist": specialist, "tests": tests, "summary": summary},
                                  clinical.need(child, found, symptoms, risks, repeated_unclear=repeated), child)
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

    def ask(self, topic, person_id, language):
        """A fixed question (questions.py) for the age of the one checked, in the conversation's language."""
        months = None
        with db(self.request).session() as s:
            c = s.get(Chat, self.chat_id)
            pid = person_id or (c.pending or {}).get("person_id") or c.person_id
            p = s.get(Person, pid) if pid else None
            if p is not None and p.user_id == self.user.id:
                months = person_age(p)
        question, labels, multiple, means = build_question(topic, months, language)
        return ({"shown": True, "options": means, "note": "the buttons are under the question; map the answer to these codes"},
                [Item("text", question), Item("choices", data={"options": labels, "multiple": multiple})])

    async def analyze_files(self, person_id, file_ids, symptoms):
        """Recordings sent straight into the chat: the same analysis as the card's, for the person named after the files came."""
        with db(self.request).session() as s:
            c = s.get(Chat, self.chat_id)
            if not answered_since_files(c):
                return {"analyzed": False, "reason": "ask whose recordings these are first; analyse after the person answers"}, None
            waiting = {f["file_id"]: f for f in waiting_files(self.request, c)}
        chosen = [waiting[x] for x in dict.fromkeys(file_ids) if x in waiting]
        if not chosen:
            return {"analyzed": False, "reason": "none of these files is waiting (already analysed, or had a problem)",
                    "waiting": list(waiting)}, None
        folder = upload_dir(self.request, self.chat_id)
        paths = [folder / f["file_id"] for f in chosen]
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
        try:
            done = await analyse_and_store(self.request, self.user, self.chat_id, person_id, [x.read_bytes() for x in paths],
                                           points(chosen), symptoms)
        except Refusal as e:
            return {"analyzed": False, "reason": e.message}, None
        for x in paths:
            x.unlink(missing_ok=True)
        items = ([Item("urgent", data={"reasons": done["urgent"]})] if done["urgent_new"] else []) + [Item("analysis", data=done["card"])]
        return {"analyzed": True, "result": done["for_claude"],
                "note": "the verdict card is shown. Now, before any question, say in 1-2 sentences what the sound showed; then go on "
                        "as in step 7 (complaints with ask if not asked yet, then the plan)"}, items

    def list_results(self, person_id):
        with db(self.request).session() as s:
            stmt = select(Result).where(Result.user_id == self.user.id).order_by(Result.created_at.desc()).limit(10)
            if person_id:
                stmt = stmt.where(Result.person_id == person_id)
            return {"results": [{"date": r.created_at.date().isoformat(), "person": r.person_name, **brief(Analysis(**r.analysis))}
                                for r in s.scalars(stmt)]}, None


KAZAKH_LETTERS = set("әғқңөұүһі")


def chat_language(c: Chat) -> str:
    """The language of the conversation, for words the server writes into it: the one the person last wrote in, else the interface's."""
    for m in reversed(c.messages):
        if m.role == "user" and m.kind == "text" and m.text:
            low = m.text.lower()
            if KAZAKH_LETTERS & set(low):
                return "kk"
            if re.search("[а-яё]", low):
                return "ru"
    return lang()


def waiting_files(request: Request, c: Chat) -> list[dict]:
    """Files sent with the paperclip that wait for their analysis, oldest first: the checked ones still on disk."""
    folder = upload_dir(request, c.id)
    return [f for m in c.messages if m.kind == "files" for f in (m.data or {}).get("files", [])
            if f.get("problem") is None and str(f.get("file_id", "")).isalnum() and (folder / f["file_id"]).is_file()]


def answered_since_files(c: Chat) -> bool:
    """The person has said something after the last files arrived: who they are about is theirs to say, not the assistant's guess."""
    kinds = [m.kind for m in c.messages if m.role == "user"]
    return "files" not in kinds or kinds[::-1].index("files") > 0


def points(files: list[dict]) -> list[Site | None]:
    """The points written in the file names, one per file (None where a name does not say, or repeats a point); [] if none is known."""
    seen, out = set(), []
    for f in files:
        p = f.get("point")
        out.append(Site(p) if p and p not in seen else None)
        if p:
            seen.add(p)
    return out if any(out) else []


def whose_question(people: list[Person], current: str | None, language: str) -> tuple[str, list[str], dict]:
    """"Чьи это записи?" with the family as buttons (the chat's person first) and "Другой человек"; label -> person id or "other"."""
    with speaking(language):
        labels, mapping = [], {}
        for p in sorted(people, key=lambda x: x.id != current)[:7]:
            label = f"{p.name}, {age_words(person_age(p))}"
            if label not in mapping:
                labels.append(label)
                mapping[label] = p.id
        other = t("Другой человек")
        labels.append(other)
        mapping[other] = "other"
        return t("Чьи это записи?"), labels, mapping


def answer_whose(mapping: dict, text: str) -> str | None:
    """A tap on a button, or the name typed as it is: the person id, "other", or None (words for the assistant to understand)."""
    said = text.strip().casefold()
    for label, target in mapping.items():
        if said == label.casefold() or (target != "other" and said == label.rsplit(",", 1)[0].strip().casefold()):
            return target
    return None


def earlier_unclear(s, user_id: str, person_id: str | None, before, exclude: str | None = None) -> bool:
    """This person had an unclear answer within clinical.REPEAT_DAYS before `before`: a second one goes to the doctor."""
    if not person_id:
        return False
    stmt = select(Result.id).where(Result.user_id == user_id, Result.person_id == person_id, Result.verdict == "unclear",
                                   Result.created_at >= before - timedelta(days=clinical.REPEAT_DAYS), Result.created_at <= before)
    if exclude:
        stmt = stmt.where(Result.id != exclude)
    return s.scalars(stmt.limit(1)).first() is not None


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
    if a.recording_quality:
        # how clean the recordings are (cardio.quality): an unclear answer from noise asks for a better recording of these points
        out["recording_quality"] = a.recording_quality
        out["noisy_points"] = [r.site.value if r.site else f"#{i + 1}" for i, r in enumerate(a.recordings)
                               if r.used and judge_clarity(r.clarity) == "poor"]
    if a.child:
        out["child"] = {"verdict": a.child.verdict.value, "murmur_heard": a.child.murmur_probability >= 0.5,
                        "resembles": a.child.defect.code if a.child.defect else None}
        h = a.heard or {}
        if h.get("pulse_bpm"):
            out["child"]["pulse_bpm"] = round(h["pulse_bpm"])
        loud = h.get("murmur_loud_probability")
        if a.child.murmur_probability >= 0.5 and loud is not None:
            out["child"]["murmur_loudness"] = "loud (Levine III/VI or more)" if loud >= 0.5 else "soft (Levine I-II/VI)"
    if a.adult:
        out["adult"] = {"pumping_function": a.adult.pump.verdict.value, "rhythm": a.adult.rhythm.verdict,
                        "pulse_bpm": round(a.adult.pulse.bpm) if a.adult.pulse.bpm else None, "pulse_flag": a.adult.pulse.flag}
        if a.adult.pump.reason:
            out["adult"]["pumping_function_not_judged_because"] = a.adult.pump.reason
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


def fallback_explain(verdict: str, recording_quality: str | None, analysis: dict | None = None) -> str:
    """The prepared text when the assistant is not there; an unclear answer says whether the recording or the sound was the reason, and a
    clean one to an adult under 40 says what was not judged."""
    if verdict == "no_signs" and (((analysis or {}).get("adult") or {}).get("pump") or {}).get("reason") == "under_40":
        return t(FALLBACK_EXPLAIN["no_signs_young"])
    if verdict == "unclear" and recording_quality in ("good", "poor"):
        return t(FALLBACK_EXPLAIN["unclear_noisy" if recording_quality == "poor" else "unclear_clean"])
    return t(FALLBACK_EXPLAIN[verdict])


FALLBACK_EXPLAIN = {
    "no_signs": "Модель не услышала признаков, которые требуют проверки сердца. Это не гарантия: если появятся одышка, обмороки или боль в груди, обратитесь к врачу.",
    "no_signs_young": "Ритм по звуку ровный. Насосную функцию сердца в возрасте до 40 лет мы по звуку не оцениваем: модель училась на людях старше и у молодых может ошибаться. Если есть одышка, боль в груди, перебои или обмороки, покажитесь врачу и сделайте ЭКГ.",
    "unclear": "Звук оказался на границе: по нему нельзя уверенно сказать ни «есть признаки», ни «признаков нет», или запись недостаточно чистая. Запишите ещё раз в тишине, плотно прижав стетоскоп к коже, по 20–30 секунд в каждой из четырёх точек. Если снова будет «неясно» или есть жалобы, покажитесь врачу в ближайшие недели.",
    "unclear_noisy": 'Запись получилась шумной: удары сердца на ней плохо отличаются от посторонних звуков, поэтому нельзя уверенно сказать ни «есть признаки», ни «признаков нет». О сердце это ничего плохого не говорит. Запишите ещё раз: в тишине, без разговоров, стетоскоп плотно на голую кожу, не двигаясь, по 20–30 секунд в каждой из четырёх точек. Если снова будет «неясно» или есть жалобы, покажитесь врачу в ближайшие недели.',
    "unclear_clean": 'Запись чистая, но сам звук оказался на границе: по нему нельзя уверенно сказать ни «есть признаки», ни «признаков нет». Запишите ещё раз так же внимательно, по 20–30 секунд в каждой из четырёх точек. Если снова будет «неясно» или есть жалобы, покажитесь врачу в ближайшие недели.',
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
    said = body.text.strip()
    with db(request).session() as s:
        c = own_chat(s, user, chat_id)
        first = not any(m.llm for m in c.messages)
        shown = [m for m in c.messages if visible(m)]
        last = shown[-1] if shown else None
        whose = (last.data or {}).get("whose") if last is not None and last.kind == "choices" else None
        target = answer_whose(whose, said) if whose else None
        waiting = waiting_files(request, c) if target else []
    if target and target != "other" and waiting:
        return await analyse_waiting(request, user, chat_id, said, target, waiting)
    with db(request).session() as s:
        c = own_chat(s, user, chat_id)
        notes = ([opening(user)["content"]] if first else []) + (
            ["The recordings waiting in the chat are of someone not saved in the family: ask the name and the birth year (and the month "
             "for a child under three) in one message, then save_person and analyze_files."] if target == "other" else [])
        new = [{"role": "user", "content": said}] + ([{"role": "system", "content": "\n".join(notes)}] if notes else [])
        mine = Message(chat_id=c.id, role="user", kind="text", text=said, llm=new)
        s.add(mine)
        if not c.title:
            c.title = said[:60]
        s.flush()
        out = message_out(mine)
    return {"messages": [out, *await run_turn(request, user, chat_id, new)]}


async def analyse_waiting(request: Request, user: User, chat_id: str, said: str, person_id: str, waiting: list[dict]) -> dict:
    """The answer to "Чьи это записи?": the models listen at once and the verdict comes back first, as after the card; the assistant
    explains it with the next request (POST .../explain)."""
    folder = upload_dir(request, chat_id)
    try:
        done = await analyse_and_store(request, user, chat_id, person_id, [(folder / f["file_id"]).read_bytes() for f in waiting],
                                       points(waiting), [])
    except Refusal as e:
        if e.status >= 500:
            raise                  # busy or paused: nothing is stored, the same tap works again in a minute
        new = [{"role": "user", "content": said},
               {"role": "system", "content": f"The analysis of the waiting files did not run: {e.message} Tell the person plainly what to do."}]
        with db(request).session() as s:
            mine = Message(chat_id=own_chat(s, user, chat_id).id, role="user", kind="text", text=said, llm=new)
            s.add(mine)
            s.flush()
            out = message_out(mine)
        return {"messages": [out, *await run_turn(request, user, chat_id, new)]}
    for f in waiting:
        (folder / f["file_id"]).unlink(missing_ok=True)
    with db(request).session() as s:
        c = own_chat(s, user, chat_id)
        new = [{"role": "user", "content": said}, {"role": "system", "content": results_message(done["for_claude"])}]
        rows = [Message(chat_id=c.id, role="user", kind="text", text=said, llm=new)]
        if done["urgent_new"]:
            rows.append(Message(chat_id=c.id, role="assistant", kind="urgent", data={"reasons": done["urgent"]}))
        rows.append(Message(chat_id=c.id, role="assistant", kind="analysis", data=done["card"]))
        s.add_all(rows)
        s.flush()
        return {"messages": [message_out(m) for m in rows], "explain": True}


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
    """What the server can tell about a file before the analysis, the same checks the analysis makes: its length, whether it is
    lossy, or why it will not do (not a sound file, too short, silent, clipped, not a heart)."""
    if len(data) > MAX_BYTES:
        return {"seconds": None, "problem": t("файл больше 12 МБ"), "compressed": False}
    try:
        d = decode(data)
    except AudioError as e:
        return {"seconds": None, "problem": e.short, "compressed": False}
    return {"seconds": round(d.duration, 1), "problem": file_problem(d), "compressed": Quality.compressed in d.quality}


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
        repeated = earlier_unclear(s, user.id, person_id, now())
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
                "for_claude": {"person": name, "person_id": person_id, "age": age_words(months), **brief(a), "told": anamnesis,
                               "earlier_unclear_within_30_days": repeated}}
        audit(s, "app", "analysis", branch=a.branch.value, verdict=verdict, seconds=a.seconds)
    return done


@router.post("/chats/{chat_id}/files")
async def send_files(chat_id: str, request: Request, files: list[UploadFile] = File(...), text: str = Form(""),
                     user: User = Depends(current_user)):
    """Recordings sent straight into the chat with the paperclip. Each is checked at once (a sound file, long enough, a heart at all);
    then the app asks whose they are, with the family as buttons, and the answer starts the analysis (say). The points come from the
    file names when they say it: nobody is asked for them, the models do not need them. The assistant takes over only when the
    buttons cannot settle it: nobody saved in the family, or no file that can be analysed."""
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
        meta = {"file_id": uuid.uuid4().hex[:12], "name": name, **await asyncio.to_thread(describe, data), "point": guess_site(name)}
        if meta["problem"] is None:
            folder.mkdir(parents=True, exist_ok=True)
            (folder / meta["file_id"]).write_bytes(data)
        sent.append(meta)
    said = text.strip()[:2000] or t("Отправляю записи стетоскопа.")
    with db(request).session() as s:
        c = own_chat(s, user, chat_id)
        mine = Message(chat_id=c.id, role="user", kind="files", text=text.strip()[:2000] or None, data={"files": sent})
        s.add(mine)
        if not c.title:
            c.title = t("Проверка по записям")
        c.updated_at = now()
        s.flush()
        s.refresh(c)
        waiting = waiting_files(request, c)
        for old in waiting[:-MAX_FILES]:                 # at most four go into one check: the newest
            (folder / old["file_id"]).unlink(missing_ok=True)
        waiting = waiting[-MAX_FILES:]
        people = list(s.scalars(select(Person).where(Person.user_id == user.id).order_by(Person.created_at)))
        opening_note = opening(user)["content"] + "\n" if first else ""
        note = files_message(sent, waiting)
        if waiting and people:
            question, labels, mapping = whose_question(people, c.person_id, chat_language(c))
            mine.llm = [{"role": "user", "content": said},
                        {"role": "system", "content": opening_note + note + "\nThe app has asked whose recordings these are, with "
                                                      "buttons: " + " | ".join(labels) + ". The analysis starts with the answer."}]
            ask = Message(chat_id=c.id, role="assistant", kind="text", text=question,
                          llm=[{"role": "assistant", "content": [{"type": "text", "text": question}]}])
            buttons = Message(chat_id=c.id, role="assistant", kind="choices", data={"options": labels, "multiple": False, "whose": mapping})
            s.add_all([ask, buttons])
            s.flush()
            return {"messages": [message_out(mine), message_out(ask), message_out(buttons)]}
        guide = ("No file can be analysed: say why in plain words and how to record; do not ask whose they are." if not waiting else
                 "Nobody is saved in the family yet: ask whose recordings these are (the name, the birth year, and the month for a child "
                 "under three) in one message, then save_person and analyze_files.")
        new = [{"role": "user", "content": said}, {"role": "system", "content": opening_note + note + "\n" + guide}]
        mine.llm = new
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
    return {"messages": out + await run_turn(request, user, chat_id, new, fallback=fallback_explain(verdict, a.recording_quality, a.model_dump(mode="json")))}


@router.post("/chats/{chat_id}/explain")
async def explain_result(chat_id: str, request: Request, user: User = Depends(current_user)):
    """The assistant's turn after a verdict that came back first (recordings sent with explain=later, or files analysed on the answer
    to "Чьи это записи?"). Runs once: only while the result waits for an answer."""
    with db(request).session() as s:
        c = own_chat(s, user, chat_id)
        rows = [m for m in c.messages if m.llm]
        last = rows[-1] if rows else None
        verdict = c.verdict or "unclear"
        latest = s.scalars(select(Result).where(Result.chat_id == c.id).order_by(Result.created_at.desc()).limit(1)).first()
        stored = (latest.analysis or {}) if latest else {}
        waiting = last is not None and last.role == "user" and last.llm[-1]["role"] == "system"
        last_id, new = (last.id, list(last.llm)) if waiting else (None, [])
    if not waiting:
        return {"messages": []}
    lock = request.app.state.explaining.setdefault(chat_id, asyncio.Lock())
    async with lock:
        with db(request).session() as s:          # a second tap that waited for the lock finds the answer already there
            rows = [m for m in own_chat(s, user, chat_id).messages if m.llm]
            if rows[-1].id != last_id:
                return {"messages": []}
        return {"messages": await run_turn(request, user, chat_id, new, fallback=fallback_explain(verdict, stored.get("recording_quality"), stored))}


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
