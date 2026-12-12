"""What happened in the latest chats, step by step: what the person sent, what Claude did (tools, inputs, what the server answered), what
the models heard, what the person was shown. For watching a test from the server's side.

    python server/tools/trace.py              # the latest chat
    python server/tools/trace.py 3            # the three latest
    python server/tools/trace.py --since 10   # chats changed in the last 10 minutes
"""
import json
import sqlite3
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

DB = Path(__file__).resolve().parents[2] / "data" / "auscult.db"


def short(value, n=400) -> str:
    s = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)
    return s if len(s) <= n else s[:n] + "…"


def llm_steps(llm: list) -> list[str]:
    out = []
    for m in llm or []:
        content = m.get("content")
        if m["role"] == "system":
            out.append(f"      [system → Claude] {short(content, 300)}")
            continue
        if isinstance(content, str):
            continue                                    # the person's words are shown as the message itself
        for b in content:
            kind = b.get("type")
            if kind == "tool_use":
                out.append(f"      [Claude → {b['name']}] {short(b.get('input'), 500)}")
            elif kind == "tool_result":
                out.append(f"      [server → Claude] {short(b.get('content'), 500)}")
            elif kind == "text" and m["role"] == "assistant" and b.get("text", "").strip():
                out.append(f"      [Claude says] {short(b['text'], 300)}")
    return out


def show(con, chat_id: str) -> None:
    title, updated, person = con.execute("select title, updated_at, person_id from chats where id=?", (chat_id,)).fetchone()
    print(f"\n=== {title or 'Новая проверка'} · {updated} · chat {chat_id[:8]}")
    for role, kind, text, data, llm, at in con.execute(
            "select role, kind, text, data, llm, created_at from messages where chat_id=? order by id", (chat_id,)):
        data = json.loads(data) if data else None
        stamp = str(at)[11:19]
        if role == "user":
            extra = f" {short([(f['name'], f.get('point'), f.get('problem')) for f in data['files']])}" if kind == "files" and data else ""
            print(f"{stamp} 👤 {kind}: {text or ''}{extra}")
        elif kind == "text":
            print(f"{stamp} 🤖 {short(text or '', 600)}")
        elif kind == "choices":
            print(f"{stamp} 🔘 {' | '.join(data['options'])}{' (несколько)' if data['multiple'] else ''}")
        elif kind == "analysis":
            print(f"{stamp} 🩺 вердикт {data['verdict']} · {data['person']} · {data['model']} · child={data.get('child')} adult={data.get('adult')}")
        elif kind == "plan":
            print(f"{stamp} 📋 план {data['urgency']} · {data['specialist']} · {[t['code'] for t in data['tests']]} · {data.get('summary', '')}")
        else:
            print(f"{stamp} · {kind}: {short(data, 200)}")
        for line in llm_steps(json.loads(llm) if llm else []):
            print(line)
    for rid, verdict, analysis, plan, anamnesis, seconds in con.execute(
            "select id, verdict, analysis, plan, anamnesis, seconds from results where chat_id=? order by created_at", (chat_id,)):
        a = json.loads(analysis)
        print(f"   ▶ модели (result {rid[:8]}, {seconds:.1f} с): {a['branch']}, возраст {a['age_years']}, надёжность {a['reliability']}")
        for r in a["recordings"]:
            print(f"       запись {r.get('site')}: {r['duration_s']:.1f} с, {r['sample_rate']} Гц, качество {r['quality']}, used={r['used']}")
        if a.get("child"):
            print(f"       дети: {short(a['child'], 300)}")
        if a.get("adult"):
            print(f"       взрослые: {short(a['adult'], 300)}")
        if anamnesis:
            print(f"       жалобы: {anamnesis}")


def main() -> None:
    con = sqlite3.connect(DB)
    args = sys.argv[1:]
    if args[:1] == ["--since"]:
        since = (datetime.now(timezone.utc) - timedelta(minutes=int(args[1]))).strftime("%Y-%m-%d %H:%M:%S")
        ids = [r[0] for r in con.execute("select id from chats where updated_at >= ? order by updated_at", (since,))]
    else:
        n = int(args[0]) if args else 1
        ids = [r[0] for r in con.execute("select id from chats order by updated_at desc limit ?", (n,))][::-1]
    for chat_id in ids:
        show(con, chat_id)


if __name__ == "__main__":
    main()
