"""The final version of the project in one clean folder, ready to be zipped and run on another computer.

    python release/build.py [destination] [documents]     (default C:/diplom and, beside it, docs/copyright)

Work goes on in this working copy; the destination is rebuilt from it each time (its .venv and data are kept). It gets:
  backend/ (server), ml/ (models), tynda-app/ (iPhone app), admin-panel/, whatsapp-bridge/, deploy/, models/ (trained weights),
  README.md, setup and start scripts, .env (settings, without the Claude key). The listing and the abstract for the copyright
  register go to a folder of their own beside it (they are sent separately).
Left out: the CI configuration, the interface mockup, notes for the defence, datasets, training runs, caches.
"""
import re
import shutil
import subprocess
import sys
from pathlib import Path

SRC = Path(__file__).resolve().parents[1]
DST = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("C:/diplom")
DOCS = Path(sys.argv[2]) if len(sys.argv) > 2 else DST.parent / "docs" / "copyright"   # sent on its own, outside the project
RENAME = {"server": "backend", "ios": "tynda-app", "admin": "admin-panel", "bridge": "whatsapp-bridge"}
SKIP_TOP = {".github", "release", "макет"}
SKIP_FILES = {"ml/docs/defense_qa.md", "docs/copyright/build.py"}
SKIP_DIRS = ("ml/notebooks/",)                         # the cloud notebooks stay in the working copy
KEEP = {".venv", "data"}                               # the destination's own environment and database survive a rebuild
TEXT = {".py", ".md", ".yml", ".yaml", ".toml", ".json", ".js", ".ts", ".tsx", ".swift", ".txt", ".html", ".css", ".example", ""}
PATHS = [(re.compile(r"(?<![\w/.\-])" + re.escape(a) + "/"), b + "/") for a, b in RENAME.items()]
# Wording that only makes sense in the working copy, and paths written without a slash
FIXES = {
    "backend/heartapi/app.py": [('/ "admin" / "dist"', '/ "admin-panel" / "dist"')],
    "backend/heartapi/samples.py": [("live outside the repository", "live outside the source code")],
    "backend/heartapi/settings.py": [("(the working folder, else the repository root)", "(the working folder, else the project root)")],
    "deploy/server.Dockerfile": [("Build from the repository root:", "Build from the project root:")],
    "docker-compose.yml": [("build: ./bridge", "build: ./whatsapp-bridge")],
    "ml/cardio/quality.py": [("(runs/quality, GitHub compute workflow)", "(runs/quality)"),
                             ("# on a GPU (Kaggle) the network part is almost free", "# on a GPU the network part is almost free")],
    "ml/cardio/segment.py": [("(it did on Kaggle, for ten hours)", "(it did on a cloud machine, for ten hours)")],
    "ml/cardio/segment_eval.py": [("local and Kaggle alike.", "on any computer.")],
    "tynda-app/project.yml": [("); CI can set it per build.", "); a build can set it.")],
    "deploy/README.md": [
        ("(из корня репозитория,\n   `PYTHONPATH=server;ml`)", "(из корня проекта,\n   `PYTHONPATH=backend;ml`)"),
        ("3. Сборка для iPhone: в GitHub Actions → ci → Run workflow, в поле `server_url` указать адрес ноутбука (`192.168.1.4`).\n",
         "3. Сборка для iPhone: на Mac в папке `tynda-app` выполнить `xcodegen` (по `project.yml`), открыть проект в Xcode и запустить\n"
         "   на телефоне.\n"),
        ("(папка `models/samples`, в git не попадает)", "(папка `models/samples`)"),
        ("# сервер (из папки server, с установленными ml и server)", "# сервер (из папки backend, с установленными ml и backend)"),
        ("cd bridge && npm install", "cd whatsapp-bridge && npm install"),
        ("cd admin && npm install", "cd admin-panel && npm install"),
        ("cd server && pytest -q;  cd bridge && npm test;", "cd backend && pytest -q;  cd whatsapp-bridge && npm test;")],
    "ml/docs/advanced.md": [
        ("`cardio/quality.py`; расчёт — на GitHub Actions (`.github/workflows/compute.yml`, 27 минут вместо нескольких часов на ноутбуке;\n"
         "веса зашифрованы AES-256, ключ в секрете репозитория).",
         "`cardio/quality.py`; расчёт — на облачной машине (4 ядра): 27 минут вместо нескольких часов на ноутбуке."),
        ("На машине GitHub с более новой scikit-learn", "На облачной машине с более новой scikit-learn"),
        ("(`ml/notebooks/segmentation.ipynb`, Kaggle).", "(облачная машина с GPU)."),
        ("(Kaggle, 2×T4, час обучения;", "(облачная машина с GPU, час обучения;"),
        ("`cardio/foundation.py`, `cardio/probe.py`, ноутбук `notebooks/foundation.ipynb` (Kaggle, 2×T4).",
         "`cardio/foundation.py`, `cardio/probe.py` (облачная машина с двумя GPU)."),
        ("### Результаты (Kaggle, 2×T4)", "### Результаты")],
}


def replace(path: Path, pairs) -> None:
    """Exact replacements that keep the file's own line endings."""
    s = path.read_bytes().decode("utf-8")
    nl = "\r\n" if "\r\n" in s else "\n"
    for old, new in pairs:
        old, new = old.replace("\n", nl), new.replace("\n", nl)
        if s.count(old) != 1:
            sys.exit(f"{path}: the text to change is not there once: {old[:60]!r} (update release/build.py)")
        s = s.replace(old, new)
    path.write_bytes(s.encode("utf-8"))


def clear(folder: Path) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    for p in folder.iterdir():
        if p.name in KEEP:
            continue
        shutil.rmtree(p) if p.is_dir() else p.unlink()


def main() -> None:
    clear(DST)
    tracked = subprocess.run(["git", "ls-files", "-z"], cwd=SRC, capture_output=True, check=True).stdout.decode("utf-8").split("\0")
    copied = []
    for f in filter(None, tracked):
        top, _, rest = f.partition("/")
        if top in SKIP_TOP or f in SKIP_FILES or f.startswith(SKIP_DIRS) or Path(f).name == ".gitignore":
            continue
        out = DST / (RENAME.get(top, top) + ("/" + rest if rest else ""))
        out.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(SRC / f, out)
        copied.append(out)
    for p in copied:                                   # folder names in comments and docs; the demo user's phone made neutral
        if p.suffix not in TEXT or "package-lock" in p.name or "Fonts" in p.parts:
            continue
        try:
            s = p.read_bytes().decode("utf-8")
        except UnicodeDecodeError:
            continue
        t = s
        for rx, rep in PATHS:
            t = rx.sub(rep, t)
        t = t.replace("+77011232145", "+77010000001")
        if t != s:
            p.write_bytes(t.encode("utf-8"))
    for rel, pairs in FIXES.items():
        replace(DST / rel, pairs)
    shutil.copytree(SRC / "models", DST / "models", ignore=shutil.ignore_patterns("__pycache__"))
    for p in (DST / "models").rglob("*.json"):         # where a network was trained: neutral paths (the server does not read them)
        s = p.read_text(encoding="utf-8")
        t = re.sub(r"/kaggle/temp/[^\"]*?/data\b", "data", s)
        t = re.sub(r'"/kaggle/(?:working|input)/[^"]*/([^"/]+)"', r'"runs/\1"', t)
        if t != s:
            p.write_text(t, encoding="utf-8")
    for name in ("README.md", "setup.bat", "start-server.bat", "setup.sh", "start-server.sh"):
        shutil.copy2(SRC / "release" / name, DST / name)
    if (SRC / ".env").exists():                        # the settings, without the paid Claude key and its workspace (the chat then
        lines = (SRC / ".env").read_text(encoding="utf-8").splitlines()     # answers with its prepared texts)
        cut = ("ANTHROPIC_API_KEY=", "ANTHROPIC_WORKSPACE_ID=")
        (DST / ".env").write_text("\n".join(l.split("=", 1)[0] + "=" if l.startswith(cut) else l for l in lines) + "\n", encoding="utf-8")
    if DOCS.exists() and any(DOCS.glob("*.docx")):    # never written over: the abstract may have been filled in by hand
        print(f"{DOCS}: kept as it is (delete its files to make them again)")
    else:
        subprocess.run([sys.executable, str(SRC / "docs/copyright/build.py"), str(DST), str(DOCS)], check=True)
    left = [str(p.relative_to(DST)) for p in DST.rglob("*") if p.is_file() and ".venv" not in p.parts and "data" not in p.parts[:1]
            and p.suffix in TEXT and re.search(r"(?i)github actions|\.github/|dizasta|git ls-files|kaggle|colab", p.read_text("utf-8", "ignore"))]
    size = sum(p.stat().st_size for p in DST.rglob("*") if p.is_file() and not KEEP & set(p.relative_to(DST).parts[:1]))
    print(f"{DST}: {len(copied)} source files, {size / 2 ** 20:.0f} MB without .venv and data")
    if left:
        sys.exit(f"still mentioned: {left}")


if __name__ == "__main__":
    main()
