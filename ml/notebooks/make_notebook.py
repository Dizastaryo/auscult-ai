"""Build a single self-contained notebook (code embedded) for Kaggle / Colab: python ml/notebooks/make_notebook.py"""
import base64
import io
import json
import zipfile
from pathlib import Path

ML = Path(__file__).resolve().parents[1]


def bundle() -> str:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for f in sorted([ML / "pyproject.toml", *ML.glob("cardio/*.py"), *ML.glob("cardio/splits/*.csv"), *ML.glob("tests/*.py")]):
            info = zipfile.ZipInfo(f.relative_to(ML).as_posix(), (2026, 1, 1, 0, 0, 0))  # fixed date: reproducible output
            info.compress_type = zipfile.ZIP_DEFLATED
            z.writestr(info, f.read_bytes())
    return base64.b64encode(buf.getvalue()).decode()


def md(s: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": s}


def code(s: str) -> dict:
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s}


SETUP = '''import base64, io, os, shutil, subprocess, sys, time, zipfile, pathlib
NAME = "{name}"
CODE = "{bundle}"
COLAB = "google.colab" in sys.modules
if COLAB:
    from google.colab import drive
    drive.mount("/content/drive")
    WORK, RUN = "/content/cardio_work", f"/content/drive/MyDrive/cardio_{{NAME}}"   # Drive survives disconnects
else:
    WORK, RUN = "/kaggle/temp/cardio_work", f"/kaggle/working/{{NAME}}"
for d in (WORK, RUN):
    pathlib.Path(d).mkdir(parents=True, exist_ok=True)
zipfile.ZipFile(io.BytesIO(base64.b64decode(CODE))).extractall(WORK)
os.chdir(WORK)
DATA = f"{{WORK}}/data"
os.environ.update(M2D_WEIGHTS=f"{{DATA}}/m2d")
!pip install -q soundfile timm pytest
import torch
GPUS = torch.cuda.device_count()
print("GPU:", [torch.cuda.get_device_name(i) for i in range(GPUS)] or "НЕТ - включите GPU в настройках")
assert GPUS, "Без GPU обучение не запускаем"
T0 = time.time()'''

HELPERS = '''def hours():
    return (time.time() - T0) / 3600

def step(*cmd):
    print(">>>", *cmd, flush=True)
    r = subprocess.run([sys.executable, "-m", *cmd], text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    print(r.stdout[-7000:], flush=True)
    assert r.returncode == 0, "шаг не прошёл, дальше не идём"

def train(name, *args, module="cardio.train", folds=(0, 1, 2, 3, 4), gpus=None, weights=None):
    # folds are spread over the GPUs (all by default); a finished fold is skipped, an interrupted one resumes.
    # weights: the folder of the starting M2D (the AudioSet one by default)
    out = f"{RUN}/{name}"
    pathlib.Path(out).mkdir(parents=True, exist_ok=True)
    gpus = list(range(GPUS)) if gpus is None else list(gpus)
    env = {**os.environ, **({"M2D_WEIGHTS": weights} if weights else {})}
    jobs = []
    for i, g in enumerate(gpus):
        mine = [str(f) for f in folds[i::len(gpus)]]
        if mine:
            cmd = [sys.executable, "-m", module, "--root", DATA, "--out", out, *map(str, args), "--folds", *mine]
            jobs.append((subprocess.Popen(cmd, env={**env, "CUDA_VISIBLE_DEVICES": str(g)}, stdout=open(f"{out}/log{g}.txt", "a"), stderr=subprocess.STDOUT), g))
    failed = [g for p, g in jobs if p.wait()]
    for p, g in jobs:
        print(f"--- {name}, GPU {g}:", *open(f"{out}/log{g}.txt").read().splitlines()[-(15 if g in failed else 2):], sep="\\n")
    assert not failed, "обучение упало, причина выше"
    print(f"{name}: готово, прошло {hours():.1f} ч", flush=True)

def evaluate(name, *args, gpu=None):
    env = {**os.environ, **({"CUDA_VISIBLE_DEVICES": str(gpu)} if gpu is not None else {})}
    r = subprocess.run([sys.executable, "-m", "cardio.evaluate", "--root", DATA, "--run", f"{RUN}/{name}", *args], text=True, capture_output=True, env=env)
    assert r.returncode == 0, r.stderr[-3000:]

def compare(*names, best=False):
    r = subprocess.run([sys.executable, "-m", "cardio.compare", *(["--best"] if best else []), *[f"{RUN}/{n}" for n in names]], text=True, capture_output=True)
    assert r.returncode == 0, r.stderr[-3000:]
    return r.stdout.strip()

def report():
    # маленький архив с цифрами без весов: собирается после каждого этапа, чтобы результат не пропал
    out = pathlib.Path(RUN).parent / f"{NAME}_report.zip"
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        for f in pathlib.Path(RUN).rglob("*"):
            if f.suffix in (".json", ".csv", ".txt"):
                z.write(f, f.relative_to(RUN))
        for f in pathlib.Path(DATA).glob("*manifest.csv"):
            z.write(f, f.name)'''

CANDIDATES = '''# имя: (сеть, эпохи, пациентов в шаге)
CANDIDATES = {"cnn": ("cnn24", 40, 24), "b0": ("tf_efficientnetv2_b0.in1k", 40, 24), "m2d": ("m2d", 20, 12), "m2d_zoom": ("m2d-zoom", 20, 12)}
done = []
for name, (net, epochs, batch) in CANDIDATES.items():
    if hours() > 8:
        print("пропущено по времени:", name)
        continue
    train(name, "--backbone", net, "--epochs", epochs, "--batch", batch)
    evaluate(name)
    done.append(name)
    report()
print(compare(*done))
BEST = pathlib.Path(compare(*done, best=True)).name
print("Лучшая одиночная сеть:", BEST)'''

TRANSFER = '''names = []
for ds in ["zchsound", "circor"]:
    if hours() > 9.5:
        print("пропущено по времени:", ds)
        continue
    net, epochs, batch = CANDIDATES[BEST]
    train(f"no_{ds}", "--backbone", net, "--epochs", epochs, "--batch", batch, "--exclude", ds, folds=(0, 1))
    evaluate(f"no_{ds}", "--transfer")
    names.append(f"no_{ds}")
    report()
if names:
    print(compare(*names))'''

FINISH = '''report()
weights = pathlib.Path(RUN).parent / f"{NAME}_weights.zip"
with zipfile.ZipFile(weights, "w", zipfile.ZIP_STORED) as z:
    for f in pathlib.Path(RUN, BEST).rglob("*"):
        if f.suffix in (".pt", ".json"):
            z.write(f, f"{BEST}/{f.relative_to(pathlib.Path(RUN, BEST))}")
# остальные веса не нужны в результате: они только увеличат его на гигабайты
for f in pathlib.Path(RUN).rglob("*.pt"):
    if f.parts[-3] != BEST:
        f.unlink()
!ls -la {RUN}/..'''

ADULT_CANDIDATES = '''# имя: (сеть, эпохи, людей в шаге)
CANDIDATES = {"cnn": ("cnn24", 30, 24), "b0": ("tf_efficientnetv2_b0.in1k", 30, 24), "m2d": ("m2d", 15, 12), "m2d_zoom": ("m2d-zoom", 15, 12)}
done = []
for name, (net, epochs, batch) in CANDIDATES.items():
    if hours() > 8:
        print("пропущено по времени:", name)
        continue
    train(name, "--backbone", net, "--epochs", epochs, "--batch", batch, module="cardio.adult_train")
    done.append(name)
    report()'''

adult_cells = [
    md("# Взрослая модель: HFrEF (620 человек)\n\nОтветы: снижена ли насосная функция сердца, ровный ли ритм, какой пульс.\n\n"
       "**Kaggle:** Settings → Accelerator → *GPU T4 x2*, Internet → *On*, затем *Save Version → Save & Run All* (работает в фоне).  \n"
       "**Colab:** Runtime → Change runtime type → *T4 GPU*, затем *Run all*. После обрыва запустите снова: обучение продолжится."),
    code(SETUP.format(bundle=bundle(), name="adults")),
    code(HELPERS),
    md("## 1. Тесты, данные, веса M2D, метки ритма по ЭКГ"),
    code("step('pytest', '-q', '-x', '-W', 'ignore')\nstep('cardio.download', '--root', DATA, '--set', 'adults')\nstep('cardio.adult', '--root', DATA, '--cache')"),
    md("## 2. Ритм и пульс по звуку (без нейросети)\n\nПравда – по ЭКГ, записанной одновременно со звуком."),
    code("step('cardio.rhythm', '--root', DATA, '--out', f'{RUN}/rhythm')\nreport()"),
    md("## 3. Насосная функция: четыре кандидата\n\nСеть учится точному проценту по УЗИ, а не только «да / нет». Разбиение авторов набора, "
       "поэтому результат сравним с их 0,875 (только звук)."),
    code(ADULT_CANDIDATES),
    md("## 4. Сравнение и честные проверки\n\nНе пульс ли выдаёт болезнь? Что у людей с ровным ритмом? Сколько ложных тревог во второй больнице?"),
    code("step('cardio.adult_eval', '--root', DATA, '--runs', *[f'{RUN}/{n}' for n in done], '--community')\n"
         "BEST = pathlib.Path(RUN, 'best.txt').read_text()\nprint('Лучшая одиночная сеть:', BEST)\nreport()"),
    md("## 5. Результаты\n\n`adults_report.zip` (несколько МБ) – прислать для разбора. `adults_weights.zip` – веса лучшей сети, для сервера."),
    code(FINISH),
]

cells = [
    md("# Детская модель: CirCor + ZCHSound\n\nОтветы: нужна ли проверка сердца (УЗИ) и предполагаемый порок (VSD, ASD, PDA).\n\n"
       "**Kaggle:** Settings → Accelerator → *GPU T4 x2*, Internet → *On*, затем *Save Version → Save & Run All* (работает в фоне).  \n"
       "**Colab:** Runtime → Change runtime type → *T4 GPU*, затем *Run all*. После обрыва запустите снова: обучение продолжится."),
    code(SETUP.format(bundle=bundle(), name="children")),
    code(HELPERS),
    md("## 1. Тесты, данные, веса M2D, разбиение по людям"),
    code("step('pytest', '-q', '-x', '-W', 'ignore')\nstep('cardio.download', '--root', DATA, '--set', 'children')\nstep('cardio.manifest', '--root', DATA, '--cache')"),
    md("## 2. Четыре кандидата\n\nМаленькая сеть с нуля, EfficientNetV2, M2D с её родной спектрограммой и M2D с нашей. "
       "Выбор только по кросс-валидации, закрытый тест не используется."),
    code(CANDIDATES),
    md("## 2а. Какой порок: сеть против простого классификатора\n\nПорок называем, только если нижняя граница его AUROC не ниже 0,7 (решено заранее)."),
    code("step('cardio.types', '--root', DATA, '--run', f'{RUN}/{BEST}')\nreport()"),
    md("## 3. Проверка на чужой больнице\n\nОдин датасет прячется целиком, модель учится на другом и проверяется на спрятанном."),
    code(TRANSFER),
    md("## 4. Финальный тест\n\n`FINAL = True` ставится один раз, когда модель выбрана окончательно. "
       "Если подбирать модель по тесту, результат станет недостоверным."),
    code("FINAL = False\nif FINAL:\n    evaluate(BEST, '--final')\n    print(compare(BEST))"),
    md("## 5. Результаты\n\n`children_report.zip` (несколько МБ) – прислать для разбора. `children_weights.zip` – веса лучшей сети, для сервера."),
    code(FINISH),
]

FIND = """# веса и цифры прошлого запуска, подключённого как Input
found = sorted(pathlib.Path("/kaggle/input").rglob("children/m2d_zoom/fold0/model.pt")) if not COLAB else []
if COLAB:
    found = sorted(pathlib.Path("/content/drive/MyDrive/cardio_children").rglob("m2d_zoom/fold0/model.pt"))
assert found, "Не найдены веса: справа Add Input -> Your Work -> Notebooks -> model-1 heart (последняя версия)"
SOURCE = found[0].parents[1]
print("веса:", SOURCE)
shutil.copytree(SOURCE, f"{RUN}/m2d_zoom", dirs_exist_ok=True)       # Input только для чтения, а оценка пишет файлы
for f in sorted(pathlib.Path(RUN, "m2d_zoom").glob("fold*/model.pt")):
    print(f.parent.name, round(f.stat().st_size / 1e6), "MB")"""

CHECK = """# тот же ли закрытый тест: разбиение должно совпасть с прошлым запуском
import pandas as pd
new = pd.read_csv(f"{DATA}/manifest.csv", dtype={"fold": str}, keep_default_na=False)
old = [f for f in sorted(pathlib.Path("/kaggle/input").rglob("children_report.zip"))]
if old:
    with zipfile.ZipFile(old[0]) as z:
        before = pd.read_csv(z.open("manifest.csv"), dtype={"fold": str}, keep_default_na=False)
    same = set(new[new.fold == "test"].patient) == set(before[before.fold == "test"].patient)
    print("закрытый тест совпадает с прошлым запуском:", same)
    assert same, "разбиение изменилось, тест открывать нельзя"
print("детей в закрытом тесте:", new[new.fold == "test"].patient.nunique())"""

final_cells = [
    md("# Детская модель: закрытый тест (открывается один раз)\n\n340 детей, которых модель не видела ни при обучении, ни при выборе. "
       "Справа **Add Input → Your Work → Notebooks → model-1 heart**, затем *GPU T4 x2*, Internet *On*, *Save Version → Save & Run All*."),
    code(SETUP.format(bundle=bundle(), name="children_final")),
    code(HELPERS),
    code(FIND),
    code("step('cardio.download', '--root', DATA, '--set', 'children')\nstep('cardio.manifest', '--root', DATA, '--cache')"),
    code(CHECK),
    md("## Закрытый тест"),
    code("step('cardio.evaluate', '--root', DATA, '--run', f'{RUN}/m2d_zoom', '--final')\n"
         "r = subprocess.run([sys.executable, '-m', 'cardio.compare', f'{RUN}/m2d_zoom'], text=True, capture_output=True)\nprint(r.stdout)\n"
         "for f in pathlib.Path(RUN).rglob('*.pt'):\n    f.unlink()      # веса уже есть в прошлом запуске\nreport()\n!ls -la {RUN}/.."),
]

TEACHERS = """# учителя из прошлых запусков, подключённых как Input
kids = sorted(pathlib.Path("/kaggle/input").rglob("children/m2d_zoom/fold0/model.pt"))
grown = sorted(pathlib.Path("/kaggle/input").rglob("adults/m2d/fold0/model.pt"))
assert kids, "Нет детского учителя: справа Add Input -> Your Work -> Notebooks -> model-1 heart"
assert grown, "Нет взрослого учителя: справа Add Input -> Your Work -> Notebooks -> взрослый ноутбук (последняя версия)"
CHILD_TEACHER = str(kids[0].parents[1])
ADULT_TEACHER = f"{RUN}/adult_teacher"
shutil.copytree(grown[0].parents[1], ADULT_TEACHER, dirs_exist_ok=True)     # Input только для чтения, а оценка пишет файлы
for t in (CHILD_TEACHER, ADULT_TEACHER):
    print("учитель:", t, sorted(p.parent.name for p in pathlib.Path(t).glob("fold*/model.pt")))"""

CHILD_STUDENT = """# Правило, записанное ДО запуска: детского ученика проверяем на закрытом тесте один раз, ничего после этого не меняем.
train("children_student", "--teacher", CHILD_TEACHER, "--backbone", "cnn24", "--epochs", 40, "--batch", 24, module="cardio.distill")
step("cardio.evaluate", "--root", DATA, "--run", f"{RUN}/children_student", "--final")
step("cardio.types", "--root", DATA, "--run", f"{RUN}/children_student")
print(compare("children_student"))
report()"""

ADULT_STUDENT = """train("adults_student", "--task", "adults", "--teacher", ADULT_TEACHER, "--backbone", "cnn24", "--epochs", 40, "--batch", 24, module="cardio.distill")
# сравнение с учителем на тех же людях, затем вторая больница для ученика
step("cardio.adult_eval", "--root", DATA, "--runs", ADULT_TEACHER, f"{RUN}/adults_student")
step("cardio.adult_eval", "--root", DATA, "--runs", f"{RUN}/adults_student", "--community")
report()"""

STUDENT_FINISH = """with zipfile.ZipFile(pathlib.Path(RUN).parent / f"{NAME}_weights.zip", "w") as z:     # ученики маленькие: несколько МБ
    for name in ("children_student", "adults_student"):
        for f in pathlib.Path(RUN, name).rglob("*"):
            if f.suffix in (".pt", ".json"):
                z.write(f, f.relative_to(RUN))
for f in pathlib.Path(ADULT_TEACHER).rglob("*.pt"):
    f.unlink()      # копия учителя: его веса уже есть в прошлом запуске
!ls -la {RUN}/.."""

student_cells = [
    md("# Быстрые сети-ученики (дистилляция): детская и взрослая\n\n"
       "Маленькая сеть `cnn24` учится у большой: учитель части k учит ученика части k на тех же людях, часть k не видит никто из них.  \n"
       "Справа **Add Input → Your Work → Notebooks**: `model-1 heart` (детский) и взрослый ноутбук, оба последней версии. "
       "Затем *GPU T4 x2*, Internet *On*, *Save Version → Save & Run All*."),
    code(SETUP.format(bundle=bundle(), name="students")),
    code(HELPERS),
    code(TEACHERS),
    md("## 1. Дети: данные и проверка, что закрытый тест тот же"),
    code("step('pytest', '-q', '-x', '-W', 'ignore')\nstep('cardio.download', '--root', DATA, '--set', 'children')\nstep('cardio.manifest', '--root', DATA, '--cache')"),
    code(CHECK),
    md("## 2. Детский ученик, затем один раз закрытый тест"),
    code(CHILD_STUDENT),
    md("## 3. Взрослый ученик\n\nЗакрытого теста у взрослых нет: сравнение с учителем по частям, затем ложные тревоги во второй больнице."),
    code("step('cardio.download', '--root', DATA, '--set', 'adults')\nstep('cardio.adult', '--root', DATA, '--cache')"),
    code(ADULT_STUDENT),
    md("## 4. Результаты\n\n`students_report.zip` – цифры для разбора. `students_weights.zip` – веса обоих учеников, для сервера."),
    code(STUDENT_FINISH),
]

LOCKED = """# закрытый тест должен совпасть с тем, на котором проверялись детские модели (отпечаток списка людей)
import hashlib
import pandas as pd
m = pd.read_csv(f"{DATA}/manifest.csv", dtype={"fold": str}, keep_default_na=False)
test = sorted(m[m.fold == "test"].patient.unique())
print("людей в закрытом тесте:", len(test))
assert hashlib.sha1(",".join(test).encode()).hexdigest() == "8a036a61985666098835383722197af67a0461d6", "разбиение изменилось: тест открывать нельзя"
"""

SEG_FINISH = """report()
weights = pathlib.Path(RUN).parent / f"{NAME}_weights.zip"
with zipfile.ZipFile(weights, "w", zipfile.ZIP_STORED) as z:
    for f in pathlib.Path(RUN, "segnet").rglob("model.pt"):
        z.write(f, f"segnet/{f.relative_to(pathlib.Path(RUN, 'segnet'))}")
!ls -la {RUN}/.."""

segmentation_cells = [
    md("# Сердечный цикл и описание шума\n\nСеть размечает каждые 10 мс: тон S1, систола, тон S2, диастола, и где звучит шум. "
       "Полумарковская модель (Витерби по длительностям) превращает это в удары: пульс, ритм, длительности. По выровненному среднему "
       "удару шум описывается как у кардиолога: фаза, форма, громкость, высота, характер, точка, где громче.\n\n"
       "**Kaggle:** Settings → Accelerator → *GPU T4 x2*, Internet → *On*, затем *Save Version → Save & Run All*."),
    code(SETUP.format(bundle=bundle(), name="segmentation")),
    code(HELPERS),
    md("## 1. Тесты, данные (CirCor с разметкой циклов, PhysioNet 2016 с ручной разметкой), разбиение по людям"),
    code("step('pytest', '-q', '-x', '-W', 'ignore')\nstep('cardio.download', '--root', DATA, '--set', 'children')\n"
         "step('cardio.download', '--root', DATA, '--set', 'physionet2016')\nstep('cardio.manifest', '--root', DATA)"),
    code(LOCKED),
    md("## 2. Сеть сегментации: пять частей по людям CirCor\n\nУчится на детях CirCor (без закрытого теста) и на взрослых PhysioNet 2016, "
       "части a, c, d, e: 60% примеров детские, 40% взрослые. Части b и f не участвуют: это внешний тест."),
    code("train('segnet', '--epochs', 25, '--steps', 120, '--batch', 32, module='cardio.segment_net')\nreport()"),
    md("## 3. Качество разметки\n\nCirCor – по частям, которые сеть не видела; PhysioNet 2016, части b и f – внешний тест: другие "
       "базы и стетоскопы, взрослые. Тон найден, если его центр не дальше 60 мс от размеченного."),
    code("step('cardio.segment_eval', '--root', DATA, '--out', f'{RUN}/segnet_eval', '--net', f'{RUN}/segnet')\nreport()"),
    md("## 4. Описание шума\n\nСначала по ручной разметке циклов (потолок метода), затем по разметке сети (как будет в приложении)."),
    code("step('cardio.murmur_eval', '--root', DATA, '--states', 'truth', '--out', f'{RUN}/murmur')\n"
         "step('cardio.murmur_eval', '--root', DATA, '--states', 'net', '--net', f'{RUN}/segnet', '--out', f'{RUN}/murmur')\nreport()"),
    md("## 5. Результаты\n\n`segmentation_report.zip` – цифры для разбора. `segmentation_weights.zip` – веса сети, для сервера."),
    code(SEG_FINISH),
]

FOUNDATION_RUN = """SSL_HOURS = 5.0                     # бюджет самообучения: расписание скорости обучения заканчивается вместе с ним
AS, HEART = f"{FD}/audioset", f"{FD}/heart"
# контроль: та же детская модель на исходной M2D (тот же чекпойнт 221006), тем же рецептом, и перенос между больницами
CONTROL = {"as_zoom": (), "as_no_zchsound": ("--exclude", "zchsound"), "as_no_circor": ("--exclude", "circor")}

def control(gpus):
    for name, extra in CONTROL.items():
        train(name, "--backbone", "m2d-zoom", "--epochs", 20, "--batch", 12, *extra, folds=(0, 1) if extra else (0, 1, 2, 3, 4), gpus=gpus, weights=AS)
        evaluate(name, *(["--transfer"] if extra else []), gpu=gpus[0])      # not on the pre-training GPU
        report()

cmd = [sys.executable, "-m", "cardio.foundation", "train", "--work", FW, "--out", FD, "--hours", str(SSL_HOURS)]
log = open(f"{FD}/train_log.txt", "a")
if GPUS > 1:
    ssl = subprocess.Popen(cmd, env={**os.environ, "CUDA_VISIBLE_DEVICES": "0"}, stdout=log, stderr=subprocess.STDOUT)
    try:
        control((1,))
    finally:
        returned = ssl.wait()
else:                                 # одна карта (Colab): по очереди
    returned = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT).returncode
    control((0,))
print(*open(f"{FD}/train_log.txt").read().splitlines()[-12:], sep="\\n")
assert returned == 0, "самообучение упало, причина выше"
print(f"самообучение и контроль: готово, прошло {hours():.1f} ч")
report()"""

FOUNDATION_FINETUNE = """# тот же рецепт, что у контроля; меняется только начальная M2D
HEART_RUNS = {"heart_zoom": (), "heart_no_zchsound": ("--exclude", "zchsound"), "heart_no_circor": ("--exclude", "circor")}
done = []
for name, extra in HEART_RUNS.items():
    if hours() > 10.5:
        print("пропущено по времени:", name)
        continue
    train(name, "--backbone", "m2d-zoom", "--epochs", 20, "--batch", 12, *extra, folds=(0, 1) if extra else (0, 1, 2, 3, 4), weights=HEART)
    evaluate(name, *(["--transfer"] if extra else []))
    done.append(name)
    report()
print(compare("as_zoom", *[n for n in done if n == "heart_zoom"]))
for ds in ("zchsound", "circor"):
    if f"heart_no_{ds}" in done:
        print(compare(f"as_no_{ds}", f"heart_no_{ds}"))"""

FOUNDATION_FINISH = """report()
import torch
enc = torch.load(f"{HEART}/encoder.pth", map_location="cpu", weights_only=True)
enc["model"] = {k: v.half() for k, v in enc["model"].items()}          # половина размера, для скачивания
with zipfile.ZipFile(pathlib.Path(RUN).parent / f"{NAME}_weights.zip", "w", zipfile.ZIP_STORED) as z:
    with z.open("heart/encoder.pth", "w") as f:
        torch.save(enc, f)
# веса детской модели на сердечной M2D остаются в результате: это учитель для следующей быстрой сети; остальные не нужны
for f in pathlib.Path(RUN).rglob("*.pt"):
    if f.parts[-3] != "heart_zoom":
        f.unlink()
!ls -la {RUN}/.."""

foundation_cells = [
    md("# Фундаментальная модель сердечных звуков (самообучение M2D-X)\n\n"
       "M2D, обученная на AudioSet, дообучается **без разметки** на 60 часах записей сердца из пяти наборов (дети и взрослые, разные "
       "стетоскопы) по рецепту её авторов для медицинских звуков (M2D-X): маскированное предсказание, шумоподавление и замороженный "
       "учитель. Затем честное сравнение с исходной моделью: линейная проба замороженных признаков, детская модель, перенос между "
       "больницами, устойчивость к бытовому шуму.\n\n"
       "**Kaggle:** Settings → Accelerator → *GPU T4 x2*, Internet → *On*, затем *Save Version → Save & Run All*. Около 8 часов."),
    code(SETUP.format(bundle=bundle(), name="foundation")),
    code(HELPERS),
    md("## 1. Тесты и данные\n\nДети (CirCor, ZCHSound), PhysioNet 2016, взрослые HFrEF, BMD-HS, шум (ESC-50, FSDD), полный чекпойнт M2D "
       "с предиктором и целевой сетью."),
    code("step('pytest', '-q', '-x', '-W', 'ignore')\n"
         "for s in ('children', 'physionet2016', 'adults', 'foundation'):\n    step('cardio.download', '--root', DATA, '--set', s)\n"
         "step('cardio.manifest', '--root', DATA, '--cache')\nstep('cardio.adult', '--root', DATA, '--cache')"),
    code(LOCKED),
    md("## 2. Корпус без разметки\n\nРазвивающая часть детей (без закрытого теста), PhysioNet 2016, HFrEF без второй больницы, BMD-HS. "
       "Записи, побитово совпадающие с записями закрытого теста, отбрасываются."),
    code("FD, FW = f'{RUN}/foundation', f'{DATA}/foundation'\nstep('cardio.foundation', 'prepare', '--root', DATA, '--work', FW, '--out', FD)\nreport()"),
    md("## 3. Самообучение (GPU 0) и контроль (GPU 1) одновременно\n\nПока первая карта дообучает M2D на сердечных звуках, вторая учит "
       "контрольную детскую модель на исходной M2D (тот же чекпойнт, тот же рецепт). Разница между ними и есть вклад самообучения."),
    code(FOUNDATION_RUN),
    md("## 4. Линейная проба замороженных признаков\n\nТри кодировщика: M2D, с которой начиналась детская модель (220930), исходный "
       "чекпойнт самообучения (221006) и сердечная модель. Признаки и классификатор одинаковые, люди вне выборки. Шум для проверки "
       "устойчивости в самообучении не участвовал."),
    code("step('cardio.probe', '--root', DATA, '--work', FW, '--out', f'{FD}/probe', '--encoders', f'as220930={DATA}/m2d', "
         "f'as221006={FD}/audioset', f'heart={FD}/heart')\nreport()"),
    md("## 5. Детская модель на сердечной M2D\n\nТот же рецепт, что у контроля: 5 частей по людям, 20 эпох; затем перенос между больницами."),
    code(FOUNDATION_FINETUNE),
    md("## 6. Результаты\n\n`foundation_report.zip` – цифры для разбора. `foundation_weights.zip` – сердечный кодировщик."),
    code(FOUNDATION_FINISH),
]

HEART_TEACHER = """# учитель: детская модель на сердечной M2D из запуска фундаментальной модели, подключённого как Input
found = sorted(pathlib.Path("/kaggle/input").rglob("heart_zoom/fold0/model.pt"))
assert found, "Нет учителя: справа Add Input -> Your Work -> Notebooks -> ноутбук фундаментальной модели (последняя версия)"
TEACHER = str(found[0].parents[1])
print("учитель:", TEACHER, sorted(p.parent.name for p in pathlib.Path(TEACHER).glob("fold*/model.pt")))
assert len(list(pathlib.Path(TEACHER).glob("fold*/model.pt"))) == 5, "у учителя должно быть 5 частей\""""

HEART_STUDENT = """# Правило, записанное ДО запуска: ученика проверяем на закрытом тесте один раз и ничего после этого не меняем.
train("children_student", "--teacher", TEACHER, "--backbone", "cnn24", "--epochs", 40, "--batch", 24, module="cardio.distill")
step("cardio.evaluate", "--root", DATA, "--run", f"{RUN}/children_student", "--final")
step("cardio.types", "--root", DATA, "--run", f"{RUN}/children_student")
print(compare("children_student"))
report()"""

HEART_STUDENT_FINISH = """with zipfile.ZipFile(pathlib.Path(RUN).parent / f"{NAME}_weights.zip", "w") as z:     # ученик маленький: несколько МБ
    for f in pathlib.Path(RUN, "children_student").rglob("*"):
        if f.suffix in (".pt", ".json"):
            z.write(f, f.relative_to(RUN))
!ls -la {RUN}/.."""

heart_student_cells = [
    md("# Быстрая детская сеть от сердечной M2D (дистилляция)\n\n"
       "Маленькая сеть `cnn24` (та, что работает на сервере) учится у детской модели на сердечной M2D. Учитель части k учит "
       "ученика части k на тех же людях, часть k не видит никто из них. Затем ученик один раз проверяется на закрытом тесте.\n\n"
       "Справа **Add Input → Your Work → Notebooks** → ноутбук фундаментальной модели (последняя версия). Затем *GPU T4 x2*, "
       "Internet *On*, *Save Version → Save & Run All*. Около 1,5 часа."),
    code(SETUP.format(bundle=bundle(), name="heart_student")),
    code(HELPERS),
    code(HEART_TEACHER),
    md("## 1. Тесты, данные, проверка, что закрытый тест тот же"),
    code("step('pytest', '-q', '-x', '-W', 'ignore')\nstep('cardio.download', '--root', DATA, '--set', 'children')\n"
         "step('cardio.manifest', '--root', DATA, '--cache')"),
    code(LOCKED),
    md("## 2. Ученик, затем один раз закрытый тест"),
    code(HEART_STUDENT),
    md("## 3. Результаты\n\n`heart_student_report.zip` – цифры. `heart_student_weights.zip` – веса ученика для сервера."),
    code(HEART_STUDENT_FINISH),
]

ROBUST_INPUTS = """# учитель (детская модель на сердечной M2D) и прошлый ученик (для сравнения) из прошлых запусков, подключённых как Input
inp = pathlib.Path("/kaggle/input")
teacher = sorted(inp.rglob("heart_zoom/fold0/model.pt"))
previous = [p for p in sorted(inp.rglob("children_student/fold0/model.pt")) if "heart_student" in p.parts]
assert teacher, "Нет учителя: Add Input -> Your Work -> Notebooks -> ноутбук фундаментальной модели"
assert previous, "Нет прошлого ученика: Add Input -> Your Work -> Notebooks -> ноутбук heart_student"
TEACHER, PREVIOUS = str(teacher[0].parents[1]), str(previous[0].parents[1])
print("учитель:", TEACHER)
print("прошлый ученик:", PREVIOUS)"""

ROBUST_STUDENT = """# Правило, записанное ДО запуска. Новый ученик заменяет прошлого, если
#   1) по кросс-валидации его AUROC на CirCor и на ZCHSound не ниже прошлого больше чем на 0,01, и
#   2) при отложенном шуме 5 дБ он лучше хотя бы на одном наборе (нижняя граница 95% интервала разницы выше нуля).
# Закрытый тест открывается один раз, только для отчёта и гарантии, в решении не участвует.
train("robust_student", "--teacher", TEACHER, "--backbone", "cnn24", "--epochs", 40, "--batch", 24,
      "--noise", DATA, "--noise-share", 0.5, "--snr-low", 0, "--snr-high", 20, module="cardio.distill")
step("cardio.evaluate", "--root", DATA, "--run", f"{RUN}/robust_student", "--final")
step("cardio.types", "--root", DATA, "--run", f"{RUN}/robust_student")
print(compare("robust_student"))
report()"""

ROBUST_NOISE = """step("cardio.noise_eval", "--root", DATA, "--noise", DATA, "--runs", f"previous={PREVIOUS}", f"robust={RUN}/robust_student",
     "--out", f"{RUN}/noise")
report()"""

ROBUST_FINISH = """with zipfile.ZipFile(pathlib.Path(RUN).parent / f"{NAME}_weights.zip", "w") as z:
    for f in pathlib.Path(RUN, "robust_student").rglob("*"):
        if f.suffix in (".pt", ".json"):
            z.write(f, f.relative_to(RUN))
!ls -la {RUN}/.."""

robust_cells = [
    md("# Быстрая детская сеть, устойчивая к шуму (дистилляция с шумоподавлением)\n\n"
       "Учитель (детская модель на сердечной M2D) слушает чистую запись, ученик `cnn24` ту же запись с бытовым шумом или речью "
       "(половина фрагментов, 0–20 дБ), и учится давать ответ учителя по шумной записи. Шум для обучения: ESC-50 части 1–4 и "
       "дикторы FSDD, кроме двух; ESC-50 часть 5 и дикторы george, lucas только для проверки.\n\n"
       "Справа **Add Input → Your Work → Notebooks**: ноутбук фундаментальной модели и ноутбук heart_student (оба последней версии). "
       "Затем *GPU T4 x2*, Internet *On*, *Save Version → Save & Run All*. Около 2 часов."),
    code(SETUP.format(bundle=bundle(), name="robust_student")),
    code(HELPERS),
    code(ROBUST_INPUTS),
    md("## 1. Тесты, данные, шум, проверка закрытого теста"),
    code("step('pytest', '-q', '-x', '-W', 'ignore')\nstep('cardio.download', '--root', DATA, '--set', 'children')\n"
         "step('cardio.download', '--root', DATA, '--set', 'noise')\nstep('cardio.manifest', '--root', DATA, '--cache')"),
    code(LOCKED),
    md("## 2. Ученик с шумоподавлением, затем один раз закрытый тест"),
    code(ROBUST_STUDENT),
    md("## 3. Отложенный шум: прошлый ученик против нового\n\nКаждый ребёнок оценён моделью своей части; шум одинаковый для обеих сетей."),
    code(ROBUST_NOISE),
    md("## 4. Результаты\n\n`robust_student_report.zip` – цифры. `robust_student_weights.zip` – веса нового ученика."),
    code(ROBUST_FINISH),
]

def weights_blob() -> str | None:
    """The segmentation networks and the served children's network inside the notebook: no Input to attach. None when the trained
    segmentation runs are not on this computer (the notebook is then not built)."""
    root = ML.parent
    if not (root / "runs/segnet_run/segnet").exists():
        return None
    files = [(f, f"segnet/{f.parent.name}/model.pt") for f in sorted((root / "runs/segnet_run/segnet").glob("fold*/model.pt"))]
    served = root / "models/children/children_student"
    files += [(f, f"children_student/{f.relative_to(served).as_posix()}") for f in sorted(served.rglob("*")) if f.is_file()]
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for f, name in files:
            info = zipfile.ZipInfo(name, (2026, 1, 1, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            z.writestr(info, f.read_bytes())
    return base64.b64encode(buf.getvalue()).decode()


QUALITY_WEIGHTS = """W = f"{WORK}/weights"
zipfile.ZipFile(io.BytesIO(base64.b64decode("{blob}"))).extractall(W)
print(sorted(str(p.relative_to(W)) for p in pathlib.Path(W).rglob("model.pt")))"""

quality_cells = [
    md("# Качество записи: почему ответ «неясно»\n\nДля каждой записи меряется, насколько удары похожи друг на друга (шум порока повторяется "
       "в каждом ударе, помеха — нет), тишина в диастоле, уверенность разметки, доля высоких частот. Меряется на детях (каждый — сетью "
       "сегментации, которая его не видела), на PhysioNet 2016 b и f с экспертной оценкой качества и на копиях записей 250 детей "
       "с отложенным бытовым шумом и речью. Затем ответы серверной сети на тех же копиях.\n\n"
       "Веса уже внутри ноутбука, Input не нужен. **Kaggle:** *GPU T4 x2*, Internet *On*, *Save Version → Save & Run All*. Около 40 минут."),
    code(SETUP.format(bundle=bundle(), name="quality")),
    code(QUALITY_WEIGHTS.replace("{blob}", weights_blob() or "")),
    code(HELPERS),
    code("step('pytest', '-q', '-x', '-W', 'ignore')\nfor s in ('children', 'physionet2016', 'noise'):\n    step('cardio.download', '--root', DATA, '--set', s)\n"
         "step('cardio.manifest', '--root', DATA, '--cache')"),
    code(LOCKED),
    md("## Признаки качества"),
    code("step('cardio.quality', 'extract', '--root', DATA, '--out', f'{RUN}/quality', '--segnet', f'{W}/segnet', '--noise', DATA, '--workers', 4)\nreport()"),
    md("## Ответы серверной сети на тех же записях"),
    code("step('cardio.noise_eval', '--root', DATA, '--noise', DATA, '--runs', f'served={W}/children_student', '--patients', "
         "f'{RUN}/quality/noisy_children.csv', '--out', f'{RUN}/quality/served_noise', '--bootstrap', 200)\nreport()\n!ls -la {RUN}/.."),
]

for name, content in (("children", cells), ("adults", adult_cells), ("children_final", final_cells), ("students", student_cells),
                      ("segmentation", segmentation_cells), ("foundation", foundation_cells), ("heart_student", heart_student_cells), ("robust_student", robust_cells), ("quality", quality_cells)):
    if name == "quality" and weights_blob() is None:
        continue                                   # it carries trained weights inside: built only where they are
    out = ML / "notebooks" / f"{name}.ipynb"
    out.write_text(json.dumps({"cells": content, "metadata": {"accelerator": "GPU", "kernelspec": {"name": "python3", "display_name": "Python 3"},
                                                               "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5},
                              ensure_ascii=False, indent=1), encoding="utf-8")
    print(out, out.stat().st_size)
