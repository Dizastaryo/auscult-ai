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
        for f in sorted([ML / "pyproject.toml", *ML.glob("cardio/*.py"), *ML.glob("tests/*.py")]):
            info = zipfile.ZipInfo(f.relative_to(ML).as_posix(), (2026, 1, 1, 0, 0, 0))  # fixed date: reproducible output
            info.compress_type = zipfile.ZIP_DEFLATED
            z.writestr(info, f.read_bytes())
    return base64.b64encode(buf.getvalue()).decode()


def md(s: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": s}


def code(s: str) -> dict:
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s}


SETUP = '''import base64, io, os, sys, zipfile, pathlib
CODE = "{bundle}"
COLAB = "google.colab" in sys.modules
if COLAB:
    from google.colab import drive
    drive.mount("/content/drive")
    WORK, RUN = "/content/cardio_work", "/content/drive/MyDrive/cardio_runs/base"   # Drive survives disconnects
else:
    WORK, RUN = "/kaggle/temp/cardio_work", "/kaggle/working/base"
pathlib.Path(WORK).mkdir(parents=True, exist_ok=True)
zipfile.ZipFile(io.BytesIO(base64.b64decode(CODE))).extractall(WORK)
os.chdir(WORK)
os.environ.update(DATA=f"{{WORK}}/data", RUN=RUN)
import torch
print("GPU:", torch.cuda.get_device_name() if torch.cuda.is_available() else "НЕТ - включите GPU в настройках")
!pip install -q soundfile onnx onnxruntime pytest coremltools'''

cells = [
    md("# Обучение модели выявления шумов сердца\n\n"
       "**Kaggle:** Settings → Accelerator → *GPU T4 x2*, Internet → *On*, затем *Save Version → Save & Run All* (работает в фоне).  \n"
       "**Colab:** Runtime → Change runtime type → *T4 GPU*, затем *Run all*. После обрыва запустите снова: обучение продолжится."),
    code(SETUP.format(bundle=bundle())),
    md("## 1. Тесты, данные, разбиение по людям"),
    code("!python -m pytest -q\n!python -m cardio.download --root $DATA\n!python -m cardio.manifest --root $DATA"),
    md("## 2. Обучение (5 фолдов)"),
    code("!python -m cardio.train --root $DATA --out $RUN --epochs 60"),
    md("## 3. Метрики на кросс-валидации\n\nСравнивать варианты моделей можно **только** по этим числам (`oof`)."),
    code("!python -m cardio.evaluate --root $DATA --run $RUN"),
    md("## 4. Финальный тест\n\n`FINAL = True` ставится один раз, когда модель выбрана окончательно. "
       "Если подбирать модель по тесту, результат станет недостоверным."),
    code("FINAL = False\nif FINAL:\n    !python -m cardio.download --root $DATA --external\n    !python -m cardio.manifest --root $DATA\n"
         "    !python -m cardio.evaluate --root $DATA --run $RUN --final"),
    md("## 5. Экспорт для телефона"),
    code("!python -m cardio.export --run $RUN --out $RUN/export --coreml\n!cd $RUN && zip -qr ../cardio_result.zip . && ls -la .. export"),
]

out = ML / "notebooks" / "train_cloud.ipynb"
out.write_text(json.dumps({"cells": cells, "metadata": {"accelerator": "GPU", "kernelspec": {"name": "python3", "display_name": "Python 3"},
                                                         "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5},
                          ensure_ascii=False, indent=1), encoding="utf-8")
print(out, out.stat().st_size)
