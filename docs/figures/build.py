"""Figures of the thesis and the defence slides, drawn from the saved reports: after a network changes, run it again.

    cd ml && python ../docs/figures/build.py            # all;  python ../docs/figures/build.py noise heart  # some

Each figure is saved as PNG (300 dpi, for Word and slides) and SVG. Captions are written to captions.json."""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager
from matplotlib.ticker import FuncFormatter

ROOT = Path(__file__).resolve().parents[2]
RUNS, OUT = ROOT / "runs", Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "ml"))
INK, INK2, GRID = "#191919", "#666666", "#E4E4E4"
SERVED, MIDDLE, TEACHER, MURMUR = "#257de0", "#f47230", "#00b894", "#C4581B"      # a colour belongs to a network in every figure
SERVED_RUN, MIDDLE_RUN, TEACHER_RUN = RUNS / "robust/robust_student", RUNS / "children/b0", RUNS / "foundation_run/heart_zoom"
NAMES = {SERVED: "сеть на сервере, 0,13 млн весов", MIDDLE: "средняя сеть, 5,9 млн", TEACHER: "большая модель, 86 млн"}

font_manager.fontManager.addfont(str(ROOT / "ios/App/Fonts/Onest.ttf"))
plt.rcParams.update({"font.family": "Onest", "font.size": 10, "text.color": INK, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.edgecolor": GRID, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
                     "grid.linewidth": 0.7, "axes.axisbelow": True, "xtick.major.size": 0, "ytick.major.size": 0, "svg.fonttype": "path",
                     "lines.linewidth": 1.8, "lines.solid_capstyle": "round", "axes.linewidth": 0.7})
comma = lambda v, n: f"{v:.{n}f}".replace(".", ",")
percent = FuncFormatter(lambda v, _: f"{v:g}%".replace(".", ","))


def read(p):
    return json.loads(Path(p).read_text(encoding="utf-8"))


def coverage():
    """How often the network has to say "unclear" for a promised share of errors."""
    from cardio.conformal import children, cross_conformal
    alphas = np.arange(2, 11) / 100               # above 10% the two thresholds cross and the curve means something else
    fig, ax = plt.subplots(figsize=(6.3, 3.5))
    at5 = {}
    for run, color in ((SERVED_RUN, SERVED), (MIDDLE_RUN, MIDDLE), (TEACHER_RUN, TEACHER)):
        t = children(run)
        t = t[~t.silent].reset_index(drop=True)
        y = [100 * cross_conformal(t, a)["unclear"] for a in alphas]
        ax.plot(alphas * 100, y, color=color, label=NAMES[color])
        at5[color] = y[3]
        ax.plot(5, y[3], "o", color=color, ms=7, mec="white", mew=1.5, zorder=5)
    ax.axvline(5, color=INK2, lw=1.2, ls=(0, (5, 3)), zorder=1)
    top = ax.get_ylim()[1]
    ax.text(5.2, top * 0.97, "наш выбор: 5%", color=INK2, va="top")
    ax.set(xlabel="Обещанная доля ошибок (пропущенные больные и ложные тревоги), не больше", ylabel="Ответ «неясно», доля детей", ylim=(0, top))
    ax.xaxis.set_major_formatter(percent); ax.yaxis.set_major_formatter(percent); ax.set_xticks(range(2, 11))
    ax.legend(frameon=False, loc="upper right", bbox_to_anchor=(1, 0.9))
    n = len(t)
    return fig, (f"Чем меньше ошибок обещано, тем чаще сеть честно отвечает «неясно». При 5%: сеть на сервере {comma(at5[SERVED], 1)}%, средняя "
                 f"{comma(at5[MIDDLE], 1)}%, большая {comma(at5[TEACHER], 1)}%. {n} детей вне обучающей выборки, болезнь слышна или ребёнок здоров.")


def noise():
    """AUROC under held-out household noise, before and after the noise training."""
    d = read(RUNS / "robust/noise/noise_report.json")
    steps = [("clean", "чистая\nзапись"), ("10dB", "10 дБ"), ("5dB", "5 дБ"), ("0dB", "0 дБ")]
    fig, axes = plt.subplots(1, 2, figsize=(6.3, 3.1), sharey=True)
    for ax, (key, name) in zip(axes, (("circor", "CirCor, Бразилия"), ("zchsound", "ZCHSound, Китай"))):
        for who, color, label in (("previous", "#9A9A9A", "до обучения на шуме"), ("robust", SERVED, "после (на сервере)")):
            v = [d[f"{key} {s}"]["auroc"][who] for s, _ in steps]
            y = np.array([e["value"] for e in v]); lo, hi = np.array([e["ci95"] for e in v]).T
            x = np.arange(len(steps)) + (0.06 if who == "robust" else -0.06)
            ax.vlines(x, lo, hi, color=color, lw=1, alpha=0.6)
            ax.plot(x, y, "o-", color=color, ms=6, mec="white", mew=1.2, label=label)
        ax.set_xticks(range(len(steps)), [s for _, s in steps]); ax.set_title(name, fontsize=10, loc="left"); ax.grid(axis="x", visible=False)
    axes[0].set(ylabel="AUROC", ylim=(0.8, 1.0)); axes[0].yaxis.set_major_formatter(FuncFormatter(lambda v, _: comma(v, 2)))
    axes[0].set_yticks([0.80, 0.85, 0.90, 0.95, 1.00])
    axes[0].legend(frameon=False, loc="lower left")
    a, b = (d["zchsound 0dB"]["auroc"][w]["value"] for w in ("previous", "robust"))
    return fig, (f"Обучение на шуме помогает там, где он мешает: ZCHSound при 0 дБ (шум так же громок, как сердце) AUROC {comma(a, 3)} → {comma(b, 3)}. "
                 "Шум для проверки в обучении не участвовал. Отрезки: 95% доверительные интервалы.")


def winners():
    """The official metric of PhysioNet 2022 on our locked test next to the winner's on the hidden one."""
    big, served = read(RUNS / "challenge/children_m2d_zoom.json"), read(RUNS / "challenge/robust_robust_student.json")
    win = served["challenge_test_winners"]["murmur"]
    rows = [("большая модель", big["locked_test"]["murmur_weighted_accuracy"], TEACHER), ("сеть на сервере", served["locked_test"]["murmur_weighted_accuracy"], SERVED)]
    fig, ax = plt.subplots(figsize=(6.3, 2.0))
    for y, (name, v, color) in enumerate(reversed(rows)):
        ax.hlines(y, *v["ci95"], color=color, lw=2)
        ax.plot(v["value"], y, "o", color=color, ms=9, mec="white", mew=1.5)
        ax.text(v["value"], y + 0.2, comma(v["value"], 3), ha="center", va="bottom", color=INK,
                bbox={"fc": "white", "ec": "none", "pad": 1.5})
    ax.axvline(win["weighted_accuracy"], color=INK2, lw=1.2, ls=(0, (5, 3)), zorder=1)
    ax.text(win["weighted_accuracy"] - 0.004, 1.62, f"1-е место конкурса ({win['team']}): {comma(win['weighted_accuracy'], 3)}", color=INK2, ha="right", va="center")
    ax.set_yticks(range(2), [r[0] for r in reversed(rows)], color=INK, fontsize=10); ax.set(ylim=(-0.5, 1.85), xlim=(0.66, 0.94), xlabel="Шум: weighted accuracy по формуле PhysioNet 2022")
    ax.grid(axis="y", visible=False); ax.spines["left"].set_visible(False); ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: comma(v, 2)))
    n = served["children"]["locked_test"]
    return fig, (f"Признак «шум»: наши сети на уровне победителя конкурса PhysioNet 2022. Дети разные: у нас {n} ребёнка закрытого теста, у конкурса скрытый "
                 "тест, который не опубликован. Поэтому верно «на уровне», а не «лучше». Отрезки: 95% доверительные интервалы.")


def heart():
    """One heartbeat of a healthy child and of a child with a murmur, as the segmentation heard them."""
    d = read(RUNS / "beats_demo.json")
    fig, axes = plt.subplots(1, 2, figsize=(6.3, 2.5), sharey=True)
    for ax, key, name in ((axes[0], "child-healthy_MV", "Здоровый ребёнок"), (axes[1], "child-murmur_MV", "Ребёнок с шумом")):
        c = d[key]; y = np.array(c["curve"]); t = np.linspace(0, c["cycle_ms"], len(y)); mid = (np.arange(len(y) - 1) + 0.5) / (len(y) - 1)
        tone = (mid < c["s1_end"]) | ((mid > c["s2_start"]) & (mid < c["s2_end"])); m = np.array(c["murmur"]); hot = ~tone & ((m[1:] + m[:-1]) / 2 > 0.5)
        for mask, color in ((tone, "#57606B"), (hot, MURMUR), (~tone & ~hot, "#DADCDF")):
            cut = np.flatnonzero(np.diff(np.r_[0, mask.astype(int), 0]))
            for a, b in zip(cut[::2], cut[1::2]):
                ax.fill_between(t[a:b + 1], y[a:b + 1], color=color, lw=0)
        for a, b, s in ((0, c["s1_end"], "I тон"), (c["s2_start"], c["s2_end"], "II тон")):
            ax.text((a + b) / 2 * c["cycle_ms"], 1.05, s, ha="center", color=INK)
        if hot.any():
            ax.text(float(np.mean(mid[hot])) * c["cycle_ms"], y[1:][hot].max() + 0.05, "шум", ha="center", color=INK)
        ax.set(title=f"{name}, среднее по {c['beats']} ударам", xlabel="время от начала удара, мс", ylim=(0, 1.18), xlim=(0, c["cycle_ms"])); ax.title.set(fontsize=10)
        ax.grid(False); ax.set_yticks([])
        ax.spines["left"].set_visible(False)
    axes[0].set_ylabel("громкость")
    return fig, "Один удар сердца, каким его услышала сеть: у здорового между тонами тихо, у ребёнка с пороком там шум. Та же картинка показана в приложении. Записи: CirCor."


FIGURES = {"coverage": coverage, "noise": noise, "winners": winners, "heart": heart}

if __name__ == "__main__":
    names = sys.argv[1:] or list(FIGURES)
    store = OUT / "captions.json"
    captions = read(store) if store.exists() else {}
    for n in names:
        fig, captions[n] = FIGURES[n]()
        fig.tight_layout()
        fig.savefig(OUT / f"{n}.png", dpi=300); fig.savefig(OUT / f"{n}.svg"); plt.close(fig)
        print(n, "|", captions[n])
    store.write_text(json.dumps(captions, ensure_ascii=False, indent=1) + "\n", encoding="utf-8", newline="\n")
