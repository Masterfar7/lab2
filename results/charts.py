"""Run with Python 3 and matplotlib to rebuild README figures from these CSVs."""
import csv
from pathlib import Path
import matplotlib.pyplot as plt

root = Path(__file__).parent
THREADS = (1, 2, 4, 8)
POSITIONS = range(len(THREADS))
METRICS = (
    ("seconds", "Время, мс · лог. шкала"),
    ("speedup", "Ускорение, ×"),
    ("efficiency", "Эффективность"),
)


def read(name):
    with (root / (name + ".csv")).open() as f:
        return list(csv.DictReader(f))


def draw(name, groups):
    fig, axes = plt.subplots(1, len(METRICS), figsize=(12, 3.65))
    fig.subplots_adjust(left=.06, right=.985, bottom=.31, top=.86, wspace=.28)
    for (label, rows), color, marker in zip(groups.items(), ["#1565b8", "#c64916", "#00816a"], "os^"):
        assert tuple(int(r["threads"]) for r in rows) == THREADS
        for ax, (key, _) in zip(axes, METRICS):
            values = [float(r.get(key) or r["time"]) for r in rows]
            if key == "seconds":
                values = [v * 1000 for v in values]
            ax.plot(POSITIONS, values, color=color, marker=marker, lw=2, label=label)
    for ax, (key, title) in zip(axes, METRICS):
        ax.set_title(title, fontsize=13, pad=10)
        ax.set_xticks(POSITIONS, THREADS)
        ax.set_xlabel("Потоки")
        ax.grid(alpha=.22)
        ax.spines[["top", "right"]].set_visible(False)
        if key == "seconds":
            ax.set_yscale("log")
        else:
            ax.set_ylim(bottom=0)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center",
               ncol=len(groups), frameon=False, fontsize=12)
    fig.savefig(root / (name + ".png"), dpi=160)
    plt.close(fig)


def series(rows, key):
    return {f"{int(n):,}".replace(",", " "): [r for r in rows if r[key] == n]
            for n in sorted({r[key] for r in rows}, key=int)}


draw("pi", series(read("pi"), "n"))
draw("hull", {"Квадрат": read("square"), "Круг": read("disk")})
draw("grid", series(read("task3_measurements"), "grid"))
options = read("task4_measurements")
for generator in ("MCG59", "Sobol"):
    data = [r for r in options if r["generator"] == generator]
    draw(generator, series(data, "samples"))
