"""Графики и визуализация для лабораторной №2.

  python plot.py bench results.csv          - время, ускорение, эффективность
  python plot.py hull in.txt out.txt        - картинка оболочки + проверка
"""
import csv
import sys
from collections import defaultdict

import matplotlib.pyplot as plt
import numpy as np


def plot_bench(path):
    groups = defaultdict(list)
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            groups[(r["task"], r["dist"], int(r["n"]))].append(
                (int(r["threads"]), float(r["time"]), float(r["speedup"]), float(r["efficiency"]))
            )
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.5))
    maxp = 1
    for (task, dist, n), rows in sorted(groups.items()):
        rows.sort()
        p = [r[0] for r in rows]
        maxp = max(maxp, max(p))
        label = f"{task} {dist} n={n:,}".replace("-", "").strip()
        ax[0].plot(p, [r[1] for r in rows], "o-", label=label)
        ax[1].plot(p, [r[2] for r in rows], "o-", label=label)
        ax[2].plot(p, [r[3] for r in rows], "o-", label=label)
    ax[1].plot([1, maxp], [1, maxp], "k--", label="идеальное")
    ax[2].axhline(1.0, color="k", linestyle="--")
    for a, t in zip(ax, ["Время, с", "Ускорение", "Эффективность"]):
        a.set_xlabel("Число потоков")
        a.set_title(t)
        a.grid(True)
    ax[0].set_yscale("log")
    ax[1].legend(fontsize=7)
    plt.tight_layout()
    plt.savefig("bench.png", dpi=150)
    plt.show()


def plot_hull(inp, out):
    pts = np.loadtxt(inp, skiprows=1, max_rows=500000)  # первые 500 тыс. точек
    hull = np.loadtxt(out, skiprows=1).reshape(-1, 2)

    # Проверка: обход против часовой стрелки и все точки внутри многоугольника.
    nxt = np.roll(hull, -1, axis=0)
    area = 0.5 * np.sum(hull[:, 0] * nxt[:, 1] - nxt[:, 0] * hull[:, 1])
    ok = area > 0 or len(hull) < 3
    if len(hull) >= 3:
        for a, b in zip(hull, nxt):
            c = (b[0] - a[0]) * (pts[:, 1] - a[1]) - (b[1] - a[1]) * (pts[:, 0] - a[0])
            ok = ok and bool(np.all(c >= -1e-9))
    print("оболочка корректна (против часовой, все точки внутри):", ok)

    plt.figure(figsize=(7, 7))
    plt.scatter(pts[:, 0], pts[:, 1], s=1, c="lightgray")
    closed = np.vstack([hull, hull[:1]])
    plt.plot(closed[:, 0], closed[:, 1], "r-", lw=1.5)
    plt.scatter(hull[:, 0], hull[:, 1], c="red", s=12, zorder=3)
    plt.axis("equal")
    plt.title(f"Выпуклая оболочка: {len(hull)} вершин")
    plt.savefig("hull.png", dpi=150)
    plt.show()


if __name__ == "__main__":
    if len(sys.argv) >= 3 and sys.argv[1] == "bench":
        plot_bench(sys.argv[2])
    elif len(sys.argv) >= 4 and sys.argv[1] == "hull":
        plot_hull(sys.argv[2], sys.argv[3])
    else:
        print(__doc__)
