"""Build a standalone HTML report using Python's standard library."""
import csv
import html
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parent
COLORS = ("#1d4ed8", "#0f766e", "#c2410c")


def load(task):
    with (ROOT / f"task{task}_measurements.csv").open(encoding="utf-8") as file:
        return list(csv.DictReader(file))


def plot(title, xlabel, lines, log=False):
    xs = sorted({x for _, points in lines for x, _ in points})
    scale = (lambda value: math.log10(max(value, 1e-16))) if log else float
    ys = [scale(y) for _, points in lines for _, y in points]
    low = math.floor(min(ys)) if log else 0
    high = max(low + 1, math.ceil(max(ys))) if log else max(ys)*1.1
    xpos = {x: 80 + 350*i/max(1, len(xs)-1) for i, x in enumerate(xs)}

    def ypos(y):
        return 220 - 194*(y-low)/(high-low)

    body = []
    for tick in range(5):
        value = low + (high-low)*tick/4
        y = ypos(value)
        label = 10**value if log else value
        body.append(f'<path d="M 80 {y:.2f} H 430" stroke="#dde5ef"/>'
                    f'<text x="72" y="{y+4:.2f}" text-anchor="end">{label:.2g}</text>')
    for x, pos in xpos.items():
        body.append(f'<text x="{pos}" y="242" text-anchor="middle">{x}</text>')
    body.append(f'<text x="255" y="267" text-anchor="middle">{xlabel}</text>')
    for i, (name, points) in enumerate(lines):
        color = COLORS[i]
        coords = [(xpos[x], ypos(scale(y))) for x, y in points]
        path = " ".join(f"{x:.2f},{y:.2f}" for x, y in coords)
        body.append(f'<polyline points="{path}" fill="none" stroke="{color}" stroke-width="2"/>')
        body.extend(f'<circle cx="{x:.2f}" cy="{y:.2f}" r="3" fill="{color}"/>' for x,y in coords)
        body.append(f'<text x="450" y="{45+23*i}" fill="{color}">{name}</text>')
    return (f'<figure><figcaption>{title}</figcaption>'
            f'<svg viewBox="0 0 550 280" role="img" aria-label="{title}">'
            f'{"".join(body)}</svg></figure>')


def metrics(rows, size_key):
    by_size = {}
    for row in rows:
        by_size.setdefault(int(row[size_key]), []).append(row)
    groups = sorted(by_size.items())
    specs = (("seconds", "Время выполнения, с", True),
             ("speedup", "Ускорение", False),
             ("efficiency", "Эффективность", False))
    return "".join(plot(title, "Число потоков", [
        (str(size), [(int(r["threads"]), float(r[key])) for r in group])
        for size, group in groups], log) for key, title, log in specs)


def best(rows, size_key):
    size = max(int(r[size_key]) for r in rows)
    row = min((r for r in rows if int(r[size_key]) == size), key=lambda r: float(r["seconds"]))
    return f'При размере {size} лучший замер получен на {row["threads"]} пот. Ускорение {float(row["speedup"]):.2f}×.'


def main():
    grid, options = load(3), load(4)
    groups = {name: [r for r in options if r["generator"] == name] for name in ("MCG59", "Sobol")}
    accuracy = [(name, [(int(r["samples"]), float(r["abs_error"])) for r in rows if r["threads"] == "1"])
                for name, rows in groups.items()]
    (_, mcg59), (_, sobol) = accuracy
    accuracy_rows = "".join(f"<tr><td>{n}</td><td>{a:.6g}</td><td>{b:.6g}</td></tr>"
                            for (n, a), (_, b) in zip(mcg59, sobol))
    grid_rows = "".join(f'<tr><td>{r["grid"]}</td><td>{r["iterations"]}</td>'
                        f'<td>{float(r["max_error"]):.6g}</td></tr>' for r in grid if r["threads"] == "1")
    sections = "".join(f'<h3>{name}</h3><div class="charts">{metrics(rows, "samples")}</div>'
                       f'<p>{best(rows, "samples")}</p>' for name, rows in groups.items())
    environment = html.escape(json.loads((ROOT / "environment.json").read_text(encoding="utf-8")))
    report = f"""<!doctype html><html lang="ru"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>OpenMP · Задания 3 и 4</title>
<style>
body{{max-width:1100px;margin:36px auto;padding:0 18px;color:#152339;font:16px/1.55 system-ui}}
.charts{{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,340px),1fr));gap:12px}}
figure{{margin:0;border:1px solid #dde5ef;border-radius:8px;padding:10px}}
figcaption{{font-weight:600}}svg{{width:100%;font-size:12px}}table{{border-collapse:collapse;margin:15px 0}}
th,td{{padding:5px 12px;border-bottom:1px solid #dde5ef;text-align:right}}
</style></head><body>
<h1>Лабораторная № 2. OpenMP</h1>
<p>Среда замеров — {environment}. Каждая точка — медиана трёх запусков.
Базовый вариант использует один поток. Ускорение S = T₁/Tₚ, эффективность E = S/p.
Время и абсолютная ошибка показаны на логарифмических шкалах.</p>
<h2>3. Распределение температуры на пластине</h2>
<p>Уравнение Пуассона решается методом Гаусса–Зейделя на сетке. Потоки обрабатывают
блоки одной диагонали параллельно и синхронизируются после каждого фронта.
Для проверки выбрано решение u(x,y) = 20 + sin(πx) sin(πy) и источник
f(x,y) = −2π² sin(πx) sin(πy). Результаты совпали при разном числе потоков.</p>
<div class="charts">{metrics(grid, "grid")}</div>
<table><tr><th>Внутренние узлы по оси</th><th>Итерации</th><th>Максимальная ошибка</th></tr>{grid_rows}</table>
<p>{best(grid, "grid")} При увеличении сетки число узлов и итераций растёт.
Малое число блоков в начале и конце волны и барьеры ограничивают ускорение.</p>
<h2>4. Цена европейского колл-опциона</h2>
<p>Входные параметры S₀ = K = 100, r = 0,05, σ = 0,20 и T = 1.
Формула Блэка–Шоулса даёт {float(options[0]["black_scholes"]):.8f}.
Потоки получают непересекающиеся участки последовательностей MCG59 и Соболя.
Выплаты суммируются через <code>reduction</code>.</p>
{sections}
<div class="charts">{plot("Абсолютная ошибка", "Число итераций", accuracy, True)}</div>
<table><tr><th>Итерации</th><th>Ошибка MCG59</th><th>Ошибка Соболя</th></tr>{accuracy_rows}</table>
<p>На проверенных объёмах Соболь дал меньшую ошибку. Ошибка одного прогона MCG59 может
колебаться при росте числа итераций. Оценки каждого генератора совпали при разном
числе потоков с допуском 10⁻⁸.</p></body></html>"""
    (ROOT / "report.html").write_text(report, encoding="utf-8")


if __name__ == "__main__":
    main()
