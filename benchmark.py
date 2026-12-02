"""Run as python3 benchmark.py ./task3 ./task4."""
import csv
import io
import json
import platform
import statistics
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
THREADS = (1, 2, 4, 8)


def run(exe, args):
    command = [str(Path(exe).resolve()), *map(str, args)]
    return list(csv.DictReader(io.StringIO(subprocess.check_output(command, text=True))))


def measure(exe, cases):
    for args in cases:
        baseline = {}
        for p in THREADS:
            for runs in zip(*(run(exe, (*args, p)) for _ in range(3))):
                row = runs[0]
                seconds = statistics.median(float(r["seconds"]) for r in runs)
                key = row.get("generator")
                if key is None:
                    assert float(row["max_residual"]) < 5e-6
                    result = (row["iterations"], row["max_error"], row["max_residual"])
                else:
                    assert abs(float(row["black_scholes"]) - 10.4505835721856) < 1e-9
                    result = float(row["estimate"])
                if p == 1:
                    baseline[key] = seconds, result
                base_seconds, reference = baseline[key]
                if p != 1:
                    if key is None:
                        assert result == reference
                    else:
                        assert abs(result - reference) < 1e-8
                speedup = base_seconds / seconds
                row.update(seconds=seconds, speedup=speedup, efficiency=speedup / p)
                yield row


def main():
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    for number, exe, cases in (
        (3, sys.argv[1], [(n, 12) for n in (32, 64, 96)]),
        (4, sys.argv[2], [(n,) for n in (16384, 262144, 2097152)]),
    ):
        rows = list(measure(exe, cases))
        with (ROOT / f"task{number}_measurements.csv").open("w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=rows[0])
            writer.writeheader()
            writer.writerows(rows)
        print(f"Task {number}: {len(rows)} rows verified.")
    (ROOT / "environment.json").write_text(json.dumps(platform.platform()), encoding="utf-8")


if __name__ == "__main__":
    main()
