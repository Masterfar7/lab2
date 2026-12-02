# Лабораторная № 2 OPENMP

## задания 1 и 2

**Запуск**
Задача 1 (число π методом Монте-Карло). Без аргументов прогоняется набор
1e6, 1e7, 1e8, иначе — по переданным N:

```bash
./task1_pi              # бенчмарк по умолчанию
./task1_pi 100000000    # один размер
```

Задача 2 (выпуклая оболочка). Три режима:

```bash
./task2_hull gen 1000000 square points.txt    # сгенерировать точки
./task2_hull hull points.txt hull.txt 8       # построить оболочку (8 потоков)
./task2_hull bench 1000000 disk               # бенчмарк + проверка
```
square — равномерно в квадрате [-1,1]², disk — равномерно в единичном
круге. В режиме hull число потоков необязательно (по умолчанию —
omp_get_max_threads()).

**Число потоков**
Оба бенчмарка сами перебирают 1, 2, 4, … , omp_get_max_threads() и печатают
CSV с колонками task,dist,n,threads,time,speedup,efficiency,result,ok.
По умолчанию OpenMP на macOS может ограничить число потоков числом
производительных ядер. Чтобы использовать все (включая efficiency-ядра) или
наоборот ограничить, задайте переменную окружения:

```bash
OMP_NUM_THREADS=8 ./task2_hull bench 1000000 disk
OMP_PROC_BIND=true OMP_PLACES=cores ./task1_pi 100000000
```
## задания 3 и 4

Откройте терминал WSL в папке с распакованным архивом. Для сборки нужны GCC
с OpenMP и Python 3. В Ubuntu их можно установить командой
`sudo apt update && sudo apt install build-essential python3`.

```bash
gcc -std=c11 -O2 -Wall -Wextra -fopenmp task3.c -lm -o task3 &&
gcc -std=c11 -O2 -Wall -Wextra -fopenmp task4.c -lm -o task4 &&
python3 benchmark.py ./task3 ./task4 &&
python3 plot_results.py
```

Откройте обновлённый `report.html` в браузере. В WSL можно открыть текущую
папку в Проводнике командой `explorer.exe .`. Скрипты не требуют установки
дополнительных пакетов Python.

Отдельный запуск задачи 3 — `./task3 96 12 4` (сетка, блок, потоки).
Задача 4 — `./task4 262144 4 100 100 0.05 0.20 1` (итерации, потоки,
начальная цена акции, страйк, ставка, волатильность, срок в годах).
