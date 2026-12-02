# Лабораторная № 2, задания 3 и 4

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
