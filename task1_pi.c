#include <omp.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

#define BLOCK ((size_t)1 << 16)
#define GAMMA 0x9E3779B97F4A7C15ULL

static inline double mind(double a, double b) { return a < b ? a : b; }

static inline uint64_t mix(uint64_t z) {
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

typedef struct { uint64_t s; } Rng;

static inline void rngInit(Rng* r, uint64_t seed) { r->s = mix(seed + GAMMA); }
static inline uint64_t rngNext(Rng* r) {
    r->s += GAMMA;
    return mix(r->s);
}
static inline double rngUni(Rng* r) {
    return (double)(rngNext(r) >> 11) * (1.0 / 9007199254740992.0);
}

static int threadList(int* t) {
    int m = omp_get_max_threads(), c = 0;
    for (int p = 1; p < m; p *= 2) t[c++] = p;
    t[c++] = m;
    return c;
}

static double piMC(uint64_t n, int threads, uint64_t seed) {
    long long blocks = (long long)((n + BLOCK - 1) / BLOCK);
    uint64_t hits = 0;
#pragma omp parallel for num_threads(threads) reduction(+ : hits) schedule(static)
    for (long long b = 0; b < blocks; ++b) {
        Rng r;
        rngInit(&r, seed + (uint64_t)b);
        uint64_t cnt = n - (uint64_t)b * BLOCK;
        if (cnt > BLOCK) cnt = BLOCK;
        uint64_t local = 0;
        for (uint64_t i = 0; i < cnt; ++i) {
            double x = 2.0 * rngUni(&r) - 1.0;
            double y = 2.0 * rngUni(&r) - 1.0;
            if (x * x + y * y <= 1.0) ++local;
        }
        hits += local;
    }
    return 4.0 * (double)hits / (double)n;
}

static void benchPi(const uint64_t* ns, int cnt) {
    int tl[64];
    int nt = threadList(tl);
    printf("task,dist,n,threads,time,speedup,efficiency,result,ok\n");
    for (int k = 0; k < cnt; ++k) {
        uint64_t n = ns[k];
        double t1 = 0;
        for (int i = 0; i < nt; ++i) {
            int p = tl[i];
            double best = 1e300, res = 0;
            for (int rep = 0; rep < 3; ++rep) {
                double t0 = omp_get_wtime();
                res = piMC(n, p, 12345);
                best = mind(best, omp_get_wtime() - t0);
            }
            if (p == 1) t1 = best;
            printf("pi,-,%llu,%d,%.6f,%.3f,%.3f,%.8f,-\n", (unsigned long long)n, p, best,
                   t1 / best, t1 / best / p, res);
        }
    }
}

int main(int argc, char** argv) {
    uint64_t def[3] = {1000000ULL, 10000000ULL, 100000000ULL};
    if (argc > 1) {
        uint64_t* ns = (uint64_t*)malloc((size_t)(argc - 1) * sizeof(uint64_t));
        for (int i = 1; i < argc; ++i) ns[i - 1] = strtoull(argv[i], NULL, 10);
        benchPi(ns, argc - 1);
        free(ns);
    } else {
        benchPi(def, 3);
    }
    return 0;
}
