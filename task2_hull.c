#include <omp.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct { double x, y; } Pt;
typedef struct { Pt *lo, *up; size_t nlo, nup; } Hull;

#define BLOCK ((size_t)1 << 16)
#define GAMMA 0x9E3779B97F4A7C15ULL

static inline int lexLess(Pt a, Pt b) {
    return a.x < b.x || (a.x == b.x && a.y < b.y);
}
static inline int lexEq(Pt a, Pt b) {
    return a.x == b.x && a.y == b.y;
}
static inline double cross(Pt o, Pt a, Pt b) {
    return (a.x - o.x) * (b.y - o.y) - (a.y - o.y) * (b.x - o.x);
}
static int cmpPt(const void* pa, const void* pb) {
    const Pt* a = (const Pt*)pa;
    const Pt* b = (const Pt*)pb;
    if (lexLess(*a, *b)) return -1;
    if (lexLess(*b, *a)) return 1;
    return 0;
}
static inline size_t maxz(size_t a, size_t b) { return a > b ? a : b; }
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

static size_t chain(Pt* p, size_t n, int upper) {
    size_t k = 0;
    for (size_t i = 0; i < n; ++i) {
        Pt q = p[i];
        while (k >= 2) {
            double c = cross(p[k - 2], p[k - 1], q);
            if (upper ? c >= 0 : c <= 0) --k;
            else break;
        }
        p[k++] = q;
    }
    return k;
}

static Pt* finish(Pt* buf, size_t n, int upper, size_t* outN) {
    size_t k = chain(buf, n, upper);
    Pt* r = (Pt*)malloc(k * sizeof(Pt));
    memcpy(r, buf, k * sizeof(Pt));
    *outN = k;
    return r;
}

static Hull baseHull(const Pt* p, size_t n) {
    Hull h;
    Pt* buf = (Pt*)malloc(n * sizeof(Pt));
    memcpy(buf, p, n * sizeof(Pt));
    h.lo = finish(buf, n, 0, &h.nlo);
    memcpy(buf, p, n * sizeof(Pt));
    h.up = finish(buf, n, 1, &h.nup);
    free(buf);
    return h;
}

static Pt* concatFinish(const Pt* a, size_t na, const Pt* b, size_t nb, int upper, size_t* outN) {
    Pt* buf = (Pt*)malloc((na + nb) * sizeof(Pt));
    memcpy(buf, a, na * sizeof(Pt));
    memcpy(buf + na, b, nb * sizeof(Pt));
    Pt* r = finish(buf, na + nb, upper, outN);
    free(buf);
    return r;
}

static Hull mergeHull(Hull A, Hull B) {
    Hull h;
    h.lo = concatFinish(A.lo, A.nlo, B.lo, B.nlo, 0, &h.nlo);
    h.up = concatFinish(A.up, A.nup, B.up, B.nup, 1, &h.nup);
    free(A.lo);
    free(A.up);
    free(B.lo);
    free(B.up);
    return h;
}

static Hull buildHull(const Pt* p, size_t n, size_t grain) {
    if (n <= grain) return baseHull(p, n);
    size_t m = n / 2;
    Hull L, R;
#pragma omp task shared(L)
    L = buildHull(p, m, grain);
    R = buildHull(p + m, n - m, grain);
#pragma omp taskwait
    return mergeHull(L, R);
}

static void parSort(Pt* a, Pt* tmp, size_t n, size_t grain) {
    if (n <= grain) {
        qsort(a, n, sizeof(Pt), cmpPt);
        return;
    }
    size_t m = n / 2;
#pragma omp task
    parSort(a, tmp, m, grain);
    parSort(a + m, tmp + m, n - m, grain);
#pragma omp taskwait
    size_t i = 0, j = m, k = 0;
    while (i < m && j < n) tmp[k++] = lexLess(a[j], a[i]) ? a[j++] : a[i++];
    while (i < m) tmp[k++] = a[i++];
    while (j < n) tmp[k++] = a[j++];
    memcpy(a, tmp, n * sizeof(Pt));
}

static Pt* assemble(const Hull* h, size_t* outN) {
    size_t extra = h->nup > 2 ? h->nup - 2 : 0;
    Pt* r = (Pt*)malloc((h->nlo + extra) * sizeof(Pt));
    memcpy(r, h->lo, h->nlo * sizeof(Pt));
    size_t k = h->nlo;
    for (long i = (long)h->nup - 2; i >= 1; --i) r[k++] = h->up[i];
    *outN = k;
    return r;
}

static Pt* computeHull(Pt* pts, size_t n, int threads, size_t* outN) {
    if (n == 0) {
        *outN = 0;
        return NULL;
    }
    Pt* tmp = (Pt*)malloc(n * sizeof(Pt));
    Hull h;
#pragma omp parallel num_threads(threads)
#pragma omp single
    {
        parSort(pts, tmp, n, maxz((size_t)1 << 15, n / ((size_t)threads * 4)));
        size_t m = 0;
        for (size_t i = 0; i < n; ++i)
            if (m == 0 || !lexEq(pts[m - 1], pts[i])) pts[m++] = pts[i];
        h = buildHull(pts, m, maxz((size_t)1 << 12, m / ((size_t)threads * 8)));
    }
    free(tmp);
    Pt* r = assemble(&h, outN);
    free(h.lo);
    free(h.up);
    return r;
}

static void genPoints(Pt* p, size_t n, int dist, uint64_t seed) {
    long long blocks = (long long)((n + BLOCK - 1) / BLOCK);
#pragma omp parallel for schedule(static)
    for (long long b = 0; b < blocks; ++b) {
        Rng r;
        rngInit(&r, seed + (uint64_t)b);
        size_t lo = (size_t)b * BLOCK, hi = lo + BLOCK;
        if (hi > n) hi = n;
        for (size_t i = lo; i < hi; ++i) {
            if (dist == 0) {
                p[i].x = 2.0 * rngUni(&r) - 1.0;
                p[i].y = 2.0 * rngUni(&r) - 1.0;
            } else {
                double rad = sqrt(rngUni(&r));
                double t = 6.283185307179586 * rngUni(&r);
                p[i].x = rad * cos(t);
                p[i].y = rad * sin(t);
            }
        }
    }
}

static Pt* readPoints(const char* path, size_t* outN) {
    FILE* f = fopen(path, "rb");
    if (!f) return NULL;
    fseek(f, 0, SEEK_END);
    long sz = ftell(f);
    fseek(f, 0, SEEK_SET);
    char* buf = (char*)malloc((size_t)sz + 1);
    if (!buf) {
        fclose(f);
        return NULL;
    }
    size_t got = fread(buf, 1, (size_t)sz, f);
    fclose(f);
    buf[got] = 0;
    char* c = buf;
    char* e = c;
    size_t n = (size_t)strtoull(c, &e, 10);
    c = e;
    Pt* pts = (Pt*)malloc((n ? n : 1) * sizeof(Pt));
    size_t cnt = 0;
    for (size_t i = 0; i < n; ++i) {
        double x = strtod(c, &e);
        if (e == c) break;
        c = e;
        double y = strtod(c, &e);
        if (e == c) break;
        c = e;
        pts[cnt].x = x;
        pts[cnt].y = y;
        ++cnt;
    }
    free(buf);
    *outN = cnt;
    return pts;
}

static void writeHull(const char* path, const Pt* h, size_t n) {
    FILE* f = fopen(path, "w");
    if (!f) return;
    fprintf(f, "%zu\n", n);
    for (size_t i = 0; i < n; ++i) fprintf(f, "%.10g %.10g\n", h[i].x, h[i].y);
    fclose(f);
}

static int same(const Pt* a, size_t na, const Pt* b, size_t nb) {
    if (na != nb) return 0;
    for (size_t i = 0; i < na; ++i)
        if (!lexEq(a[i], b[i])) return 0;
    return 1;
}

static void benchHull(size_t n, int dist) {
    Pt* orig = (Pt*)malloc(n * sizeof(Pt));
    Pt* ref = (Pt*)malloc(n * sizeof(Pt));
    genPoints(orig, n, dist, 12345);
    memcpy(ref, orig, n * sizeof(Pt));
    qsort(ref, n, sizeof(Pt), cmpPt);
    size_t m = 0;
    for (size_t i = 0; i < n; ++i)
        if (m == 0 || !lexEq(ref[m - 1], ref[i])) ref[m++] = ref[i];
    Hull rh = baseHull(ref, m);
    size_t refN;
    Pt* refHull = assemble(&rh, &refN);
    free(rh.lo);
    free(rh.up);
    free(ref);

    int tl[64];
    int nt = threadList(tl);
    printf("task,dist,n,threads,time,speedup,efficiency,result,ok\n");
    double t1 = 0;
    for (int i = 0; i < nt; ++i) {
        int p = tl[i];
        double best = 1e300;
        int ok = 1;
        size_t sz = 0;
        for (int rep = 0; rep < 3; ++rep) {
            Pt* w = (Pt*)malloc(n * sizeof(Pt));
            memcpy(w, orig, n * sizeof(Pt));
            double t0 = omp_get_wtime();
            Pt* r = computeHull(w, n, p, &sz);
            double t = omp_get_wtime() - t0;
            best = mind(best, t);
            if (!same(r, sz, refHull, refN)) ok = 0;
            free(r);
            free(w);
        }
        if (p == 1) t1 = best;
        printf("hull,%s,%zu,%d,%.6f,%.3f,%.3f,%zu,%d\n", dist ? "disk" : "square", n, p, best,
               t1 / best, t1 / best / p, sz, ok);
    }
    free(refHull);
    free(orig);
}

static void genFile(size_t n, int dist, const char* path) {
    Pt* p = (Pt*)malloc(n * sizeof(Pt));
    genPoints(p, n, dist, 777);
    FILE* f = fopen(path, "w");
    if (f) {
        setvbuf(f, NULL, _IOFBF, 1 << 20);
        fprintf(f, "%zu\n", n);
        for (size_t i = 0; i < n; ++i) fprintf(f, "%.10g %.10g\n", p[i].x, p[i].y);
        fclose(f);
    }
    free(p);
}

static int usage(void) {
    fprintf(stderr,
            "usage:\n"
            "  task2_hull gen N square|disk file\n"
            "  task2_hull hull in.txt out.txt [threads]\n"
            "  task2_hull bench N square|disk\n");
    return 1;
}

int main(int argc, char** argv) {
    if (argc < 2) return usage();
    if (strcmp(argv[1], "gen") == 0 && argc >= 5) {
        genFile((size_t)strtoull(argv[2], NULL, 10), strcmp(argv[3], "disk") == 0, argv[4]);
    } else if (strcmp(argv[1], "hull") == 0 && argc >= 4) {
        int threads = argc >= 5 ? atoi(argv[4]) : omp_get_max_threads();
        size_t n = 0;
        Pt* pts = readPoints(argv[2], &n);
        if (!pts) {
            fprintf(stderr, "cannot open %s\n", argv[2]);
            return 1;
        }
        size_t hn = 0;
        double t0 = omp_get_wtime();
        Pt* h = computeHull(pts, n, threads, &hn);
        fprintf(stderr, "threads=%d time=%.4f s hull=%zu\n", threads, omp_get_wtime() - t0, hn);
        writeHull(argv[3], h, hn);
        free(h);
        free(pts);
    } else if (strcmp(argv[1], "bench") == 0 && argc >= 4) {
        benchHull((size_t)strtoull(argv[2], NULL, 10), strcmp(argv[3], "disk") == 0);
    } else {
        return usage();
    }
    return 0;
}
