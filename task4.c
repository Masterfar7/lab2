#include <math.h>
#include <omp.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

#define MCG_MASK ((UINT64_C(1) << 59) - 1)
#define MCG_FACTOR UINT64_C(302875106592253)
#define SOBOL_BITS 52

static uint64_t McgSkip(uint64_t steps) {
    uint64_t state = 777, factor = MCG_FACTOR;
    while (steps) {
        if (steps & 1) state = (state * factor) & MCG_MASK;
        factor = (factor * factor) & MCG_MASK;
        steps >>= 1;
    }
    return state;
}

static uint64_t SobolPoint(uint64_t index) {
    uint64_t gray = index ^ (index >> 1), point = 0;
    for (int bit = 0; gray; bit++, gray >>= 1)
        if (gray & 1) point ^= UINT64_C(1) << (SOBOL_BITS - 1 - bit);
    return point;
}

static uint64_t SobolNext(uint64_t point, uint64_t index) {
    int bit = 0;
    while (!(index & 1)) {
        index >>= 1;
        bit++;
    }
    return point ^ (UINT64_C(1) << (SOBOL_BITS - 1 - bit));
}

/* Схема Горнера: коэффициенты от старшей степени к младшей. */
static inline double Horner5(const double c[5], double x) {
    double value = c[0] * x + c[1];
    value = value * x + c[2];
    value = value * x + c[3];
    return value * x + c[4];
}

static inline double Horner6(const double c[6], double x) {
    return Horner5(c, x) * x + c[5];
}

/* Рациональная аппроксимация обратной функции нормального распределения. */
static double NormalQuantile(double p) {
    static const double a[] = {-39.69683028665376, 220.9460984245205, -275.9285104469687,
                               138.3577518672690, -30.66479806614716, 2.506628277459239};
    static const double b[] = {-54.47609879822406, 161.5858368580409, -155.6989798598866,
                                66.80131188771972, -13.28068155288572, 1};
    static const double c[] = {-0.007784894002430293, -0.3223964580411365, -2.400758277161838,
                               -2.549732539343734, 4.374664141464968, 2.938163982698783};
    static const double d[] = {0.007784695709041462, 0.3224671290700398,
                                2.445134137142996, 3.754408661907416, 1};
    if (p < 0.02425 || p > 0.97575) {
        int lower = p < 0.5;
        double q = sqrt(-2 * log(lower ? p : 1 - p));
        double x = Horner6(c, q) / Horner5(d, q);
        return lower ? x : -x;
    }
    double q = p - 0.5, z = q*q;
    return q * Horner6(a, z) / Horner6(b, z);
}

static double BlackScholes(double s, double k, double r, double sigma, double t) {
    double v = sigma * sqrt(t), strike = k * exp(-r*t);
    if (v == 0) return fmax(s - strike, 0);
    double d1 = (log(s) - log(k) + r*t) / v + 0.5*v;
    double d2 = d1 - v;
    return 0.5 * (s * erfc(-d1 / sqrt(2.0)) - strike * erfc(-d2 / sqrt(2.0)));
}

static double MonteCarlo(long long n, int threads, int sobol, double s,
                         double k, double r, double sigma, double t) {
    double drift = (r - 0.5*sigma*sigma)*t;
    double volatility = sigma * sqrt(t), sum = 0;

    #pragma omp parallel num_threads(threads) default(none) \
        shared(n, sobol, s, k, drift, volatility) reduction(+:sum)
    {
        int rank = omp_get_thread_num(), count = omp_get_num_threads();
        long long first = n*rank/count, last = n*(rank + 1)/count;
        uint64_t state = sobol ? SobolPoint(first) : McgSkip(first);

        for (long long i = first; i < last; i++) {
            uint64_t bits;
            if (sobol) {
                bits = state;
                state = SobolNext(state, (uint64_t)i + 1);
            } else {
                state = (state * MCG_FACTOR) & MCG_MASK;
                bits = state >> (59 - SOBOL_BITS);
            }
            double p = (bits + 0.5) / (double)(UINT64_C(1) << SOBOL_BITS);
            double price = s * exp(drift + volatility * NormalQuantile(p));
            if (price > k) sum += price - k;
        }
    }
    return exp(-r*t)*sum/n;
}

int main(int argc, char **argv) {
    long long n = argc > 1 ? atoll(argv[1]) : 262144;
    int threads = argc > 2 ? atoi(argv[2]) : 4;
    double s = argc > 3 ? atof(argv[3]) : 100;
    double k = argc > 4 ? atof(argv[4]) : 100;
    double r = argc > 5 ? atof(argv[5]) : 0.05;
    double sigma = argc > 6 ? atof(argv[6]) : 0.20;
    double t = argc > 7 ? atof(argv[7]) : 1;
    if (argc > 8 || n < 1 || n > 1000000000LL || threads < 1 || threads > 256
        || !isfinite(s) || s <= 0 || !isfinite(k) || k <= 0 || !isfinite(r)
        || !isfinite(sigma) || sigma < 0 || !isfinite(t) || t < 0) {
        fprintf(stderr, "Usage: task4 [N] [threads] [S0] [K] [r] [sigma] [T]\n");
        return EXIT_FAILURE;
    }
    omp_set_dynamic(0);
    double exact = BlackScholes(s, k, r, sigma, t);
    printf("samples,threads,generator,seconds,estimate,black_scholes,abs_error\n");
    for (int sobol = 0; sobol <= 1; sobol++) {
        double start = omp_get_wtime();
        double estimate = MonteCarlo(n, threads, sobol, s, k, r, sigma, t);
        double seconds = omp_get_wtime() - start;
        if (!isfinite(estimate) || !isfinite(exact)) return EXIT_FAILURE;
        printf("%lld,%d,%s,%.9f,%.12g,%.12g,%.12g\n",
               n, threads, sobol ? "Sobol" : "MCG59", seconds, estimate,
               exact, fabs(estimate - exact));
    }
    return EXIT_SUCCESS;
}
