#include <math.h>
#include <omp.h>
#include <stdio.h>
#include <stdlib.h>

#define PI 3.14159265358979323846
#define TOL 1e-10
#define MAX_ITERATIONS 100000

static inline double NeighborSum(const double *u, size_t k, int stride) {
    return u[k-stride] + u[k+stride] + u[k-1] + u[k+1];
}

static int Solve(double *u, const double *rhs, int n, int block, int threads) {
    int stride = n + 2, blocks = (n + block - 1) / block;
    int iterations = 0, done = 0;
    double change = 0;

    #pragma omp parallel num_threads(threads) default(none) \
        shared(u, rhs, n, block, stride, blocks, iterations, done, change)
    {
        while (!done) {
            double local_change = 0;
            for (int d = 0; d < 2 * blocks - 1; d++) {
                int first = d < blocks ? 0 : d - blocks + 1;
                int last = d < blocks ? d : blocks - 1;

                /* Барьер omp for завершает диагональ перед следующим фронтом. */
                #pragma omp for schedule(static)
                for (int row = first; row <= last; row++) {
                    int col = d - row;
                    int i_end = (row + 1) * block;
                    int j_end = (col + 1) * block;
                    if (i_end > n) i_end = n;
                    if (j_end > n) j_end = n;
                    for (int i = row * block + 1; i <= i_end; i++)
                        for (int j = col * block + 1; j <= j_end; j++) {
                            size_t k = (size_t)i * stride + j;
                            double next = 0.25 * (NeighborSum(u, k, stride) - rhs[k]);
                            double delta = fabs(next - u[k]);
                            u[k] = next;
                            if (delta > local_change) local_change = delta;
                        }
                }
            }
            #pragma omp critical
            {
                if (local_change > change) change = local_change;
            }
            #pragma omp barrier
            #pragma omp single
            {
                iterations++;
                done = change < TOL || iterations >= MAX_ITERATIONS;
                change = 0;
            }
        }
    }
    return iterations;
}

int main(int argc, char **argv) {
    int n = argc > 1 ? atoi(argv[1]) : 96;
    int block = argc > 2 ? atoi(argv[2]) : 12;
    int threads = argc > 3 ? atoi(argv[3]) : 4;
    if (argc > 4 || n < 1 || n > 1024 || block < 1 || block > n
        || threads < 1 || threads > 256) {
        fprintf(stderr, "Usage: task3 [grid] [block] [threads]\n");
        return EXIT_FAILURE;
    }

    int stride = n + 2;
    size_t cells = (size_t)stride * stride;
    double *u = malloc(cells * sizeof(*u));
    double *rhs = malloc(cells * sizeof(*rhs));
    if (!u || !rhs) {
        free(u);
        free(rhs);
        return EXIT_FAILURE;
    }

    double h = 1.0 / (n + 1);
    for (int i = 0; i < stride; i++)
        for (int j = 0; j < stride; j++) {
            size_t k = (size_t)i * stride + j;
            u[k] = 20.0;
            rhs[k] = -2 * PI * PI * h * h * sin(PI*i*h) * sin(PI*j*h);
        }

    omp_set_dynamic(0);
    double start = omp_get_wtime();
    int iterations = Solve(u, rhs, n, block, threads);
    double seconds = omp_get_wtime() - start;
    double error = 0, residual = 0;

    for (int i = 1; i <= n; i++)
        for (int j = 1; j <= n; j++) {
            size_t k = (size_t)i * stride + j;
            double exact = 20 + sin(PI*i*h) * sin(PI*j*h);
            double defect = (NeighborSum(u, k, stride) - 4*u[k] - rhs[k]) / (h*h);
            error = fmax(error, fabs(u[k] - exact));
            residual = fmax(residual, fabs(defect));
        }
    printf("grid,block,threads,iterations,seconds,max_error,max_residual\n");
    printf("%d,%d,%d,%d,%.9f,%.12g,%.12g\n",
           n, block, threads, iterations, seconds, error, residual);
    free(u);
    free(rhs);
    return iterations < MAX_ITERATIONS ? EXIT_SUCCESS : EXIT_FAILURE;
}
