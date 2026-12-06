/* =====================================================================
 * main_spmv.c — loads a Matrix Market matrix, generates a deterministic
 * dense x, verifies CSR5 SpMV against the CSR oracle, and times it.
 *
 * Usage: ./spmv-csr5 matrix.mtx [num_threads] [repetitions]
 *
 * Exit codes: 0 = verified OK, 1 = setup/OOM error, 2 = mismatch.
 * The nonzero exit on mismatch matters: your verify script can treat
 * any nonzero status as a failed build without parsing output text.
 * ===================================================================== */
#if 1 /* --- begin main_spmv.c --- */

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#include "matrix.h"
#include "mmio.h"
#include "csr5.h"

/* Monotonic clock: immune to NTP steps that would corrupt wall-clock
 * timings. Standard practice for microbenchmarks.                   */
static double now_sec(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

/* Deterministic pseudo-random vector (64-bit LCG). Why not rand():
 * (a) rand() is platform-dependent, so group members on different
 * machines would benchmark DIFFERENT vectors; (b) a fixed seed makes
 * the oracle comparison reproducible run-to-run.                    */
static double *make_vector(unsigned int n)
{
    double *v = malloc((size_t)n * sizeof *v);
    if (v == NULL) return NULL;

    unsigned long long state = 0x9E3779B97F4A7C15ULL;
    for (unsigned int i = 0; i < n; ++i) {
        state = state * 6364136223846793005ULL + 1442695040888963407ULL;
        /* Take the middle bits, map to [-1, 1): signed values exercise
         * cancellation (sums can go to ~0), a good stress for the
         * floating-point accumulation path.                        */
        v[i] = (double)(int)((state >> 33) & 0xFFFF) / 32768.0 - 1.0;
    }
    return v;
}

/* Max RELATIVE error, |a-b| / (|a|+|b|+1). The +1 avoids division by
 * ~0 when both sums are near zero (cancellation); the denominator
 * scales tolerance with magnitude so big entries aren't unfairly
 * flagged by absolute noise. 1e-9 threshold: doubles hold ~15 digits,
 * so anything above that is an ALGORITHM bug, not rounding.         */
static double max_rel_error(const double *a, const double *b, unsigned int n)
{
    double worst = 0.0;
    for (unsigned int i = 0; i < n; ++i) {
        double denom = fabs(a[i]) + fabs(b[i]) + 1.0;
        double e = fabs(a[i] - b[i]) / denom;
        if (e > worst) worst = e;
    }
    return worst;
}

int main(int argc, char **argv)
{
    if (argc < 2) {
        fprintf(stderr, "Usage: %s matrix.mtx [num_threads] [repetitions]\n",
                argv[0]);
        return 1;
    }
    int threads = (argc > 2) ? atoi(argv[2]) : 1;
    int reps    = (argc > 3) ? atoi(argv[3]) : 10;
    if (threads < 1) threads = 1;
    if (reps < 1) reps = 1;

    /* Reuses HW 7's ingestion engine unchanged — same .mtx parser.   */
    TSparseMatrix *A = read_coo_matrix(argv[1]);
    if (A == NULL) return 1;
    printf("Loaded %ux%u matrix, nnz=%u\n", A->nrows, A->ncols, A->nnz);

    double *x = make_vector(A->ncols);
    if (x == NULL) { free_sparse_matrix(A); return 1; }

    /* ---------- ORACLE: plain CSR SpMV (obviously-correct code) ---- */
    CSRMatrix csr;
    if (coo_to_csr(A, &csr) != 0) {
        fprintf(stderr, "CSR conversion failed\n");
        free(x); free_sparse_matrix(A);
        return 1;
    }
    double *y_ref = malloc((size_t)A->nrows * sizeof *y_ref);
    double *y     = malloc((size_t)A->nrows * sizeof *y);
    double *y_seq = malloc((size_t)A->nrows * sizeof *y_seq);
    if (y_ref == NULL || y == NULL || y_seq == NULL) {
        fprintf(stderr, "Out of memory\n");
        return 1;
    }

    double t0 = now_sec();
    spmv_csr_reference(&csr, x, y_ref);
    double t_ref = now_sec() - t0;

    /* ---------- CSR5 CONVERSION (format build time, not SpMV time) - */
    CSR5Matrix M;
    t0 = now_sec();
    if (coo_to_csr5(A, &M, CSR5_DEFAULT_SIGMA) != 0) {
        fprintf(stderr, "CSR5 conversion failed\n");
        return 1;
    }
    double t_conv = now_sec() - t0;
    printf("CSR5: %u tiles, sigma=%u (conversion %.6f s)\n",
           M.ntiles, M.sigma, t_conv);

    /* ---------- SEQUENTIAL CSR5: correctness first, timing second -- */
    t0 = now_sec();
    spmv_csr5_sequential(&M, x, y_seq);
    double t_seq = now_sec() - t0;
    double e_seq = max_rel_error(y_seq, y_ref, A->nrows);
    printf("CSR5 seq:  %.6f s  (max rel err %.3e)%s\n",
           t_seq, e_seq, e_seq < 1e-9 ? "" : "  *** MISMATCH ***");

    /* ---------- PARALLEL CSR5: timed over `reps`, best + avg ------- */
    /* Multiple repetitions absorb OS jitter (cache warm-up, thread
     * migration); we report BOTH average and best — best approximates
     * the achievable rate, average shows how noisy the machine is.   */
    double best = 0.0, sum = 0.0;
    for (int r = 0; r < reps; ++r) {
        t0 = now_sec();
        if (spmv_csr5_parallel(&M, x, y, threads) != 0) {
            fprintf(stderr, "Parallel SpMV failed\n");
            return 1;
        }
        double dt = now_sec() - t0;
        sum += dt;
        if (dt < best || r == 0) best = dt;
    }
    double e_par = max_rel_error(y, y_ref, A->nrows);
    /* SpMV flops: one multiply + one add per nonzero = 2*nnz.         */
    double gflops = 2.0 * (double)A->nnz / best / 1e9;

    printf("CSR5 par (%d threads): avg %.6f s, best %.6f s"
           "  (max rel err %.3e)%s\n",
           threads, sum / reps, best, e_par,
           e_par < 1e-9 ? "" : "  *** MISMATCH ***");
    printf("Best-run throughput: %.3f GFLOP/s   CSR-oracle baseline: %.6f s\n",
           gflops, t_ref);

    free_csr5(&M);
    free_csr(&csr);
    free(x); free(y); free(y_seq); free(y_ref);
    free_sparse_matrix(A);
    return (e_seq < 1e-9 && e_par < 1e-9) ? 0 : 2;
}
#endif /* --- end main_spmv.c --- */

