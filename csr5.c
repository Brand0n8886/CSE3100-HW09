# COO -> CSR -> CSR5 conversion and tile-descriptor 

#if 1 /* --- begin csr5.c --- */

#include <limits.h>
#include <pthread.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include "matrix.h"
#include "csr5.h"

#Step 1: COO -> CSR
/* HW 7's COO stores triplets in arbitrary order. To get CSR we must  */
/* (a) validate every index, (b) order entries by row (canonical CSR  */
/* requirement), and (c) order by column WITHIN a row so equal keys    */
/* group deterministically. We reuse HW 7's proven recipe: a qsort on  */
/* (row, col) keys, then a counting sort by row to scatter into the    */
/* flat arrays. qsort is O(nnz log nnz); the counting pass is O(nnz + */
/* nrows); both are done ONCE at conversion time, off the hot path.   */
/* ------------------------------------------------------------------ */
static int cmp_coo(const void *pa, const void *pb)
{
    const COOElement *a = pa;
    const COOElement *b = pb;

    if (a->r != b->r) return (a->r > b->r) - (a->r < b->r);
    return (a->c > b->c) - (a->c < b->c);
}

int coo_to_csr(const TSparseMatrix *A, CSRMatrix *out)
{
    if (A == NULL || out == NULL) return -1;

    memset(out, 0, sizeof *out);
    out->nrows = A->nrows;
    out->ncols = A->ncols;
    out->nnz   = A->nnz;

    /* Guard against a half-constructed matrix: claimed nnz but no data. */
    if (A->nnz > 0 && A->elements == NULL) return -1;

    /* row_ptr has nrows+1 slots so row_ptr[r+1]-row_ptr[r] is valid even
     * for the last row, and row_ptr[nrows] ends up equal to nnz.       */
    out->row_ptr = calloc((size_t)A->nrows + 1, sizeof *out->row_ptr);
    if (out->row_ptr == NULL) goto fail;

    if (A->nnz == 0) return 0; /* empty matrix is legal: every row empty */

    COOElement *sorted = malloc((size_t)A->nnz * sizeof *sorted);
    out->col_idx = malloc((size_t)A->nnz * sizeof *out->col_idx);
    out->val     = malloc((size_t)A->nnz * sizeof *out->val);
    unsigned int *cursor = malloc((size_t)A->nrows * sizeof *cursor);

    if (sorted == NULL || out->col_idx == NULL ||
        out->val == NULL || cursor == NULL) {
        free(sorted); free(cursor);
        goto fail;
    }

    /* Copy-then-sort: never mutate the caller's COO array. */
    memcpy(sorted, A->elements, (size_t)A->nnz * sizeof *sorted);
    qsort(sorted, (size_t)A->nnz, sizeof *sorted, cmp_coo);

    /* Pass 1 (count): how many entries does each row hold?
     * We also RE-validate indices here, because qsort doesn't check
     * anything and a bad (r,c) would otherwise corrupt memory later.  */
    for (unsigned int i = 0; i < A->nnz; ++i) {
        int r = sorted[i].r, c = sorted[i].c;
        if (r < 0 || c < 0 ||
            (unsigned int)r >= A->nrows || (unsigned int)c >= A->ncols) {
            free(sorted); free(cursor);
            goto fail;
        }
        out->row_ptr[r + 1]++;
    }
    /* Pass 2 (prefix sum): counts become starting offsets.             */
    for (unsigned int r = 0; r < A->nrows; ++r)
        out->row_ptr[r + 1] += out->row_ptr[r];
    /* cursor[] is a movable write pointer per row during the scatter.  */
    for (unsigned int r = 0; r < A->nrows; ++r)
        cursor[r] = out->row_ptr[r];

    /* Pass 3 (scatter): because `sorted` is row-major, entries land in
     * col_idx/val in exactly CSR order; the two COO fields r/c split
     * apart into (implicit row via row_ptr) and (col_idx, val).        */
    for (unsigned int i = 0; i < A->nnz; ++i) {
        unsigned int slot = cursor[sorted[i].r]++;
        out->col_idx[slot] = sorted[i].c;
        out->val[slot]     = sorted[i].val;
    }

    free(sorted);
    free(cursor);
    return 0;

fail:
    free(out->row_ptr); free(out->col_idx); free(out->val);
    memset(out, 0, sizeof *out);
    return -1;
}

void free_csr(CSRMatrix *m)
{
    if (m == NULL) return;
    free(m->row_ptr);
    free(m->col_idx);
    free(m->val);
    memset(m, 0, sizeof *m);
}

/* Baseline CSR SpMV — the correctness oracle for the CSR5 kernel.
 * Trivially correct: for each row, walk its entries and accumulate.
 * Every CSR5 result is compared against this.                        */
void spmv_csr_reference(const CSRMatrix *A, const double *x, double *y)
{
    for (unsigned int r = 0; r < A->nrows; ++r) {
        double sum = 0.0;
        for (unsigned int i = A->row_ptr[r]; i < A->row_ptr[r + 1]; ++i)
            sum += A->val[i] * x[A->col_idx[i]];
        y[r] = sum;
    }
}
