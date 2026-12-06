/* =====================================================================
 * csr5.c — COO -> CSR -> CSR5 conversion and tile-descriptor construction
 * ===================================================================== */
#if 1 /* --- begin csr5.c --- */

#include <limits.h>
#include <pthread.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include "matrix.h"
#include "csr5.h"

/* ------------------------------------------------------------------ */
/* STEP 1: COO -> CSR.                                                */
/*                                                                    */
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

/* ------------------------------------------------------------------ */
/* CSR5 tiling helpers                                                */
/* ------------------------------------------------------------------ */

/* WHICH ROW OWNS CSR ENTRY idx? Entry numbering is global across the
 * flat arrays, and row_ptr is sorted, so this is a binary search for
 * the smallest r with row_ptr[r+1] > idx.
 *
 * Example: row_ptr=[0,2,4,7], entry idx=4 -> rows hold entries
 * 0-1 (r0), 2-3 (r1), 4-6 (r2), so idx=4 belongs to r2.
 * Called once per tile boundary and once per tile entry at build time
 * — never in the SpMV hot loop, where bit_flags replaces it.        */
static unsigned int row_of_entry(const unsigned int *row_ptr,
                                 unsigned int nrows, unsigned int idx)
{
    unsigned int lo = 0, hi = nrows - 1;
    while (lo < hi) {
        unsigned int mid = lo + (hi - lo) / 2;
        if (row_ptr[mid + 1] > idx) hi = mid; else lo = mid + 1;
    }
    return lo;
}

/* Set bit i of the tile's bit_flags (word i/32, bit i%32).           */
static void tile_set_flag(CSR5Tile *t, unsigned int i)
{
    t->bit_flags[i >> 5] |= 1u << (i & 31);
}

/* Build one tile over csr entries [start, end). Precondition: start <
 * end, and the range covers whole rows except possibly at its edges
 * (guaranteed by how coo_to_csr5 picks cuts).                        */
static int build_tile(const CSRMatrix *csr, CSR5Tile *t,
                      unsigned int start, unsigned int end)
{
    memset(t, 0, sizeof *t);
    t->entry_offset = start;
    t->nnz = end - start;

    t->n_words = (t->nnz + 31) / 32;               /* ceil(nnz / 32)   */
    t->bit_flags = calloc(t->n_words, sizeof *t->bit_flags);
    unsigned int *rows_tmp = malloc((size_t)t->nnz * sizeof *rows_tmp);
    if (t->bit_flags == NULL || rows_tmp == NULL) {
        free(t->bit_flags); free(rows_tmp);
        t->bit_flags = NULL;
        return -1;
    }

    /* Walk the tile's entries in CSR order. Entry 0 always opens a
     * segment. After that, entry i opens a new segment exactly when it
     * crosses a row_ptr boundary — i.e. when its GLOBAL index
     * (start + i) equals row_ptr[cur + 1], the first entry of row
     * cur+1. This single walk simultaneously builds bit_flags (WHERE
     * segments start) and seg_row (WHICH row each segment is).        */
    unsigned int cur = row_of_entry(csr->row_ptr, csr->nrows, start);
    unsigned int n_segs = 1;
    rows_tmp[0] = cur;
    tile_set_flag(t, 0);

    for (unsigned int i = 1; i < t->nnz; ++i) {
        if (start + i == csr->row_ptr[cur + 1]) {
            ++cur;                     /* crossed into the next row     */
            rows_tmp[n_segs++] = cur;
            tile_set_flag(t, i);       /* mark the segment boundary bit */
        }
    }

    /* Materialise seg_row/seg_sum at their final sizes. calloc zeroes
     * seg_sum so Phase 1 can just '+=' into it.                        */
    t->n_segs  = n_segs;
    t->seg_row = malloc((size_t)n_segs * sizeof *t->seg_row);
    t->seg_sum = calloc(n_segs, sizeof *t->seg_sum);
    if (t->seg_row == NULL || t->seg_sum == NULL) {
        free(rows_tmp); free(t->bit_flags); free(t->seg_row); free(t->seg_sum);
        t->bit_flags = t->seg_row = NULL; t->seg_sum = NULL;
        return -1;
    }
    memcpy(t->seg_row, rows_tmp, (size_t)n_segs * sizeof *t->seg_row);
    free(rows_tmp);

    t->row_start = t->seg_row[0];
    t->row_end   = t->seg_row[n_segs - 1] + 1;
    return 0;
}

/* STEP 2: COO -> CSR5. Convert to CSR, then slice the flat entry
 * space [0, nnz) into tiles.                                         */
int coo_to_csr5(const TSparseMatrix *A, CSR5Matrix *out, unsigned int sigma)
{
    if (A == NULL || out == NULL) return -1;

    memset(out, 0, sizeof *out);
    out->sigma = (sigma == 0) ? CSR5_DEFAULT_SIGMA : sigma;

    if (coo_to_csr(A, &out->csr) != 0) return -1;

    if (out->csr.nnz == 0) { out->ntiles = 0; return 0; }

    /* Grow-on-demand tile array, same doubling pattern as HW 7's
     * add_result — amortised O(1) pushes, checked for overflow.       */
    unsigned int cap = 16;
    out->tiles = malloc(cap * sizeof *out->tiles);
    if (out->tiles == NULL) goto fail;

    const unsigned int *row_ptr = out->csr.row_ptr;
    const unsigned int nnz = out->csr.nnz;
    unsigned int start = 0;

    while (start < nnz) {
        /* Ideal cut: exactly sigma entries later (clamped to nnz).    */
        unsigned int ideal_end = start + out->sigma;
        if (ideal_end < start || ideal_end > nnz) ideal_end = nnz;

        unsigned int end;
        if (ideal_end == nnz) {
            end = nnz;                       /* last tile takes the rest */
        } else {
            /* Look at the row the ideal cut lands IN.                */
            unsigned int r = row_of_entry(row_ptr, A->nrows, ideal_end);
            unsigned int row_len = row_ptr[r + 1] - row_ptr[r];

            if (row_len > out->sigma) {
                /* OVERSIZED ROW (longer than sigma, e.g. a celebrity
                 * row in a social graph). Snapping out of it would
                 * create a tile bigger than sigma, so we cut INSIDE
                 * the row — but only if this tile STARTS in the row;
                 * otherwise we cut at the row's first entry so we
                 * don't leave a sliver behind. This is CSR5's "orphan
                 * head / orphan tail" tile case.                   */
                end = (start == row_ptr[r]) ? ideal_end : row_ptr[r];
            } else {
                /* NORMAL CASE: the whole row ending at the cut fits in
                 * one tile, so extend the cut to that row's last
                 * entry. Ordinary rows therefore never straddle two
                 * tiles and their y[r] gets exactly one contribution
                 * — no multi-tile summation needed for them.        */
                end = row_ptr[r + 1];
            }
        }

        if (out->ntiles == cap) {
            if (cap > UINT_MAX / 2) goto fail;
            cap *= 2;
            CSR5Tile *grown = realloc(out->tiles, cap * sizeof *out->tiles);
            if (grown == NULL) goto fail;
            out->tiles = grown;
        }

        if (build_tile(&out->csr, &out->tiles[out->ntiles], start, end) != 0)
            goto fail;
        ++out->ntiles;
        start = end;                     /* next tile continues here   */
    }

    return 0;

fail:
    /* Roll back EVERYTHING built so far — partial state must never
     * leak to the caller (same discipline as HW 7's goto failure).    */
    free_csr5(out);
    memset(out, 0, sizeof *out);
    return -1;
}

void free_csr5(CSR5Matrix *m)
{
    if (m == NULL) return;
    for (unsigned int t = 0; t < m->ntiles; ++t) {
        free(m->tiles[t].bit_flags);
        free(m->tiles[t].seg_row);
        free(m->tiles[t].seg_sum);
    }
    free(m->tiles);
    free_csr(&m->csr);
    memset(m, 0, sizeof *m);
}
#endif /* --- end csr5.c --- */
