/* =====================================================================
 * csr5.h — CSR5 storage format for SpMV (y = A·x)  —  HW 9
 *
 * GOAL OF THE FORMAT (read this first):
 *
 * Plain CSR stores a sparse matrix as three flat arrays:
 *
 *     row_ptr : [0, 3, 3, 7, ...]   where row r's entries live at
 *                                    indices row_ptr[r] .. row_ptr[r+1]-1
 *     col_idx : column index of every nonzero, rows concatenated
 *     val     : value of every nonzero, same order
 *
 * CSR (and CSR5) achieve cache locality by keeping col_idx/val FLAT —
 * you stream through them linearly instead of pointer-chasing like the
 * HW 7 COO linked lists (a_first/a_next). The catch: consecutive
 * entries may belong to DIFFERENT rows, so a kernel processing a chunk
 * of entries doesn't automatically know which y[r] each partial sum
 * belongs to. CSR5 solves exactly that problem with METADATA:
 *
 * 1. SIGMA-PARTITIONING — slice the flat entry array into TILES of
 *    about sigma nonzeros (sigma = 256 in the reference paper). Tiles
 *    are the unit of parallel work: one tile per thread-step, like
 *    HW 7's "one row per thread-step".
 *
 * 2. TILE DESCRIPTOR — per tile, a small bit array ("bit_flags") with
 *    one bit per tile entry: bit i == 1 means "tile entry i is the
 *    FIRST entry of a row segment inside this tile". Plus, for each
 *    such segment, which global matrix row it belongs to (seg_row).
 *
 * 3. TWO-PHASE EXECUTION —
 *      Phase 1 (paper: "quick launch"): every tile computes PARTIAL
 *      sums for its row segments into tile-private storage (seg_sum).
 *      No locks: each tile is owned by exactly one thread at a time.
 *      Phase 2 (paper: scan/"store to y"): merge all tiles' seg_sum
 *      into y. A row living entirely in ONE tile is written once; a
 *      row spanning SEVERAL tiles gets its pieces summed; an EMPTY row
 *      is never touched and stays 0 because y is zero-initialised.
 *
 * DELIBERATE SIMPLIFICATIONS vs. Liu & Vinter 2015 (explain in defence):
 *   a. The paper packs descriptors into 128-bit-aligned bit lanes and
 *      recovers row ids via a base-row + clock-bit counting trick. On a
 *      CPU that costs more than it saves, so we materialise seg_row[]
 *      explicitly (one small int array per tile).
 *   b. The paper's "empty interval" scheme distinguishes orphan tiles
 *      (mid-row cuts of rows longer than sigma). Here an oversized row
 *      simply appears as several segments with the SAME seg_row value
 *      across consecutive tiles — the merge phase sums them, so the
 *      result is identical.
 *   c. The paper uses warp-level shuffles/scan (GPU SIMT model). We map
 *      that onto pthreads: tile-granular work stealing + a sequential
 *      merge, which is the closest CPU analogue.
 * ===================================================================== */
#ifndef __CSR5_H__
#define __CSR5_H__

#include "matrix.h"

/* Entries per tile. The paper uses sigma = warpSize * packetsPerWarp;
 * 256 is their default and matches L1/L2 cache line behaviour. */
#define CSR5_DEFAULT_SIGMA 256u

/* ---------------------------------------------------------------------
 * Plain CSR. Two jobs here:
 *   1. intermediate format: COO -> CSR -> CSR5 is the standard pipeline,
 *      because CSR's row_ptr is what makes row-aware tiling possible;
 *   2. correctness oracle: spmv_csr_reference is dead-simple and obviously
 *      right, so any CSR5 bug shows up as a mismatch against it.
 * ------------------------------------------------------------------- */
typedef struct {
    unsigned int nrows;
    unsigned int ncols;
    unsigned int nnz;
    unsigned int *row_ptr; /* nrows + 1 entries; row_ptr[nrows] == nnz   */
    int *col_idx;          /* nnz entries, rows sorted, cols ascending   */
    double *val;           /* nnz entries                                */
} CSRMatrix;

/* ---------------------------------------------------------------------
 * One CSR5 tile: a descriptor over csr entries
 *     [entry_offset, entry_offset + nnz)
 *
 * Concrete example — sigma=4, row_ptr = [0,2,4,7], so the flat arrays:
 *     idx:   0    1    2    3    4    5    6
 *     row:   r0   r0   r1   r1   r2   r2   r2
 *     val:   v0   v1   v2   v3   v4   v5   v6
 * Tile covering entries 0..3 gets:
 *     nnz       = 4
 *     bit_flags = 0101 (entries 0 and 2 start a new row segment)
 *     seg_row   = [r0, r1]      (segment 0 is row 0, segment 1 is row 1)
 *     seg_sum   = [v0+v1, v2+v3] after Phase 1
 * A later tile covering 4..6 gets seg_row=[r2], seg_sum=[v4+v5+v6].
 * Merge writes those three numbers to y[0], y[1], y[2]. Done.
 * ------------------------------------------------------------------- */
typedef struct {
    unsigned int entry_offset; /* first CSR entry owned by this tile     */
    unsigned int nnz;          /* number of CSR entries owned            */
    unsigned int row_start;    /* first global row the tile touches      */
    unsigned int row_end;      /* one past the last global row touched   */
    unsigned int *bit_flags;   /* bit i <=> tile entry i opens a segment */
    unsigned int n_words;      /* ceil(nnz / 32) words in bit_flags      */
    unsigned int n_segs;       /* distinct row segments inside the tile  */
    unsigned int *seg_row;     /* global row id of each segment          */
    double *seg_sum;           /* Phase-1 partial sums, one per segment  */
} CSR5Tile;

/* The whole converted matrix: embedded CSR base + the tile array.     */
typedef struct {
    CSRMatrix csr;      /* embedded CSR (also feeds the oracle)        */
    CSR5Tile *tiles;
    unsigned int ntiles;
    unsigned int sigma;
} CSR5Matrix;

/* --- CSR helpers (oracle / debugging) ------------------------------- */
int  coo_to_csr(const TSparseMatrix *A, CSRMatrix *out);
void free_csr(CSRMatrix *m);
void spmv_csr_reference(const CSRMatrix *A, const double *x, double *y);

/* --- CSR5 API --------------------------------------------------------
 * coo_to_csr5        : build the format (returns 0 on success)
 * free_csr5          : release everything coo_to_csr5 allocated
 * spmv_csr5_sequential : y = A·x using one thread (baseline)
 * spmv_csr5_parallel : y = A·x using num_threads pthreads
 * ------------------------------------------------------------------- */
int  coo_to_csr5(const TSparseMatrix *A, CSR5Matrix *out, unsigned int sigma);
void free_csr5(CSR5Matrix *m);
void spmv_csr5_sequential(const CSR5Matrix *A, const double *x, double *y);
int  spmv_csr5_parallel(const CSR5Matrix *A, const double *x, double *y,
                        int num_threads);

#endif /* __CSR5_H__ */
