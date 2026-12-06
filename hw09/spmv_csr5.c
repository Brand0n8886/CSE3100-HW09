#CSR5 SpMV kernels (sequential + pthreads parallel)
#if 1 /* --- begin spmv_csr5.c --- */

#include <pthread.h>
#include <stdlib.h>
#include <string.h>
#include "matrix.h"
#include "csr5.h"

/* ---------------------------------------------------------------------
 * PHASE 1 ("quick launch" in the paper): compute PARTIAL sums for one
 * tile. This is the hot loop — note what it does NOT need:
 *   - no row_ptr access: segment boundaries come from bit_flags;
 *   - no locks: the caller guarantees one owner thread per tile;
 *   - no random writes into y: partials go into the tile's own seg_sum.
 * The only memory traffic is a linear stream over col_idx/val/x plus
 * the tiny descriptor — this is where CSR5's cache locality pays off
 * versus HW 7's a_first/a_next pointer chasing.
 * ------------------------------------------------------------------- */
static void tile_compute(const CSR5Tile *tile, const CSRMatrix *csr,
                         const double *x)
{
    /* Reset (tiles may in principle be reused across SpMV calls).     */
    memset(tile->seg_sum, 0, (size_t)tile->n_segs * sizeof *tile->seg_sum);

    const unsigned int base = tile->entry_offset; /* global CSR index 0 */
    const unsigned int n    = tile->nnz;
    unsigned int seg = 0;              /* current segment within tile  */

    for (unsigned int i = 0; i < n; ++i) {
        /* Bit i set => tile entry i starts a new row segment.
         * (i > 0 guard: entry 0 always starts one, already seg=0.)   */
        if (i > 0 && (tile->bit_flags[i >> 5] >> (i & 31)) & 1u)
            ++seg;
        /* FMA-style accumulation: multiply-add into the segment's
         * partial sum. col_idx/val are read as one linear stream.    */
        tile->seg_sum[seg] += csr->val[base + i] * x[csr->col_idx[base + i]];
    }
}

/* ---------------------------------------------------------------------
 * PHASE 2 (paper's scan/"store to y" phase): fold all tiles' partial
 * sums into y. y MUST be zero-initialised, which silently handles:
 *   - empty rows (never touched by any tile -> stay 0);
 *   - rows split across several tiles (contributions ADD UP).
 * Kept single-threaded: it touches every y entry but reads tiles
 * sequentially, and its cost is O(total segments) ~= O(nnz / sigma),
 * small next to Phase 1's O(nnz).
 * ------------------------------------------------------------------- */
static void merge_tiles(const CSR5Matrix *M, double *y)
{
    for (unsigned int t = 0; t < M->ntiles; ++t) {
        const CSR5Tile *tile = &M->tiles[t];
        for (unsigned int s = 0; s < tile->n_segs; ++s)
            y[tile->seg_row[s]] += tile->seg_sum[s];
    }
}

/* Sequential kernel: same two phases, one thread. Serves as both the
 * simplicity baseline for the report's timing table and a sanity check
 * that bugs are in parallelism, not the format.                      */
void spmv_csr5_sequential(const CSR5Matrix *M, const double *x, double *y)
{
    memset(y, 0, (size_t)M->csr.nrows * sizeof *y);
    for (unsigned int t = 0; t < M->ntiles; ++t)
        tile_compute(&M->tiles[t], &M->csr, x);
    merge_tiles(M, y);
}

/* ---------------------------------------------------------------------
 * PARALLEL DRIVER
 *
 * Work model: tiles are the atomic unit of work (NOT rows — that was
 * HW 7). Threads steal the next unclaimed tile from a shared counter
 * guarded by one mutex, exactly like HW 7's `next_row` pattern. Why
 * tiles work better than rows here: rows have wildly varying lengths,
 * so a thread that grabs long rows finishes late (load imbalance).
 * Tiles are all ~sigma entries, so stealing keeps threads evenly fed.
 *
 * Synchronisation: ONE mutex, taken twice per tile (grab + check) and
 * NEVER held during arithmetic. Each tile is claimed by exactly one
 * thread, so concurrent threads write DISJOINT seg_sum arrays — zero
 * races, zero atomics in the compute phase.
 * ------------------------------------------------------------------- */
typedef struct {
    const CSR5Matrix *M;
    const double *x;
    unsigned int next_tile;   /* next unclaimed tile (mutex-protected) */
    int failed;               /* set if a thread couldn't be created   */
    pthread_mutex_t lock;
} TilePool;

static void *tile_worker(void *argument)
{
    TilePool *p = argument;

    for (;;) {
        /* --- critical section: claim the next tile ----------------- */
        pthread_mutex_lock(&p->lock);
        if (p->failed || p->next_tile >= p->M->ntiles) {
            pthread_mutex_unlock(&p->lock);
            break;                 /* pool empty or a sibling failed    */
        }
        unsigned int t = p->next_tile++;
        pthread_mutex_unlock(&p->lock);
        /* --- end critical section ---------------------------------- */

        /* Lock-free compute: this tile belongs solely to this thread. */
        tile_compute(&p->M->tiles[t], &p->M->csr, p->x);
    }
    return NULL;
}

int spmv_csr5_parallel(const CSR5Matrix *M, const double *x, double *y,
                       int num_threads)
{
    if (M == NULL || x == NULL || y == NULL || num_threads <= 0)
        return -1;

    memset(y, 0, (size_t)M->csr.nrows * sizeof *y);

    if (M->ntiles == 0) return 0;      /* empty matrix: y stays all zero */

    /* Never create more threads than tiles — the extras would find an
     * empty pool instantly and their spawn cost would be pure waste.  */
    unsigned int thread_count = (unsigned int)num_threads;
    if (thread_count > M->ntiles) thread_count = M->ntiles;

    TilePool pool = {0};
    pool.M = M;
    pool.x = x;
    if (pthread_mutex_init(&pool.lock, NULL) != 0) return -1;

    pthread_t *threads = malloc((size_t)thread_count * sizeof *threads);
    if (threads == NULL) {
        pthread_mutex_destroy(&pool.lock);
        return -1;
    }

    /* Spawn; if any creation fails, flag the pool so workers exit early
     * instead of computing on behalf of a result we'll discard.        */
    unsigned int started = 0;
    for (unsigned int i = 0; i < thread_count; ++i) {
        if (pthread_create(&threads[i], NULL, tile_worker, &pool) != 0) {
            pthread_mutex_lock(&pool.lock);
            pool.failed = 1;
            pthread_mutex_unlock(&pool.lock);
            break;
        }
        ++started;
    }

    for (unsigned int i = 0; i < started; ++i)
        pthread_join(threads[i], NULL);

    free(threads);
    pthread_mutex_destroy(&pool.lock);

    if (pool.failed) {
        /* Some tiles may have been computed but others weren't; y would
         * be silently WRONG, so wipe it and report failure instead.    */
        memset(y, 0, (size_t)M->csr.nrows * sizeof *y);
        return -1;
    }

    merge_tiles(M, y);                 /* Phase 2 (single-threaded)     */
    return 0;
}
#endif /* --- end spmv_csr5.c --- */
