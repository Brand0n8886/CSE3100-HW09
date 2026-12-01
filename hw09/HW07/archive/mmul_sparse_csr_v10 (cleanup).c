#include <stdio.h>
#include <stdlib.h>
#include <pthread.h>
#include "matrix.h"
#include "mmio.h"


typedef struct {
    int index;
    int row;
} RowIndexPair;

/* comment out to update for CSR-based SpMM 
typedef struct {
    TSparseMatrix *A;
    TSparseMatrix *B;
    unsigned int nrows;
    unsigned int ncols;
    unsigned int row_start;
    unsigned int row_end;
    double *acc;
    RowIndexPair *a_map;
    int *a_row_ptr;
    RowIndexPair *b_map;
    int *b_row_ptr;
} ThreadData;
*/

typedef struct {
    TCSRMatrix *A;
    TCSRMatrix *B;
    unsigned int ncols;
    unsigned int row_start;
    unsigned int row_end;  
    double *acc;
} ThreadData;

int compare_row_index_pairs(const void *a, const void *b) {
    const RowIndexPair *p1 = (const RowIndexPair *)a;
    const RowIndexPair *p2 = (const RowIndexPair *)b;
    return p1->row - p2->row;
}

/* Ingestion engine utilizing the official NIST Matrix Market Library */
TSparseMatrix *read_coo_matrix(const char *filename) {
    FILE *f = fopen(filename, "r");
    if (!f) {
        perror("Failed to open matrix file");
        return NULL;
    }

    MM_typecode matcode;
    if (mm_read_banner(f, &matcode) != 0) {
        fprintf(stderr, "Could not process Matrix Market banner.\n");
        fclose(f);
        return NULL;
    }

    // Validation rule: verify format is real, coordinate, general matrix
    if (!mm_is_matrix(matcode) || !mm_is_coordinate(matcode) || !mm_is_real(matcode)) {
        fprintf(stderr, "Unsupported matrix type. Must be a real, coordinate matrix.\n");
        fclose(f);
        return NULL;
    }

    int M, N, nz;
    if (mm_read_mtx_crd_size(f, &M, &N, &nz) != 0) {
        fprintf(stderr, "Failed to parse matrix dimension size tokens.\n");
        fclose(f);
        return NULL;
    }

    TSparseMatrix *matrix = malloc(sizeof(TSparseMatrix));
    if (!matrix) return NULL;
    
    matrix->nrows = M;
    matrix->ncols = N;
    matrix->nnz = nz;
    matrix->elements = malloc(nz * sizeof(COOElement));
    if (!matrix->elements) {
        free(matrix);
        fclose(f);
        return NULL;
    }

    for (int i = 0; i < nz; i++) {
        int row, col;
        double value;
        // Matrix Market format is 1-indexed; convert down to standard 0-indexed structures
        if (fscanf(f, "%d %d %lg\n", &row, &col, &value) != 3) {
            fprintf(stderr, "Error parsing element line %d\n", i);
            free(matrix->elements);
            free(matrix);
            fclose(f);
            return NULL;
        }
        matrix->elements[i].r = row - 1;
        matrix->elements[i].c = col - 1;
        matrix->elements[i].val = value;
    }

    fclose(f);
    return matrix;
}

void free_sparse_matrix(TSparseMatrix *m) {
    if (m) {
        if (m->elements) free(m->elements);
        free(m);
    }
}

// coo to csr conversion 
typedef struct {
    int nrows, ncols, nnz;
    int *row_ptr;
    int *col_idx;
    double *values;
} TCSRMatrix;

TCSRMatrix *coo_to_csr(TSparseMatrix *coo) {
    int nrows = coo->nrows, nnz = coo->nnz;

    TCSRMatrix *csr = malloc(sizeof(TCSRMatrix));
    csr->nrows = nrows;
    csr->ncols = coo->ncols;
    csr->nnz = nnz;
    csr->row_ptr = calloc(nrows + 1, sizeof(int));
    csr->col_idx = malloc(nnz * sizeof(int));
    csr->values = malloc(nnz * sizeof(double));

    for (int i = 0; i < nnz; i = i + 1) { 
        csr->row_ptr[coo->elements[i].r + 1]++;
    }
    
    for (int i = 0; i < nrows; i++) {
        csr->row_ptr[i + 1] += csr->row_ptr[i];
    }

    int *cursor = malloc((nrows+1) * sizeof(int));
    memcpy(cursor, csr->row_ptr, (nrows+1) * sizeof(int));

    for (int i = 0; i < nnz; i++) {
        int r = coo->elements[i].r;
        int pos = cursor[r]++;
        csr->col_idx[pos] = coo->elements[i].c;
        csr->values[pos] = coo->elements[i].val;
    
    }

    free(cursor);
    return csr;
}

TSparseMatrix *spmm_csr (TCSRMatrix *A, TCSRMatrix *B) {

    if (!A || !B || A->ncols != B->nrows) return NULL;
    
    unsigned int nrows = A->nrows;
    unsigned int ncols = B->ncols;
    size_t total_cells = (size_t)nrows * ncols;  


    double *acc = calloc((size_t)nrows * ncols, sizeof(double));
    if (!acc) return NULL;

    //triple loop for SpMM
    //for each row of rA of A
    for (unsigned int rA = 0; rA < nrows; rA++) {
        int a_start = A->row_ptr[rA];
        int a_end = A->row_ptr[rA + 1];

        for (int i = a_start; i < a_end; i++) {
            int cA = A->col_idx[i];
            double valA = A->values[i];

            // cA is tge row in B
            int b_start = B->row_ptr[cA];
            int b_end = B->row_ptr[cA + 1];

            for (int ib = b_start; ib < b_end; ib++) {
                int cB = B->col_idx[ib];
                double vB = B->values[ib];
                acc[rA * ncols + cB] += valA * vB;
            }
        }
    }
    //re-use the accumulator array to build the result matrix - begin
    unsigned int nnz = 0;
    for (size_t idx = 0; idx < total_cells; idx++) {
	if (acc[idx] != 0.0) nnz++;
    }

    TSparseMatrix *C = malloc(sizeof(TSparseMatrix));
    if (!C) {
	free(acc);
	return NULL;
    }
    
    C->nrows = nrows;
    C->ncols = ncols;
    C->nnz = nnz;
    C->elements = malloc(nnz * sizeof(COOElement));
    if (!C->elements) {
    	free(acc);
    	free(C);
    	return NULL;
    }

    unsigned int element_idx = 0;
    for (unsigned int r = 0; r < nrows; r++){
	for (unsigned int c = 0; c < ncols; c++){
		double val = acc[r * ncols + c];
		if (val != 0.0) {
			C->elements[element_idx].r = r;
			C->elements[element_idx].c = c;
			C->elements[element_idx].val = val;
			element_idx++;
        	}
    	}
    }

    free(acc);
    return C;
    //re-use the accumulator array to build the result matrix - end

// coo to csr conversion 


/* TODO: Implement sequential SpMM baseline */
TSparseMatrix *spmm_sequential(TSparseMatrix *A, TSparseMatrix *B) {
    if (A == NULL || B == NULL || A->ncols != B->nrows) return NULL;

    unsigned int nrows = A->nrows;
    unsigned int ncols = B->ncols;

    double *acc =  (double *)calloc((size_t)nrows * ncols, sizeof(double));
    if (!acc) return NULL;

    RowIndexPair *b_map = malloc(B->nnz * sizeof(RowIndexPair));
    int *b_row_ptr = calloc(B->nrows + 1, sizeof(int));
    if (!b_map || !b_row_ptr){
	free(acc); free(b_map); free(b_row_ptr);
    	return NULL;
    }

    for (unsigned int j=0; j<B->nnz; j++){
	b_map[j].index = j;
	b_map[j].row = B->elements[j].r;
	b_row_ptr[B->elements[j].r + 1]++;
    }

    qsort(b_map, B->nnz, sizeof(RowIndexPair), compare_row_index_pairs);

    for (unsigned int i = 0; i < B->nrows; i++){
	b_row_ptr[i + 1] += b_row_ptr[i];
    }

    for (unsigned int  i = 0; i < A->nnz; i++){
    	int rA = A->elements[i].r;
	int cA = A->elements[i].c;
	double valA = A->elements[i].val;

	if(cA >= 0 && (unsigned int)cA < B->nrows){
		int start = b_row_ptr[cA];
		int end = b_row_ptr[cA + 1];

		for (int idx = start; idx < end; idx++){
			int b_orig_idx = b_map[idx].index;
			int cB = B->elements[b_orig_idx].c;
			double valB = B->elements[b_orig_idx].val;

			acc[rA * ncols + cB] += valA * valB;
		}
	}		
    }

    free(b_map);
    free(b_row_ptr);

    unsigned int nnz = 0;
    size_t total_cells = (size_t)nrows * ncols;

    for(size_t idx = 0; idx < total_cells; idx++){
	if(acc[idx] != 0.0){
		nnz++;
	}
    }
    

    TSparseMatrix *C = malloc(sizeof(TSparseMatrix));
    if(!C){
	free(acc);
	return NULL;
    }

    C->nrows = nrows;
    C->ncols = ncols;
    C->nnz = nnz;
    C->elements = malloc(nnz * sizeof(COOElement));
    if(!C -> elements) {
	free(acc);
	free(C);
	return NULL;
    }

    unsigned int elem_idx = 0;
    for(unsigned int r = 0; r < nrows; r++){
	for(unsigned int c = 0; c < ncols; c++){
		double val = acc[r * ncols + c];
		if(val != 0.0){
			C->elements[elem_idx].r = r;
			C->elements[elem_idx].c = c;
			C->elements[elem_idx].val = val;
			elem_idx++;
		}
	}
    }
    free(acc);
    return C;
}

/* cxomment out to update for CSR-based SpMM 
/* TODO: Implement multi-threaded SpMM parallel architecture */

    // perform the same work as the sequential but distribute it across multiple threads
    void *worker(void *arg) {
        ThreadData *td = (ThreadData *)arg;
        TSparseMatrix *A = td->A;
        TSparseMatrix *B = td->B;
        unsigned int ncols = td->ncols;
	unsigned int row_start = td->row_start;
	unsigned int row_end = td->row_end;
        double *acc = td->acc;
	RowIndexPair *a_map = td->a_map;
	int  *a_row_ptr = td->a_row_ptr;
	RowIndexPair *b_map = td->b_map;
	int  *b_row_ptr = td->b_row_ptr;


        for (unsigned int rA = row_start; rA < row_end; rA++) {
	    int a_start = a_row_ptr[rA];
	    int a_end = a_row_ptr[rA + 1];

            for (int idx_a = a_start; idx_a < a_end; idx_a++){
            	int a_orig_idx = a_map[idx_a].index;
            	int cA = A->elements[a_orig_idx].c;
            	double valA = A->elements[a_orig_idx].val;
            
	    	if (cA >= 0 && (unsigned int)cA < B->nrows) {
	   		int b_start = b_row_ptr[cA];
	    		int b_end = b_row_ptr[cA + 1];
           
	    		for (int idx_b = b_start; idx_b < b_end; idx_b++){
	    			int b_orig_idx = b_map[idx_b].index;
	   			int cB = B->elements[b_orig_idx].c;
	   			double valB = B->elements[b_orig_idx].val;
           
	   			acc[rA * ncols + cB] += valA * valB;
	   		}
	    	}
            }
	}        
	return NULL;
    }
*/

void *worker(void *arg){
    ThreadData *td = arg;
    TCSRMatrix *A = td->A, *B = td->B;
    double *acc = td->acc;
    unsigned int ncols = td->ncols; 

    for (unsigned int rA = td->row_start; rA < td->row_end; rA++) {
        int a_start = A->row_ptr[rA];
        int a_end = A->row_ptr[rA + 1];

        for (int ia = a_start; ia < a_end; ia++){
            int cA = A->col_idx[ia];
            double vA = A->values[ia];

            int b_start = B->row_ptr[cA];
            int b_end = B->row_ptr[cA + 1];

            for (int ib = b_start; ib < b_end; ib++)
                acc[rA * ncols + B->col_idx[ib]] += vA * B->values[ib];
            
            
        }
    }
    return NULL;

}

/* archive version of spmm_parallel 
TSparseMatrix *spmm_parallel(TSparseMatrix *A, TSparseMatrix *B, int num_threads) {
    if (A == NULL || B == NULL || A->ncols != B->nrows || num_threads <= 0) return NULL;

    unsigned int nrows = A->nrows;
    unsigned int ncols = B->ncols;
    size_t total_cells = (size_t)nrows * ncols;

    RowIndexPair *a_map = malloc(A->nnz * sizeof(RowIndexPair));
    int *a_row_ptr = calloc(A->nrows + 1, sizeof(int));
    if (!a_map || !a_row_ptr){
	free(a_map); free(a_row_ptr);
	return NULL;
    }

    for (unsigned int i = 0; i < A->nnz; i++){
	a_map[i].index = i;
	a_map[i].row = A->elements[i].r;
	a_row_ptr[A->elements[i].r + 1]++;
    }

    qsort(a_map, A->nnz, sizeof(RowIndexPair), compare_row_index_pairs);

    for (unsigned int i = 0; i < A->nrows; i++) {
	a_row_ptr[i + 1] += a_row_ptr[i];
    }

    RowIndexPair *b_map = malloc(B->nnz * sizeof(RowIndexPair));
    int *b_row_ptr = calloc(B->nrows + 1, sizeof(int));
    if (!b_map || !b_row_ptr){
	free(b_map); free(b_row_ptr);
	return NULL;
    }

    for (unsigned int j = 0; j < B->nnz; j++){
	b_map[j].index = j;
	b_map[j].row = B->elements[j].r;
	b_row_ptr[B->elements[j].r + 1]++;
    }

    qsort(b_map, B->nnz, sizeof(RowIndexPair), compare_row_index_pairs);

    for (unsigned int i = 0; i < B->nrows; i++) {
	b_row_ptr[i + 1] += b_row_ptr[i];
    }

    double *acc = (double *)calloc(total_cells, sizeof(double));
    if(!acc){
	free(a_map); free(a_row_ptr); free(b_map); free(b_row_ptr);
	return NULL;
	
    }

    ThreadData *thread_data = malloc(num_threads * sizeof(ThreadData));
    pthread_t *threads = malloc(num_threads * sizeof(pthread_t));

    // insert NULL checkpoints for thread_data and threads allocations
    if (!thread_data || !threads) {
        free(acc);
        free(thread_data);
        free(threads);
        return NULL;
    }

    for (int t = 0; t < num_threads; t++) {

	unsigned int row_start = (t * nrows) / num_threads;
	unsigned int row_end = ((t + 1) * nrows) / num_threads;
	
	thread_data[t].A = A;
	thread_data[t].B = B;
	thread_data[t].nrows = nrows;
	thread_data[t].ncols = ncols;
	thread_data[t].row_start = row_start;
	thread_data[t].row_end = row_end;
	thread_data[t].acc = acc;
	thread_data[t].a_map = a_map;
	thread_data[t].a_row_ptr = a_row_ptr;
	thread_data[t].b_map = b_map;
	thread_data[t].b_row_ptr = b_row_ptr;
    
	pthread_create(&threads[t], NULL, worker, &thread_data[t]);
    }

    for (int t = 0; t < num_threads; t++) {
	pthread_join(threads[t], NULL);
    }

    free(a_map);
    free(a_row_ptr);
    free(b_map);
    free(b_row_ptr);
    free(thread_data);
    free(threads);

    unsigned int nnz = 0;
    for (size_t idx = 0; idx < total_cells; idx++) {
	if (acc[idx] != 0.0) nnz++;
    }

    TSparseMatrix *C = malloc(sizeof(TSparseMatrix));
    if (!C) {
	free(acc);
	return NULL;
    }
    
    C->nrows = nrows;
    C->ncols = ncols;
    C->nnz = nnz;
    C->elements = malloc(nnz * sizeof(COOElement));
    if (!C->elements) {
    	free(acc);
    	free(C);
    	return NULL;
    }

    unsigned int element_idx = 0;
    for (unsigned int r = 0; r < nrows; r++){
	for (unsigned int c = 0; c < ncols; c++){
		double val = acc[r * ncols + c];
		if (val != 0.0) {
			C->elements[element_idx].r = r;
			C->elements[element_idx].c = c;
			C->elements[element_idx].val = val;
			element_idx++;
        	}
    	}
    }

    free(acc);
    return C;

}
*/

//spmm_parallel using CSR format - being developed

TSparseMatrix *spmm_parallel(TCSRMatrix *A, TCSRMatrix *B, int num_threads) {
    if (A == NULL || B == NULL || A->ncols != B->nrows || num_threads <= 0) return NULL;

    unsigned int nrows = A->nrows;
    unsigned int ncols = B->ncols;
    size_t total_cells = (size_t)nrows * ncols;

    double *acc = (double *)calloc(total_cells, sizeof(double));
    if(!acc) return NULL;
    
    ThreadData *thread_data = malloc(num_threads * sizeof(ThreadData));
    pthread_t *threads = malloc(num_threads * sizeof(pthread_t));
    // Insert NULL checks for thread_data and threads allocations
    if (!thread_data || !threads) {
        free(acc);
        free(thread_data);
        free(threads);
        return NULL;
    }

    for (int t = 0; t < num_threads; t=t+1) {

	thread_data[t].A = A;
	thread_data[t].B = B;
	thread_data[t].ncols = ncols;
	thread_data[t].row_start = (t*nrows) / num_threads;
	thread_data[t].row_end = ((t+1)*nrows) / num_threads;
	thread_data[t].acc = acc;
    
	pthread_create(&threads[t], NULL, worker, &thread_data[t]);
    }

    for (int t = 0; t < num_threads; t=t+1) {
	    pthread_join(threads[t], NULL);
    }

    free(thread_data);
    free(threads);

// confirm the accumulation is correct

    unsigned int nnz = 0;
    for (size_t idx = 0; idx < total_cells; idx++) {
	if (acc[idx] != 0.0) nnz++;
    }

    TSparseMatrix *C = malloc(sizeof(TSparseMatrix));
    if (!C) {
	free(acc);
	return NULL;
    }
    
    C->nrows = nrows;
    C->ncols = ncols;
    C->nnz = nnz;
    C->elements = malloc(nnz * sizeof(COOElement));
    if (!C->elements) {
    	free(acc);
    	free(C);
    	return NULL;
    }

    unsigned int element_idx = 0;
    for (unsigned int r = 0; r < nrows; r++){
	for (unsigned int c = 0; c < ncols; c++){
		double val = acc[r * ncols + c];
		if (val != 0.0) {
			C->elements[element_idx].r = r;
			C->elements[element_idx].c = c;
			C->elements[element_idx].val = val;
			element_idx++;
        	}
    	}
    }

    free(acc);
    return C;
}


//spmm_parallel using CSR format - completed




// debug
// ./test-spmm-par SampleA.mtx SampleA.mtx
//./test-spmm-par tols4000.mtx tols4000.mtx 4

// output
// A: 4000 x 4000
// (non-zeros: 8784)
// B: 4000 x 4000
// (non-zeros: 8784)
// Threads: 4
// C: 4000 x 4000
// (non-zeros: 18266)
// Parallel SpMM took 0.322532 seconds
