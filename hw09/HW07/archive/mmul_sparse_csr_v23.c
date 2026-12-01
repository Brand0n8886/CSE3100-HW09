#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <pthread.h>
#include "matrix.h"
#include "mmio.h"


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

TCSRMatrix *coo_to_csr(TSparseMatrix *coo) {

    //insert NULL check
    if (!coo) return NULL;
    unsigned int nrows = coo->nrows, nnz = coo->nnz;

    TCSRMatrix *csr = malloc(sizeof(TCSRMatrix));
    csr->nrows = nrows;
    csr->ncols = coo->ncols;
    csr->nnz = nnz;
    csr->row_ptr = calloc(nrows + 1, sizeof(int));
    csr->col_idx = malloc(nnz * sizeof(int));
    csr->values = malloc(nnz * sizeof(double));

    for (unsigned int i = 0; i < nnz; i = i + 1) { 
        csr->row_ptr[coo->elements[i].r + 1]++;
    }
    
    for (unsigned int i = 0; i < nrows; i++) {
        csr->row_ptr[i + 1] += csr->row_ptr[i];
    }

    int *cursor = malloc((nrows+1) * sizeof(int));
    memcpy(cursor, csr->row_ptr, (nrows+1) * sizeof(int));

    for (unsigned int i = 0; i < nnz; i++) {
        int r = coo->elements[i].r;
        int pos = cursor[r]++;
        csr->col_idx[pos] = coo->elements[i].c;
        csr->values[pos] = coo->elements[i].val;
    
    }

    free(cursor);
    return csr;
}

    void free_csr_matrix(TCSRMatrix *m) {
  
        if (!m) return;
        free(m->row_ptr);
        free(m->col_idx);
        free(m->values);
        free(m);
        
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
// add missing bracket for the end of the function
}
// coo to csr conversion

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


// Notes

/* single-threaded test 
./test-spmm-seq SampleA.mtx SampleB.mtx
DEBUG - A loaded: SampleA.mtx
DEBUG - B loaded: SampleB.mtx
DEBUG - Read matrices A and B
DEBUG - A is NULL: NO
DEBUG - B is NULL: NO
Sequential SpMM took 0.000001 seconds
C[0][0] = 5.000000
C[0][1] = 12.000000
C[0][2] = 14.000000
C[1][1] = 18.000000
C[1][2] = 21.000000
C[2][0] = 20.000000
DEBUG - Grid C size: 3 x 3
DEBUG - Non-zero elements in Grid C: 6
DEBUG - Total Cells in Grid C: 9
Sequential SpMM took 0.000001 seconds
*/


//./test-spmm-par tols4000.mtx tols4000.mtx 4

// COO output (saved from previous run)
// A: 4000 x 4000
// (non-zeros: 8784)
// B: 4000 x 4000
// (non-zeros: 8784)
// Threads: 4
// C: 4000 x 4000
// (non-zeros: 18266)
// Parallel SpMM took 0.322532 seconds <========== COO

/* CSR output (speed up) 
./test-spmm-par tols4000.mtx tols4000.mtx 4
A: 4000 x 4000
(non-zeros: 8784)
B: 4000 x 4000
(non-zeros: 8784)
Threads: 4
C: 4000 x 4000
(non-zeros: 18266)
Parallel SpMM took 0.115737 seconds <========== CSR
*/

/* CSR output
./run-verification tols4000.mtx tols4000.mtx
Loading sparse datasets into memory structures...
Matrix A Loaded: 4000 x 4000 (8784 NNZ)
Matrix B Loaded: 4000 x 4000 (8784 NNZ)
Executing single-threaded baseline matrix calculation...
Executing 1 thread
Verifying matrix elements against ground truth (Tolerance = 1.000000e-07)...
>> SUCCESS: 1 threads execution calculations mirror structural ground truth flawlessly!

Executing 2 threads
Verifying matrix elements against ground truth (Tolerance = 1.000000e-07)...
>> SUCCESS: 2 threads execution calculations mirror structural ground truth flawlessly!

Executing 4 threads
Verifying matrix elements against ground truth (Tolerance = 1.000000e-07)...
>> SUCCESS: 4 threads execution calculations mirror structural ground truth flawlessly!

Executing 8 threads
Verifying matrix elements against ground truth (Tolerance = 1.000000e-07)...
>> SUCCESS: 8 threads execution calculations mirror structural ground truth flawlessly!

Executing 16 threads
Verifying matrix elements against ground truth (Tolerance = 1.000000e-07)...
>> SUCCESS: 16 threads execution calculations mirror structural ground truth flawlessly!

>> Success: All thread counts (1, 2, 4, 8, 16) executed successfully!
*/
