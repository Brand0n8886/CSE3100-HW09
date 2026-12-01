#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#include "matrix.h"

int main(int argc, char *argv[]) {

       if (argc < 4) { // need 4 arguments: program name, A.mtx, B.mtx, num_threads - argc counts program name
           fprintf(stderr, "Usage: %s <A.mtx> <B.mtx> <num_threads>\n", argv[0]);
           return 1;
       }

       TSparseMatrix *A = read_coo_matrix(argv[1]); // read grid (A) into memory
       TSparseMatrix *B = read_coo_matrix(argv[2]); // read grid (B) into memory
       int threads = atoi(argv[3]); // convert input format into number of worker threads

       if (!A || !B) { //unable to load or read matrices
           fprintf(stderr, "Failed to read matrices\n");
           return 1;
       }

       TCSRMatrix *A_csr = coo_to_csr(A);
       TCSRMatrix *B_csr = coo_to_csr(B);
       if (!A_csr || !B_csr) {
           fprintf(stderr, "Failed to convert matrices to CSR\n");
           return 1;
       }    

       printf ("A: %u x %u\n" "(non-zeros: %u)\n", A->nrows, A->ncols, A->nnz); //matrix (A) details
       printf ("B: %u x %u\n" "(non-zeros: %u)\n", B->nrows, B->ncols, B->nnz); //matrix (B) details
       printf ("Threads: %d\n", threads); //how many worker threads used

       clock_t start = clock();
       TSparseMatrix *C = spmm_parallel(A_csr, B_csr, threads); //perform parallel SpMM and out in matrix (C)
       clock_t end = clock();

       if (!C) {
            fprintf(stderr, "Parallel SpMM fail\n");
            free(B_csr->row_ptr);
            free(B_csr->col_idx);
            free(B_csr->values);
            free(B_csr);
            free(A_csr->row_ptr);
            free(A_csr->col_idx);
            free(A_csr->values);
            free(A_csr);
            free_sparse_matrix(A); //free memory matrix (A)
            free_sparse_matrix(B); //free memory matrix (B)
           return 1;
       }

       printf ("C: %u x %u\n" "(non-zeros: %u)\n", C->nrows, C->ncols, C->nnz); // answer in matrix (C) after parallel SpMM
       printf ("Parallel SpMM took %.6f seconds\n", (double)(end - start) / CLOCKS_PER_SEC); //time for parallel SpMM

       free_sparse_matrix(A); //free memory matrix (A)
       free_sparse_matrix(B); //free memory matrix (B)
       free_sparse_matrix(C); //free memory matrix (C)

       free(A_csr->row_ptr);
       free(A_csr->col_idx);
       free(A_csr->values);
       free(A_csr);

       free(B_csr->row_ptr);
       free(B_csr->col_idx);
       free(B_csr->values);
       free(B_csr);
      

       return 0;
}

// ./test-spmm-par SampleA.mtx SampleB.mtx 4

// ./run-verification SampleA.mtx SampleB.mtx 4

// output
// Loading sparse datasets into memory structures...
// Matrix A Loaded: 3 x 3 (4 NNZ)
// Matrix B Loaded: 3 x 3 (4 NNZ)
// Executing single-threaded baseline matrix calculation...
// Executing parallel multi-core engine with 4 threads...
// Verifying matrix elements against ground truth (Tolerance = 1.000000e-07)...
// >> SUCCESS: Multithreaded execution calculations mirror structural ground truth flawlessly!

// ./test-spmm-par tols4000.mtx tols4000.mtx 4