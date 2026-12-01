#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <stdbool.h>
#include "matrix.h"

#define EPSILON 1e-7

/* Linear scan value retrieval helper for confirmation matching */
double get_coo_value(TSparseMatrix *M, unsigned int r, unsigned int c) {
    if (!M || !M->elements) return 0.0;
    
    for (unsigned int i = 0; i < M->nnz; i++) {
        if ((unsigned int)M->elements[i].r == r && (unsigned int)M->elements[i].c == c) {
            return M->elements[i].val;
        }
    }
    return 0.0;
}

/* Structural verification driver mapping thread calculation parity */
bool verify_results(TSparseMatrix *seq, TSparseMatrix *par) {
    if (!seq || !par) {
        fprintf(stderr, "Error: One or both matrices evaluate to NULL.\n");
        return false;
    }

    if (seq->nrows != par->nrows || seq->ncols != par->ncols) {
        fprintf(stderr, "Dimension Mismatch! Sequential: %ux%u, Parallel: %ux%u\n", 
                seq->nrows, seq->ncols, par->nrows, par->ncols);
        return false;
    }

    printf("Verifying matrix elements against ground truth (Tolerance = %e)...\n", EPSILON);

    for (unsigned int i = 0; i < seq->nnz; i++) {
        unsigned int r = seq->elements[i].r;
        unsigned int c = seq->elements[i].c;
        double val_seq = seq->elements[i].val;
        double val_par = get_coo_value(par, r, c);

        if (fabs(val_seq - val_par) > EPSILON) {
            fprintf(stderr, "Mismatch detected at index [%u][%u]! Seq value: %f, Par value: %f\n", 
                    r, c, val_seq, val_par);
            return false;
        }
    }

    for (unsigned int i = 0; i < par->nnz; i++) {
        unsigned int r = par->elements[i].r;
        unsigned int c = par->elements[i].c;
        double val_par = par->elements[i].val;
        double val_seq = get_coo_value(seq, r, c);

        if (fabs(val_seq - val_par) > EPSILON) {
            fprintf(stderr, "Phantom mismatch detected at index [%u][%u]! Seq value: %f, Par value: %f\n", 
                    r, c, val_seq, val_par);
            return false;
        }
    }

    return true;
}

int main(int argc, char *argv[]) {
    if (argc < 3) {
        fprintf(stderr, "Usage: %s <MatrixA.mtx> <MatrixB.mtx>\n", argv[0]);
        return EXIT_FAILURE;
    }

    const char *fileA = argv[1];
    const char *fileB = argv[2];
									

						   
																				  
							
	 

    printf("Loading sparse datasets into memory structures...\n");
    TSparseMatrix *A = read_coo_matrix(fileA);
    TSparseMatrix *B = read_coo_matrix(fileB);

    if (!A || !B) {
        fprintf(stderr, "Error loading input matrices.\n");
        free_sparse_matrix(A);
        free_sparse_matrix(B);
        return EXIT_FAILURE;
    }
    // reorganize matrices to CSR format for efficient multiplication
    TCSRMatrix *A_csr = coo_to_csr(A);
    TCSRMatrix *B_csr = coo_to_csr(B); 
    if (!A_csr || !B_csr) {
        fprintf(stderr, "Error converting matrices to CSR format.\n");

        free_csr_matrix(A_csr);
        free_csr_matrix(B_csr); 
        free_sparse_matrix(A);
        free_sparse_matrix(B);
        return EXIT_FAILURE;
    }

    // insert additional debugging or validation code here      
    // Example: print CSR matrix structure for verification
    // print_csr_matrix(A_csr);
    // print_csr_matrix(B_csr);
    //

    //Debugging information after converting to CSR format
    printf("Matrix A Loaded: %u x %u (%u NNZ)\n", A->nrows, A->ncols, A->nnz);
    printf("Matrix B Loaded: %u x %u (%u NNZ)\n", B->nrows, B->ncols, B->nnz);

    printf("Executing single-threaded baseline matrix calculation...\n");
    // Sequential baseline calculation
    // Sequential baseline calculation using COO format
    // TSparseMatrix *res_seq = spmm_sequential);
    // 

    TSparseMatrix *res_seq = spmm_csr(A_csr, B_csr);
    
    int thread_count[] = {1, 2, 4, 8, 16};
    int num_test = 5;
    bool all_success = true;

    for (int t = 0; t < num_test; t++) {
        int num_threads = thread_count[t];
        
        if (num_threads <= 1) 
            printf ("Executing 1 thread\n");
        else 
            printf("Executing %d thread%s\n", num_threads, num_threads == 1 ? "" : "s");
        
        
        TSparseMatrix *res_par = spmm_parallel(A_csr, B_csr, num_threads);

        bool success = verify_results(res_seq, res_par);
        free_sparse_matrix(res_par);

        if (success) {
        printf(">> SUCCESS: %d threads execution calculations mirror structural ground truth flawlessly!\n", num_threads);
        
        } else {
            printf(">> FAILURE: %d threads execution calculations have discrepancies between thread processing executions.\n", num_threads);
            all_success = false;
        }
        printf("\n");
    }
    
    free_sparse_matrix(A);
    free_sparse_matrix(B);
    free_sparse_matrix(res_seq);
    free_csr_matrix(A_csr);
    free_csr_matrix(B_csr); 


    if (all_success) {
        printf("\n>> Success: All thread counts (1, 2, 4, 8, 16) executed successfully!\n");
        return EXIT_SUCCESS;
    } else {
        printf("\n>> Failure: Some thread counts failed!\n");
        return EXIT_FAILURE;
    }
}

// ./run-verification SampleA.mtx SampleB.mtx
// ./run-verification tols4000.mtx tols4000.mtx

// output
// Loading sparse datasets into memory structures...
// Matrix A Loaded: 4000 x 4000 (8784 NNZ)
// Matrix B Loaded: 4000 x 4000 (8784 NNZ)
// Executing single-threaded baseline matrix calculation...
// Executing 1 thread
// Verifying matrix elements against ground truth (Tolerance = 1.000000e-07)...
// >> SUCCESS: 1 threads execution calculations mirror structural ground truth flawlessly!

// Executing 2 threads
// Verifying matrix elements against ground truth (Tolerance = 1.000000e-07)...
// >> SUCCESS: 2 threads execution calculations mirror structural ground truth flawlessly!

// Executing 4 threads
// Verifying matrix elements against ground truth (Tolerance = 1.000000e-07)...
// >> SUCCESS: 4 threads execution calculations mirror structural ground truth flawlessly!

// Executing 8 threads
// Verifying matrix elements against ground truth (Tolerance = 1.000000e-07)...
// >> SUCCESS: 8 threads execution calculations mirror structural ground truth flawlessly!

// Executing 16 threads
// Verifying matrix elements against ground truth (Tolerance = 1.000000e-07)...
// >> SUCCESS: 16 threads execution calculations mirror structural ground truth flawlessly!

// >> Success: All thread counts (1, 2, 4, 8, 16) executed successfully!