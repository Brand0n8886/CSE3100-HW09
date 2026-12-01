#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#include "matrix.h"

int main(int argc, char *argv[]) {  
    if (argc < 3) { //input check for two matrix files
        fprintf(stderr, "Usage: %s <A.mtx> <B.mtx>\n", argv[0]); //send reminder to user on reauireed files
        return 1;
    }

    TSparseMatrix *A = read_coo_matrix(argv[1]); //read grid [A] into memory
    TSparseMatrix *B = read_coo_matrix(argv[2]); //read grid [B] into memory
    //debug
    fprintf(stderr, "DEBUG - A loaded: %s\n", argv[1]);
    fprintf(stderr, "DEBUG - B loaded: %s\n", argv[2]);
    fprintf(stderr, "DEBUG - Read matrices A and B\n");

    fprintf(stderr, "DEBUG - A is NULL: %s\n", A ? "NO" : "YES");
    fprintf(stderr, "DEBUG - B is NULL: %s\n", B ? "NO" : "YES");

    if (!A || !B) { //if either grid is emplty or fails to read
        fprintf(stderr, "Failed to read matrices\n");
        return 1;
    }
    TCSRMatrix *A_csr = coo_to_csr(A);
    TCSRMatrix *B_csr = coo_to_csr(B);
    if (!A_csr || !B_csr) {
        fprintf(stderr, "Failed to convert matrices to CSR format\n");
        return 1;
    }

    clock_t start = clock(); //start timer
    TSparseMatrix *C = spmm_sequential(A, B); //do work: perform sequential SpMM of A and B
    clock_t end = clock(); //stop timer

    if (!C) {
        fprintf(stderr, "SpMM failed\n");
        return 1;
    }

    double elapsed_time = (double)(end - start) / CLOCKS_PER_SEC; // (stop-start)/ ticks per second
    fprintf(stderr, "Sequential SpMM took %f seconds\n", elapsed_time);

    // Print the result matrix C
    // int count = 0; counter reset for use if limit set to return only 10 valuse
    // for (unsigned int i = 0; i < C->nnz && count < 10; i = i + 1) { //walk thru every spot in answer grid (C) but stop after 10
    for (unsigned int i = 0; i < C->nnz; i = i + 1) { //remove limit of 10 - walk thru every spot in answer grid (C) 

        if (C->elements[i].val != 0.0) { //dont show empty elements
        // if (C->elements[i].val != 0.0) { //remove this to aee all the elements in answer grid (C) including zeros
            printf("C[%u][%u] = %f\n", C->elements[i].r, C->elements[i].c, C->elements[i].val);
            // count = count + 1; //remove limit - increment counter and use it to stop at 10

        }
    }

// printf("DEBUG - Finished sequential SpMM with %u non-zero elements\n", C->nnz);
printf ("Grid C size: %u x %u\n", C->nrows, C->ncols);
printf("Total cells in Grid C: %u\n", C->nnz);
printf( "Sequential SpMM took %.6f seconds\n", elapsed_time);

    free_sparse_matrix(A);
    free_sparse_matrix(B);
    free_sparse_matrix(C);    
    free(A_csr->row_ptr);
    free(A_csr->col_idx);
    free(A_csr->values);
    free(A_csr);  
    free(B_csr->row_ptr);
    free(B_csr->col_idx);
    free(B_csr->values);
    free(B_csr);


    return 0; //success
}