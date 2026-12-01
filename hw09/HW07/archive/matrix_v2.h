#ifndef __SPARSE_MATRIX_H__
#define __SPARSE_MATRIX_H__

typedef struct {
    int r;          // Row index
    int c;          // Column index
    double val;     // Matrix entry value
} COOElement;

typedef struct Matrix {
    unsigned int nrows;
    unsigned int ncols;
    unsigned int nnz;      // Total number of non-zero entries
    COOElement *elements;  // Array of non-zero elements
} TSparseMatrix;

typedef struct CSRMatrix {
    unsigned int nrows;
    unsigned int ncols;
    unsigned int nnz;
    int *row_ptr;
    int *col_idx;
    double *values;
} TCSRMatrix;


// Core APIs to be implemented and verified by your group

// I/O functions for reading and freeing sparse matrices
TSparseMatrix *read_coo_matrix(const char *filename);
void free_sparse_matrix(TSparseMatrix *m);

//COnversion
TSparseMatrix *read_coo_matrix(const char *filename);
void free_sparse_matrix(TSparseMatrix *m);
void print_csr_matrix(TCSRMatrix *m);


// Sparse matrix multiplication (SpMM) functions
TSparseMatrix *spmm_csr(TCSRMatrix *A, TCSRMatrix *B);
TSparseMatrix *spmm_parallel(TCSRMatrix *A, TCSRMatrix *B, int num_threads);

// Original sequential SpMM function
TSparseMatrix *spmm_sequential(TCSRMatrix *A, TCSRMatrix *B);


#endif