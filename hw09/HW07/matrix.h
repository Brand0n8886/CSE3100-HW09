#ifndef __SPARSE_MATRIX_H__
#define __SPARSE_MATRIX_H__

typedef struct { //description of single non-zero element in sparse matrix
    int r;          // Row index
    int c;          // Column index
    double val;     // Matrix entry value
} COOElement;

typedef struct Matrix { //description of sparse matrix structure
    unsigned int nrows;
    unsigned int ncols;
    unsigned int nnz;      // Total number of non-zero entries
    COOElement *elements;  // Array of non-zero elements
} TSparseMatrix;

typedef struct CSRMatrix { //description of reorganizad CSR matrix structure
    unsigned int nrows;
    unsigned int ncols;
    unsigned int nnz;
    int *row_ptr;
    int *col_idx;
    double *values;
} TCSRMatrix;

typedef struct { //assign data for each thread in parallel SpMM
    TCSRMatrix *A;
    TCSRMatrix *B;
    unsigned int ncols;
    unsigned int row_start;
    unsigned int row_end;
    double *acc;
} ThreadData;



// Core APIs to be implemented and verified by your group

// I/O functions for reading and freeing sparse matrices
TSparseMatrix *read_coo_matrix(const char *filename);
void free_sparse_matrix(TSparseMatrix *m);

//COnversion
TCSRMatrix *coo_to_csr(TSparseMatrix *coo); // Convert COO matrix to CSR matrix
void free_csr_matrix(TCSRMatrix *m);
//void print_csr_matrix(TCSRMatrix *m);


// Sparse matrix multiplication (SpMM) functions
TSparseMatrix *spmm_csr(TCSRMatrix *A, TCSRMatrix *B); //single-threaded SpMM using CSR format
TSparseMatrix *spmm_parallel(TCSRMatrix *A, TCSRMatrix *B, int num_threads); //parallel SpMM using CSR

// Original sequential SpMM function
TSparseMatrix *spmm_sequential(TSparseMatrix *A, TSparseMatrix *B); 


#endif