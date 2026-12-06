TARGET_SEQ  = spmv-csr5-seq     
TARGET_PAR  = spmv-csr5-par

SRCS_CORE   = mmio.c mmul_sparse.c csr5.c spmv_csr5.c
OBJS_CORE   = mmio.o mmul_sparse.o csr5.o spmv_csr5.o

 $(TARGET_SEQ): main_spmv.o $(OBJS_CORE)
 	$(CC) $(CFLAGS) -o $@ $^

$(TARGET_PAR): main_spmv.o $(OBJS_CORE)
 	$(CC) $(CFLAGS) -o $@ $^

 %.o: %.c matrix.h mmio.h csr5.h
 	$(CC) $(CFLAGS) -c $< -o $^

# Both binaries share the same main (main_spmv.c); the parallel binary
# just gets threads as argv[2]. Keep HW 7's targets unchanged so the
# report can compare COO SpMM vs CSR5 SpMV side by side. Requires -lm
