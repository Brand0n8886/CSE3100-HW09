# Makefile for High-Performance Parallel SpMM
TARGET_SEQ  = test-spmm-seq
TARGET_PAR  = test-spmm-par
TARGET_TEST = run-verification

# SRCS_CORE   = mmio.c mmul_sparse.c
# OBJS_CORE   = mmio.o mmul_sparse.o

SRCS_CORE   = mmio.c mmul_sparse_csr.c
OBJS_CORE   = mmio.o mmul_sparse_csr.o

CC          = gcc
CFLAGS      = -Wall -Wextra -pthread -O2 -g -std=c99

all: $(TARGET_SEQ) $(TARGET_PAR) $(TARGET_TEST)

$(TARGET_SEQ): main_seq.o $(OBJS_CORE)
	$(CC) $(CFLAGS) -o $@ $^

$(TARGET_PAR): main_par.o $(OBJS_CORE)
	$(CC) $(CFLAGS) -o $@ $^

$(TARGET_TEST): verify_tester.o $(OBJS_CORE)
	$(CC) $(CFLAGS) -o $@ $^

# insert for mmio.o warning suppression rule
mmio.o: mmio.c mmio.h
	$(CC) $(CFLAGS) -w -c mmio.c -o mmio.o

%.o: %.c matrix.h mmio.h
	$(CC) $(CFLAGS) -c $< -o $@

clean:
	rm -f *.o $(TARGET_SEQ) $(TARGET_PAR) $(TARGET_TEST)

.PHONY: all clean

# make clean && make
# output
# rm -f *.o test-spmm-seq test-spmm-par run-verification
# gcc -Wall -Wextra -pthread -O2 -g -std=c99 -c main_seq.c -o main_seq.o
# gcc -Wall -Wextra -pthread -O2 -g -std=c99 -w -c mmio.c -o mmio.o
# gcc -Wall -Wextra -pthread -O2 -g -std=c99 -c mmul_sparse_csr.c -o mmul_sparse_csr.o
# gcc -Wall -Wextra -pthread -O2 -g -std=c99 -o test-spmm-seq main_seq.o mmio.o mmul_sparse_csr.o
# gcc -Wall -Wextra -pthread -O2 -g -std=c99 -c main_par.c -o main_par.o
# gcc -Wall -Wextra -pthread -O2 -g -std=c99 -o test-spmm-par main_par.o mmio.o mmul_sparse_csr.o
# gcc -Wall -Wextra -pthread -O2 -g -std=c99 -c verify_tester.c -o verify_tester.o
# gcc -Wall -Wextra -pthread -O2 -g -std=c99 -o run-verification verify_tester.o mmio.o mmul_sparse_csr.o
