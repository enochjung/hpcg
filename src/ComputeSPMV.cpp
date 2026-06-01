
//@HEADER
// ***************************************************
//
// HPCG: High Performance Conjugate Gradient Benchmark
//
// Contact:
// Michael A. Heroux ( maherou@sandia.gov)
// Jack Dongarra     (dongarra@eecs.utk.edu)
// Piotr Luszczek    (luszczek@eecs.utk.edu)
//
// ***************************************************
//@HEADER

/*!
 @file ComputeSPMV.cpp

 HPCG routine
 */

#include "ComputeSPMV.hpp"

static int compute_spmv(const SparseMatrix *A, const Vector *x, Vector *y);

/*!
 Routine to compute sparse matrix vector product y = Ax where:
 Precondition: First call exchange_externals to get off-processor values of x

 This routine calls the reference SpMV implementation by default, but
 can be replaced by a custom, optimized routine suited for
 the target system.

 @param[in]  A the known system matrix
 @param[in]  x the known vector
 @param[out] y the On exit contains the result: Ax.

 @return returns 0 upon success and non-zero otherwise

 @see ComputeSPMV_ref
*/
int ComputeSPMV(const SparseMatrix &A, Vector &x, Vector &y) {
    A.isSpmvOptimized = true;
    return compute_spmv(&A, &x, &y);
}

/***********
 * [PSEUDO CODE]
 **
 * for i in 0..(nrow / 8) {
 *   for j in 0..8 {
 *     real_row_idx := i * 8 + j
 *     tmp[j, 0..8] = (VAL[0..8]*xv[COL[0..8]]) + (VAL[8..16]*xv[COL[8..16]]) + ...
 *   }
 *   reduce tmp[0..8, 0..8] to tmp[0..8, 1]
 *   update yv
 * }
 ***********/

// ELLPACK with block_size=32. Empty val to 0.
static int compute_spmv(const SparseMatrix *A, const Vector *x, Vector *y) {
    // spmv T2 2048 1 T2 2560 -1 1 8 1 t f t

    int nrow = A->optimizationData->nrow;
    const int* col = A->optimizationData->cols;
    const double* val = A->optimizationData->vals;
    const double* xv = x->values;
    double* tmp = A->optimizationData->tmp_64;
    double* yv = y->values;

    int i = 0;

    asm volatile(
    " kxnorw %%k0, %%k0, %%k1                          \t\n"
    " kxnorw %%k0, %%k0, %%k2                          \t\n"
    " kxnorw %%k0, %%k0, %%k3                          \t\n"
    " kxnorw %%k0, %%k0, %%k4                          \t\n"
    " vmovdqa (%[COL]), %%ymm0                         \t\n"
    " vmovdqa 0x20(%[COL]), %%ymm1                     \t\n"
    " vmovdqa 0x40(%[COL]), %%ymm2                     \t\n"
    " vmovdqa 0x60(%[COL]), %%ymm3                     \t\n"
    " vgatherdpd (%[X],%%ymm0,8), %%zmm9%{%%k1%}       \t\n"
    " vgatherdpd (%[X],%%ymm1,8), %%zmm10%{%%k2%}      \t\n"
    " vgatherdpd (%[X],%%ymm2,8), %%zmm11%{%%k3%}      \t\n"
    " vgatherdpd (%[X],%%ymm3,8), %%zmm12%{%%k4%}      \t\n"
    " vmovdqa 0x80(%[COL]), %%ymm0                     \t\n"
    " vmovdqa 0xa0(%[COL]), %%ymm1                     \t\n"
    " vmovdqa 0xc0(%[COL]), %%ymm2                     \t\n"
    " vmovdqa 0xe0(%[COL]), %%ymm3                     \t\n"
    " add $0x100, %[COL]                               \t\n"

    " nop                                              \t\n"
    " sar $0x3, %[NROW]                                \t\n"
    " movl $0x4, %[I]                                  \t\n"
    " loop_spmv:                                       \t\n"

    " kxnorw %%k0, %%k0, %%k1                          \t\n"
    " kxnorw %%k0, %%k0, %%k2                          \t\n"
    " kxnorw %%k0, %%k0, %%k3                          \t\n"
    " kxnorw %%k0, %%k0, %%k4                          \t\n"
    " prefetcht2 0x800(%[COL])                         \t\n"
    " prefetcht2 0x840(%[COL])                         \t\n"
    " vmovdqa (%[COL]), %%ymm4                         \t\n"
    " vmovdqa 0x20(%[COL]), %%ymm5                     \t\n"
    " vmovdqa 0x40(%[COL]), %%ymm6                     \t\n"
    " vmovdqa 0x60(%[COL]), %%ymm7                     \t\n"
    " vgatherdpd (%[X],%%ymm0,8), %%zmm13%{%%k1%}      \t\n"
    " vgatherdpd (%[X],%%ymm1,8), %%zmm14%{%%k2%}      \t\n"
    " vgatherdpd (%[X],%%ymm2,8), %%zmm15%{%%k3%}      \t\n"
    " vgatherdpd (%[X],%%ymm3,8), %%zmm16%{%%k4%}      \t\n"
    " vmulpd (%[VAL]), %%zmm9, %%zmm8                  \t\n"
    " vfmadd231pd 0x40(%[VAL]), %%zmm10, %%zmm8        \t\n"
    " vfmadd231pd 0x80(%[VAL]), %%zmm11, %%zmm8        \t\n"
    " vfmadd231pd 0xc0(%[VAL]), %%zmm12, %%zmm8        \t\n"
    " prefetcht2 0xa00(%[VAL])                         \t\n"
    " prefetcht2 0xa40(%[VAL])                         \t\n"
    " prefetcht2 0xa80(%[VAL])                         \t\n"
    " prefetcht2 0xac0(%[VAL])                         \t\n"
    " vmovupd %%zmm8, (%[TMP])                         \t\n"
    " add $0x80, %[COL]                                \t\n"
    " add $0x100, %[VAL]                               \t\n"
    " add $0x40, %[TMP]                                \t\n"

    " kxnorw %%k0, %%k0, %%k1                          \t\n"
    " kxnorw %%k0, %%k0, %%k2                          \t\n"
    " kxnorw %%k0, %%k0, %%k3                          \t\n"
    " kxnorw %%k0, %%k0, %%k4                          \t\n"
    " prefetcht2 0x800(%[COL])                         \t\n"
    " prefetcht2 0x840(%[COL])                         \t\n"
    " vmovdqa (%[COL]), %%ymm0                         \t\n"
    " vmovdqa 0x20(%[COL]), %%ymm1                     \t\n"
    " vmovdqa 0x40(%[COL]), %%ymm2                     \t\n"
    " vmovdqa 0x60(%[COL]), %%ymm3                     \t\n"
    " vgatherdpd (%[X],%%ymm4,8), %%zmm9%{%%k1%}       \t\n"
    " vgatherdpd (%[X],%%ymm5,8), %%zmm10%{%%k2%}      \t\n"
    " vgatherdpd (%[X],%%ymm6,8), %%zmm11%{%%k3%}      \t\n"
    " vgatherdpd (%[X],%%ymm7,8), %%zmm12%{%%k4%}      \t\n"
    " vmulpd (%[VAL]), %%zmm13, %%zmm8                 \t\n"
    " vfmadd231pd 0x40(%[VAL]), %%zmm14, %%zmm8        \t\n"
    " vfmadd231pd 0x80(%[VAL]), %%zmm15, %%zmm8        \t\n"
    " vfmadd231pd 0xc0(%[VAL]), %%zmm16, %%zmm8        \t\n"
    " prefetcht2 0xa00(%[VAL])                         \t\n"
    " prefetcht2 0xa40(%[VAL])                         \t\n"
    " prefetcht2 0xa80(%[VAL])                         \t\n"
    " prefetcht2 0xac0(%[VAL])                         \t\n"
    " vmovupd %%zmm8, (%[TMP])                         \t\n"
    " add $0x80, %[COL]                                \t\n"
    " add $0x100, %[VAL]                               \t\n"
    " add $0x40, %[TMP]                                \t\n"

    " sub $0x1, %[I]                                   \t\n"
    " jnz loop_spmv                                    \t\n"
    " sub $0x200, %[TMP]                               \t\n"

    " movl $0x33, %[I]                                 \t\n"
    " kmovw %[I], %%k1                                 \t\n"
    " knotw %%k1, %%k2                                 \t\n"
    " vmovupd (%[TMP]), %%zmm4                         \t\n"
    " vmovupd 0x40(%[TMP]), %%zmm5                     \t\n"
    " vmovupd 0x80(%[TMP]), %%zmm6                     \t\n"
    " vmovupd 0xc0(%[TMP]), %%zmm7                     \t\n"
    " vmovupd 0x100(%[TMP]), %%zmm13                   \t\n"
    " vmovupd 0x140(%[TMP]), %%zmm14                   \t\n"
    " vmovupd 0x180(%[TMP]), %%zmm15                   \t\n"
    " vinsertf64x4 $0x0, %%ymm4, %%zmm13, %%zmm16      \t\n"
    " valignq $0x4, %%zmm4, %%zmm13, %%zmm13           \t\n"
    " vaddpd %%zmm13, %%zmm16, %%zmm16                 \t\n"
    " vinsertf64x4 $0x0, %%ymm5, %%zmm14, %%zmm4       \t\n"
    " valignq $0x4, %%zmm5, %%zmm14, %%zmm14           \t\n"
    " vaddpd %%zmm14, %%zmm4, %%zmm4                   \t\n"
    " vinsertf64x4 $0x0, %%ymm6, %%zmm15, %%zmm5       \t\n"
    " valignq $0x4, %%zmm6, %%zmm15, %%zmm15           \t\n"
    " vaddpd %%zmm15, %%zmm5, %%zmm5                   \t\n"
    " vinsertf64x4 $0x0, %%ymm7, %%zmm8, %%zmm6        \t\n"
    " valignq $0x4, %%zmm7, %%zmm8, %%zmm8             \t\n"
    " vaddpd %%zmm8, %%zmm6, %%zmm6                    \t\n"
    " vmovupd %%zmm5, %%zmm7                           \t\n"
    " vpermpd $0x4e, %%zmm16, %%zmm5%{%%k1%}           \t\n"
    " vpermpd $0x4e, %%zmm7, %%zmm16%{%%k2%}           \t\n"
    " vaddpd %%zmm5, %%zmm16, %%zmm7                   \t\n"
    " vmovupd %%zmm6, %%zmm5                           \t\n"
    " vpermpd $0x4e, %%zmm4, %%zmm6%{%%k1%}            \t\n"
    " vpermpd $0x4e, %%zmm5, %%zmm4%{%%k2%}            \t\n"
    " vaddpd %%zmm6, %%zmm4, %%zmm5                    \t\n"
    " vshufpd $0xaa, %%zmm5, %%zmm7, %%zmm4            \t\n"
    " vshufpd $0x55, %%zmm5, %%zmm7, %%zmm7            \t\n"
    " vaddpd %%zmm7, %%zmm4, %%zmm4                    \t\n"
    " vmovupd %%zmm4, (%[Y])                           \t\n"

    " add $0x40, %[Y]                                  \t\n"
    " movl $0x4, %[I]                                  \t\n"
    " sub $0x1, %[NROW]                                \t\n"
    " jnz loop_spmv                                    \t\n"
    : [NROW]"+r"(nrow), [COL]"+r"(col), [X]"+r"(xv), [VAL]"+r"(val), [TMP]"+r"(tmp), [Y]"+r"(yv), [I]"+r"(i)
    :
    : "zmm0", "zmm1", "zmm2", "zmm3", "zmm4", "zmm5", "zmm6", "zmm7", "zmm8", "zmm9", "zmm10", "zmm11", "zmm12", "zmm13", "zmm14", "zmm15", "zmm16", "k1", "k2", "k3", "k4"
    );

    return 0;
}
