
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
 @file ComputeSYMGS.cpp

 HPCG routine
 */

#include "ComputeSYMGS.hpp"
#include <assert.h>
#include <stdio.h>

static int compute_symgs(const SparseMatrix *A, const Vector *r, Vector *x);
static int compute_symgs_myref(const SparseMatrix *A, const Vector *r, Vector *x);

/*!
  Routine to compute one step of symmetric Gauss-Seidel:

  Assumption about the structure of matrix A:
  - Each row 'i' of the matrix has nonzero diagonal value whose address is matrixDiagonal[i]
  - Entries in row 'i' are ordered such that:
       - lower triangular terms are stored before the diagonal element.
       - upper triangular terms are stored after the diagonal element.
       - No other assumptions are made about entry ordering.

  Symmetric Gauss-Seidel notes:
  - We use the input vector x as the RHS and start with an initial guess for y of all zeros.
  - We perform one forward sweep.  Since y is initially zero we can ignore the upper triangular terms of A.
  - We then perform one back sweep.
       - For simplicity we include the diagonal contribution in the for-j loop, then correct the sum after

  @param[in] A the known system matrix
  @param[in] r the input vector
  @param[inout] x On entry, x should contain relevant values, on exit x contains the result of one symmetric GS sweep with r as the RHS.

  @return returns 0 upon success and non-zero otherwise

  @warning Early versions of this kernel (Version 1.1 and earlier) had the r and x arguments in reverse order, and out of sync with other kernels.

  @see ComputeSYMGS_ref
*/
int ComputeSYMGS( const SparseMatrix & A, const Vector & r, Vector & x) {
    //return compute_symgs_myref(&A, &r, &x);
    return compute_symgs(&A, &r, &x);
}

static int compute_symgs_myref(const SparseMatrix *A, const Vector *r, Vector *x) {
    const int     nrow = A->optimizationData->nrow;
    const int*    cols = A->optimizationData->cols;
    const double* vals = A->optimizationData->vals;
    double*          p = A->optimizationData->tmp_nrow;

    const double*   rv = r->values;
    double*         xv = x->values;

    // p_0 = -(U+D)x_0
    for (int i=0; i<nrow; ++i) {
        double sum = 0.0;

        for (int j=16; j<32; ++j) {
            sum -= vals[i*32 + j] * xv[cols[i*32 + j]];
        }
        p[i] = sum;
    }

    // x_1 = trsv(L, r+p_0) + x_0
    // p_1 = r-Lx_0
    for (int i=0; i<nrow; ++i) {
        double sum = rv[i];

        for (int j=0; j<16; ++j) {
            sum -= vals[i*32 + j] * xv[cols[i*32 + j]];
        }

        xv[i] += (sum + p[i]) / vals[i*32 + 16];
        p[i] = sum;
    }

    // x_2 = trsv(D+U, p_1) + x_1
    for (int i=nrow-1; i>=0; --i) {
        double sum = p[i];

        for (int j=16; j<32; ++j) {
            sum -= vals[i*32 + j] * xv[cols[i*32 + j]];
        }
        xv[i] += sum / vals[i*32 + 16];
    }

    return 0;
}

static int symgs(
    int nrow,
    const int* ucol,
    const int* lcol,
    const double* uval,
    const double* lval,
    double* x,
    double* tmp,
    double* p,
    const double* d,
    const double* r
);
static int compute_symgs(const SparseMatrix *A, const Vector *r, Vector *x) {
    int nrow = A->optimizationData->nrow;
    const int* ucol = A->optimizationData->cols + 16;
    const int* lcol = A->optimizationData->cols;
    const double* uval = A->optimizationData->vals + 16;
    const double* lval = A->optimizationData->vals;
    double* xv = x->values;
    double* tmp = A->optimizationData->tmp_64;
    double* pv = A->optimizationData->tmp_nrow;
    const double* invd = A->optimizationData->invd;
    const double* rv = r->values;

    return symgs(nrow, ucol, lcol, uval, lval, xv, tmp, pv, invd, rv);
}

// symgs 32 T2 2048 1 1 T2 2560 -1 -1 0 0 8 8 t f t
// +
// symgs 32 T2 2048 1 1 T2 2560 -1 -1 0 0 8 1 t t t
static int symgs(
    int nrow,
    const int* ucol,
    const int* lcol,
    const double* uval,
    const double* lval,
    double* x,
    double* tmp,
    double* p,
    const double* d,
    const double* r
) {
    int i;
    int imm_nrow = nrow;
    double* imm_x = x;
    double* imm_p = p;
    const double* imm_d = d;
    const int* imm_ucol = ucol;
    const double* imm_uval = uval;
    

    asm volatile(
    " vmovdqa (%[UCOL]), %%ymm0                        \t\n"
    " vmovdqa 0x20(%[UCOL]), %%ymm1                    \t\n"
    " add $0x80, %[UCOL]                               \t\n"

    " sar $0x3, %[NROW]                                \t\n"
    " movl $0x4, %[I]                                  \t\n"
    " loop_c:                                          \t\n"

    " kxnorw %%k0, %%k0, %%k1                          \t\n"
    " kxnorw %%k0, %%k0, %%k2                          \t\n"
    " prefetcht2 0x800(%[UCOL])                        \t\n"
    " vmovdqa (%[UCOL]), %%ymm2                        \t\n"
    " vmovdqa 0x20(%[UCOL]), %%ymm3                    \t\n"
    " vgatherdpd (%[X],%%ymm0,8), %%zmm5%{%%k1%}       \t\n"
    " vgatherdpd (%[X],%%ymm1,8), %%zmm6%{%%k2%}       \t\n"
    " vmulpd (%[UVAL]), %%zmm5, %%zmm4                 \t\n"
    " vfnmsub231pd 0x40(%[UVAL]), %%zmm6, %%zmm4       \t\n"
    " prefetcht2 0xa00(%[UVAL])                        \t\n"
    " prefetcht2 0xa40(%[UVAL])                        \t\n"
    " vmovupd %%zmm4, (%[TMP])                         \t\n"
    " add $0x80, %[UCOL]                               \t\n"
    " add $0x100, %[UVAL]                              \t\n"
    " add $0x40, %[TMP]                                \t\n"

    " kxnorw %%k0, %%k0, %%k1                          \t\n"
    " kxnorw %%k0, %%k0, %%k2                          \t\n"
    " prefetcht2 0x800(%[UCOL])                        \t\n"
    " vmovdqa (%[UCOL]), %%ymm0                        \t\n"
    " vmovdqa 0x20(%[UCOL]), %%ymm1                    \t\n"
    " vgatherdpd (%[X],%%ymm2,8), %%zmm5%{%%k1%}       \t\n"
    " vgatherdpd (%[X],%%ymm3,8), %%zmm6%{%%k2%}       \t\n"
    " vmulpd (%[UVAL]), %%zmm5, %%zmm4                 \t\n"
    " vfnmsub231pd 0x40(%[UVAL]), %%zmm6, %%zmm4       \t\n"
    " prefetcht2 0xa00(%[UVAL])                        \t\n"
    " prefetcht2 0xa40(%[UVAL])                        \t\n"
    " vmovupd %%zmm4, (%[TMP])                         \t\n"
    " add $0x80, %[UCOL]                               \t\n"
    " add $0x100, %[UVAL]                              \t\n"
    " add $0x40, %[TMP]                                \t\n"

    " sub $0x1, %[I]                                   \t\n"
    " jnz loop_c                                       \t\n"
    " sub $0x200, %[TMP]                               \t\n"

    " movl $0x33, %[I]                                 \t\n"
    " kmovw %[I], %%k1                                 \t\n"
    " knotw %%k1, %%k2                                 \t\n"
    " vmovupd (%[TMP]), %%zmm2                         \t\n"
    " vmovupd 0x40(%[TMP]), %%zmm3                     \t\n"
    " vmovupd 0x80(%[TMP]), %%zmm5                     \t\n"
    " vmovupd 0xc0(%[TMP]), %%zmm6                     \t\n"
    " vmovupd 0x100(%[TMP]), %%zmm7                    \t\n"
    " vmovupd 0x140(%[TMP]), %%zmm8                    \t\n"
    " vmovupd 0x180(%[TMP]), %%zmm9                    \t\n"
    " vinsertf64x4 $0x0, %%ymm2, %%zmm7, %%zmm10       \t\n"
    " valignq $0x4, %%zmm2, %%zmm7, %%zmm7             \t\n"
    " vaddpd %%zmm7, %%zmm10, %%zmm10                  \t\n"
    " vinsertf64x4 $0x0, %%ymm3, %%zmm8, %%zmm2        \t\n"
    " valignq $0x4, %%zmm3, %%zmm8, %%zmm8             \t\n"
    " vaddpd %%zmm8, %%zmm2, %%zmm2                    \t\n"
    " vinsertf64x4 $0x0, %%ymm5, %%zmm9, %%zmm3        \t\n"
    " valignq $0x4, %%zmm5, %%zmm9, %%zmm9             \t\n"
    " vaddpd %%zmm9, %%zmm3, %%zmm3                    \t\n"
    " vinsertf64x4 $0x0, %%ymm6, %%zmm4, %%zmm5        \t\n"
    " valignq $0x4, %%zmm6, %%zmm4, %%zmm4             \t\n"
    " vaddpd %%zmm4, %%zmm5, %%zmm5                    \t\n"
    " vmovupd %%zmm3, %%zmm4                           \t\n"
    " vpermpd $0x4e, %%zmm10, %%zmm3%{%%k1%}           \t\n"
    " vpermpd $0x4e, %%zmm4, %%zmm10%{%%k2%}           \t\n"
    " vaddpd %%zmm3, %%zmm10, %%zmm4                   \t\n"
    " vmovupd %%zmm5, %%zmm3                           \t\n"
    " vpermpd $0x4e, %%zmm2, %%zmm5%{%%k1%}            \t\n"
    " vpermpd $0x4e, %%zmm3, %%zmm2%{%%k2%}            \t\n"
    " vaddpd %%zmm5, %%zmm2, %%zmm3                    \t\n"
    " vshufpd $0xaa, %%zmm3, %%zmm4, %%zmm2            \t\n"
    " vshufpd $0x55, %%zmm3, %%zmm4, %%zmm4            \t\n"
    " vaddpd %%zmm4, %%zmm2, %%zmm2                    \t\n"
    " vmovupd %%zmm2, (%[P])                           \t\n"

    " add $0x40, %[P]                                  \t\n"
    " movl $0x4, %[I]                                  \t\n"
    " sub $0x1, %[NROW]                                \t\n"
    " jnz loop_c                                       \t\n"
    : [NROW]"+r"(nrow), [UCOL]"+r"(ucol), [UVAL]"+r"(uval), [X]"+r"(x), [TMP]"+r"(tmp), [I]"+r"(i), [P]"+r"(p), [D]"+r"(d), [R]"+r"(r)
    :
    : "zmm0", "zmm1", "zmm2", "zmm3", "zmm4", "zmm5", "zmm6", "zmm7", "zmm8", "zmm9", "zmm10", "k1", "k2"
    );


    p = imm_p;
    nrow = imm_nrow;


    if (nrow >= 72) {
        asm volatile(
        " vmovdqa (%[LCOL]), %%ymm0                        \t\n"
        " vmovdqa 0x20(%[LCOL]), %%ymm1                    \t\n"
        " add $0x80, %[LCOL]                               \t\n"

        " movl $0x20, %[I]                                 \t\n"
        " loop_f0:                                         \t\n"

        " kxnorw %%k0, %%k0, %%k1                          \t\n"
        " kxnorw %%k0, %%k0, %%k2                          \t\n"
        " vmovdqa (%[LCOL]), %%ymm2                        \t\n"
        " vmovdqa 0x20(%[LCOL]), %%ymm3                    \t\n"
        " vgatherdpd (%[IMM_X],%%ymm0,8), %%zmm5%{%%k1%}   \t\n"
        " vgatherdpd (%[IMM_X],%%ymm1,8), %%zmm6%{%%k2%}   \t\n"
        " vmulpd (%[LVAL]), %%zmm5, %%zmm4                 \t\n"
        " vfnmsub231pd 0x40(%[LVAL]), %%zmm6, %%zmm4       \t\n"
        " add $0x80, %[LCOL]                               \t\n"
        " add $0x100, %[LVAL]                              \t\n"
        " vmovupd %%zmm2, %%zmm0                           \t\n"
        " vmovupd %%zmm3, %%zmm1                           \t\n"


        " vextractf64x4 $0x1, %%zmm4, %%ymm2               \t\n"
        " vaddpd %%ymm4, %%ymm2, %%ymm2                    \t\n"
        " vextractf128 $0x1, %%ymm2, %%xmm3                \t\n"
        " vaddpd %%xmm2, %%xmm3, %%xmm3                    \t\n"
        " vhaddpd %%xmm3, %%xmm3, %%xmm3                   \t\n"
        " vmovsd (%[D]), %%xmm4                            \t\n"
        " vaddsd (%[R]), %%xmm3, %%xmm3                    \t\n"
        " vmovupd %%xmm3, %%xmm2                           \t\n"
        " vaddsd (%[P]), %%xmm3, %%xmm3                    \t\n"
        " vfmadd213sd (%[X]), %%xmm4, %%xmm3               \t\n"
        " vmovsd %%xmm3, (%[X])                            \t\n"
        " vmovsd %%xmm2, (%[P])                            \t\n"

        " add $0x8, %[X]                                   \t\n"
        " add $0x8, %[P]                                   \t\n"
        " add $0x8, %[D]                                   \t\n"
        " add $0x8, %[R]                                   \t\n"
        " sub $0x1, %[I]                                   \t\n"
        " jnz loop_f0                                      \t\n"
    
        " sub $0x40, %[NROW]                               \t\n"
    
        " sar $0x3, %[NROW]                                \t\n"
        " movl $0x4, %[I]                                  \t\n"
        " loop_f1:                                         \t\n"
    
        " kxnorw %%k0, %%k0, %%k1                          \t\n"
        " kxnorw %%k0, %%k0, %%k2                          \t\n"
        " prefetcht2 0x800(%[LCOL])                        \t\n"
        " vmovdqa (%[LCOL]), %%ymm2                        \t\n"
        " vmovdqa 0x20(%[LCOL]), %%ymm3                    \t\n"
        " vgatherdpd (%[IMM_X],%%ymm0,8), %%zmm5%{%%k1%}   \t\n"
        " vgatherdpd (%[IMM_X],%%ymm1,8), %%zmm6%{%%k2%}   \t\n"
        " vmulpd (%[LVAL]), %%zmm5, %%zmm4                 \t\n"
        " vfnmsub231pd 0x40(%[LVAL]), %%zmm6, %%zmm4       \t\n"
        " prefetcht2 0xa00(%[LVAL])                        \t\n"
        " prefetcht2 0xa40(%[LVAL])                        \t\n"
        " vmovupd %%zmm4, (%[TMP])                         \t\n"
        " add $0x80, %[LCOL]                               \t\n"
        " add $0x100, %[LVAL]                              \t\n"
        " add $0x40, %[TMP]                                \t\n"
    
        " kxnorw %%k0, %%k0, %%k1                          \t\n"
        " kxnorw %%k0, %%k0, %%k2                          \t\n"
        " prefetcht2 0x800(%[LCOL])                        \t\n"
        " vmovdqa (%[LCOL]), %%ymm0                        \t\n"
        " vmovdqa 0x20(%[LCOL]), %%ymm1                    \t\n"
        " vgatherdpd (%[IMM_X],%%ymm2,8), %%zmm5%{%%k1%}   \t\n"
        " vgatherdpd (%[IMM_X],%%ymm3,8), %%zmm6%{%%k2%}   \t\n"
        " vmulpd (%[LVAL]), %%zmm5, %%zmm4                 \t\n"
        " vfnmsub231pd 0x40(%[LVAL]), %%zmm6, %%zmm4       \t\n"
        " prefetcht2 0xa00(%[LVAL])                        \t\n"
        " prefetcht2 0xa40(%[LVAL])                        \t\n"
        " vmovupd %%zmm4, (%[TMP])                         \t\n"
        " add $0x80, %[LCOL]                               \t\n"
        " add $0x100, %[LVAL]                              \t\n"
        " add $0x40, %[TMP]                                \t\n"
    
        " sub $0x1, %[I]                                   \t\n"
        " jnz loop_f1                                      \t\n"
        " sub $0x200, %[TMP]                               \t\n"
    
        " movl $0x33, %[I]                                 \t\n"
        " kmovw %[I], %%k1                                 \t\n"
        " knotw %%k1, %%k2                                 \t\n"
        " vmovupd (%[TMP]), %%zmm2                         \t\n"
        " vmovupd 0x40(%[TMP]), %%zmm3                     \t\n"
        " vmovupd 0x80(%[TMP]), %%zmm5                     \t\n"
        " vmovupd 0xc0(%[TMP]), %%zmm6                     \t\n"
        " vmovupd 0x100(%[TMP]), %%zmm7                    \t\n"
        " vmovupd 0x140(%[TMP]), %%zmm8                    \t\n"
        " vmovupd 0x180(%[TMP]), %%zmm9                    \t\n"
        " vinsertf64x4 $0x0, %%ymm2, %%zmm7, %%zmm10       \t\n"
        " valignq $0x4, %%zmm2, %%zmm7, %%zmm7             \t\n"
        " vaddpd %%zmm7, %%zmm10, %%zmm10                  \t\n"
        " vinsertf64x4 $0x0, %%ymm3, %%zmm8, %%zmm2        \t\n"
        " valignq $0x4, %%zmm3, %%zmm8, %%zmm8             \t\n"
        " vaddpd %%zmm8, %%zmm2, %%zmm2                    \t\n"
        " vinsertf64x4 $0x0, %%ymm5, %%zmm9, %%zmm3        \t\n"
        " valignq $0x4, %%zmm5, %%zmm9, %%zmm9             \t\n"
        " vaddpd %%zmm9, %%zmm3, %%zmm3                    \t\n"
        " vinsertf64x4 $0x0, %%ymm6, %%zmm4, %%zmm5        \t\n"
        " valignq $0x4, %%zmm6, %%zmm4, %%zmm4             \t\n"
        " vaddpd %%zmm4, %%zmm5, %%zmm5                    \t\n"
        " vmovupd %%zmm3, %%zmm4                           \t\n"
        " vpermpd $0x4e, %%zmm10, %%zmm3%{%%k1%}           \t\n"
        " vpermpd $0x4e, %%zmm4, %%zmm10%{%%k2%}           \t\n"
        " vaddpd %%zmm3, %%zmm10, %%zmm4                   \t\n"
        " vmovupd %%zmm5, %%zmm3                           \t\n"
        " vpermpd $0x4e, %%zmm2, %%zmm5%{%%k1%}            \t\n"
        " vpermpd $0x4e, %%zmm3, %%zmm2%{%%k2%}            \t\n"
        " vaddpd %%zmm5, %%zmm2, %%zmm3                    \t\n"
        " vshufpd $0xaa, %%zmm3, %%zmm4, %%zmm2            \t\n"
        " vshufpd $0x55, %%zmm3, %%zmm4, %%zmm4            \t\n"
        " vaddpd %%zmm4, %%zmm2, %%zmm2                    \t\n"
        " vmovupd (%[D]), %%zmm4                           \t\n"
        " vaddpd (%[R]), %%zmm2, %%zmm2                    \t\n"
        " vmovupd %%zmm2, %%zmm3                           \t\n"
        " vaddpd (%[P]), %%zmm2, %%zmm2                    \t\n"
        " vfmadd213pd (%[X]), %%zmm4, %%zmm2               \t\n"
        " vmovupd %%zmm2, (%[X])                           \t\n"
        " vmovupd %%zmm3, (%[P])                           \t\n"
    
        " add $0x40, %[X]                                  \t\n"
        " add $0x40, %[P]                                  \t\n"
        " add $0x40, %[D]                                  \t\n"
        " add $0x40, %[R]                                  \t\n"
        " movl $0x4, %[I]                                  \t\n"
        " sub $0x1, %[NROW]                                \t\n"
        " jnz loop_f1                                      \t\n"
    
        " movl $0x20, %[I]                                 \t\n"
        " loop_f2:                                         \t\n"
    
        " kxnorw %%k0, %%k0, %%k1                          \t\n"
        " kxnorw %%k0, %%k0, %%k2                          \t\n"
        " vmovdqa (%[LCOL]), %%ymm2                        \t\n"
        " vmovdqa 0x20(%[LCOL]), %%ymm3                    \t\n"
        " vgatherdpd (%[IMM_X],%%ymm0,8), %%zmm5%{%%k1%}   \t\n"
        " vgatherdpd (%[IMM_X],%%ymm1,8), %%zmm6%{%%k2%}   \t\n"
        " vmulpd (%[LVAL]), %%zmm5, %%zmm4                 \t\n"
        " vfnmsub231pd 0x40(%[LVAL]), %%zmm6, %%zmm4       \t\n"
        " add $0x80, %[LCOL]                               \t\n"
        " add $0x100, %[LVAL]                              \t\n"
        " vmovupd %%zmm2, %%zmm0                           \t\n"
        " vmovupd %%zmm3, %%zmm1                           \t\n"


        " vextractf64x4 $0x1, %%zmm4, %%ymm2               \t\n"
        " vaddpd %%ymm4, %%ymm2, %%ymm2                    \t\n"
        " vextractf128 $0x1, %%ymm2, %%xmm3                \t\n"
        " vaddpd %%xmm2, %%xmm3, %%xmm3                    \t\n"
        " vhaddpd %%xmm3, %%xmm3, %%xmm3                   \t\n"
        " vmovsd (%[D]), %%xmm4                            \t\n"
        " vaddsd (%[R]), %%xmm3, %%xmm3                    \t\n"
        " vmovupd %%xmm3, %%xmm2                           \t\n"
        " vaddsd (%[P]), %%xmm3, %%xmm3                    \t\n"
        " vfmadd213sd (%[X]), %%xmm4, %%xmm3               \t\n"
        " vmovsd %%xmm3, (%[X])                            \t\n"
        " vmovsd %%xmm2, (%[P])                            \t\n"

        " add $0x8, %[X]                                   \t\n"
        " add $0x8, %[P]                                   \t\n"
        " add $0x8, %[D]                                   \t\n"
        " add $0x8, %[R]                                   \t\n"
        " sub $0x1, %[I]                                   \t\n"
        " jnz loop_f2                                      \t\n"
        : [NROW]"+r"(nrow), [LCOL]"+r"(lcol), [LVAL]"+r"(lval), [X]"+r"(x), [IMM_X]"+r"(imm_x), [TMP]"+r"(tmp), [I]"+r"(i), [P]"+r"(p), [D]"+r"(d), [R]"+r"(r)
        :
        : "zmm0", "zmm1", "zmm2", "zmm3", "zmm4", "zmm5", "zmm6", "zmm7", "zmm8", "zmm9", "zmm10", "k1", "k2"
        );
    } else {
        asm volatile(
        " vmovdqa (%[LCOL]), %%ymm0                        \t\n"
        " vmovdqa 0x20(%[LCOL]), %%ymm1                    \t\n"
        " add $0x80, %[LCOL]                               \t\n"

        " loop_f3:                                         \t\n"

        " kxnorw %%k0, %%k0, %%k1                          \t\n"
        " kxnorw %%k0, %%k0, %%k2                          \t\n"
        " prefetcht2 0x800(%[LCOL])                        \t\n"
        " vmovdqa (%[LCOL]), %%ymm2                        \t\n"
        " vmovdqa 0x20(%[LCOL]), %%ymm3                    \t\n"
        " vgatherdpd (%[IMM_X],%%ymm0,8), %%zmm5%{%%k1%}   \t\n"
        " vgatherdpd (%[IMM_X],%%ymm1,8), %%zmm6%{%%k2%}   \t\n"
        " vmulpd (%[LVAL]), %%zmm5, %%zmm4                 \t\n"
        " vfnmsub231pd 0x40(%[LVAL]), %%zmm6, %%zmm4       \t\n"
        " prefetcht2 0xa00(%[LVAL])                        \t\n"
        " prefetcht2 0xa40(%[LVAL])                        \t\n"
        " add $0x80, %[LCOL]                               \t\n"
        " add $0x100, %[LVAL]                              \t\n"
        " vmovupd %%zmm2, %%zmm0                           \t\n"
        " vmovupd %%zmm3, %%zmm1                           \t\n"


        " vextractf64x4 $0x1, %%zmm4, %%ymm2               \t\n"
        " vaddpd %%ymm4, %%ymm2, %%ymm2                    \t\n"
        " vextractf128 $0x1, %%ymm2, %%xmm3                \t\n"
        " vaddpd %%xmm2, %%xmm3, %%xmm3                    \t\n"
        " vhaddpd %%xmm3, %%xmm3, %%xmm3                   \t\n"
        " vmovsd (%[D]), %%xmm4                            \t\n"
        " vaddsd (%[R]), %%xmm3, %%xmm3                    \t\n"
        " vmovupd %%xmm3, %%xmm2                           \t\n"
        " vaddsd (%[P]), %%xmm3, %%xmm3                    \t\n"
        " vfmadd213sd (%[X]), %%xmm4, %%xmm3               \t\n"
        " vmovsd %%xmm3, (%[X])                            \t\n"
        " vmovsd %%xmm2, (%[P])                            \t\n"

        " add $0x8, %[X]                                   \t\n"
        " add $0x8, %[P]                                   \t\n"
        " add $0x8, %[D]                                   \t\n"
        " add $0x8, %[R]                                   \t\n"
        " sub $0x1, %[NROW]                                \t\n"
        " jnz loop_f3                                      \t\n"

        : [NROW]"+r"(nrow), [LCOL]"+r"(lcol), [LVAL]"+r"(lval), [X]"+r"(x), [IMM_X]"+r"(imm_x), [TMP]"+r"(tmp), [I]"+r"(i), [P]"+r"(p), [D]"+r"(d), [R]"+r"(r)
        :
        : "zmm0", "zmm1", "zmm2", "zmm3", "zmm4", "zmm5", "zmm6", "k1", "k2"
        );
    }


    nrow = imm_nrow;
    x = imm_x + nrow;
    p = imm_p + nrow;
    d = imm_d + nrow;
    ucol = imm_ucol + nrow * 32;
    uval = imm_uval + nrow * 32;


    if (nrow >= 72) {
        asm volatile(
        " sub $0x80, %[UCOL]                               \t\n"
        " vmovdqa 0x20(%[UCOL]), %%ymm0                    \t\n"
        " vmovdqa (%[UCOL]), %%ymm1                        \t\n"
    
        " movl $0x20, %[I]                                 \t\n"
        " loop_b0:                                         \t\n"
    
        " sub $0x80, %[UCOL]                               \t\n"
        " sub $0x100, %[UVAL]                              \t\n"
        " kxnorw %%k0, %%k0, %%k1                          \t\n"
        " kxnorw %%k0, %%k0, %%k2                          \t\n"
        " vmovdqa 0x20(%[UCOL]), %%ymm2                    \t\n"
        " vmovdqa (%[UCOL]), %%ymm3                        \t\n"
        " vgatherdpd (%[IMM_X],%%ymm0,8), %%zmm5%{%%k1%}   \t\n"
        " vgatherdpd (%[IMM_X],%%ymm1,8), %%zmm6%{%%k2%}   \t\n"
        " vmulpd 0x40(%[UVAL]), %%zmm5, %%zmm4             \t\n"
        " vfnmsub231pd (%[UVAL]), %%zmm6, %%zmm4           \t\n"
        " vmovupd %%zmm2, %%zmm0                           \t\n"
        " vmovupd %%zmm3, %%zmm1                           \t\n"
    
    
        " sub $0x8, %[X]                                   \t\n"
        " sub $0x8, %[P]                                   \t\n"
        " sub $0x8, %[D]                                   \t\n"
        " vextractf64x4 $0x1, %%zmm4, %%ymm2               \t\n"
        " vaddpd %%ymm4, %%ymm2, %%ymm2                    \t\n"
        " vextractf128 $0x1, %%ymm2, %%xmm3                \t\n"
        " vaddpd %%xmm2, %%xmm3, %%xmm3                    \t\n"
        " vhaddpd %%xmm3, %%xmm3, %%xmm3                   \t\n"
        " vaddsd (%[P]), %%xmm3, %%xmm3                    \t\n"
        " vmulsd (%[D]), %%xmm3, %%xmm3                    \t\n"
        " vaddsd (%[X]), %%xmm3, %%xmm3                    \t\n"
        " vmovsd %%xmm3, (%[X])                            \t\n"

        " sub $0x1, %[I]                                   \t\n"
        " jnz loop_b0                                      \t\n"

        " sub $0x40, %[NROW]                               \t\n"
    
        " sar $0x3, %[NROW]                                \t\n"
        " movl $0x4, %[I]                                  \t\n"
        " loop_b1:                                         \t\n"
    
        " sub $0x80, %[UCOL]                               \t\n"
        " sub $0x100, %[UVAL]                              \t\n"
        " kxnorw %%k0, %%k0, %%k1                          \t\n"
        " kxnorw %%k0, %%k0, %%k2                          \t\n"
        " prefetcht2 -0x800(%[UCOL])                       \t\n"
        " vmovdqa 0x20(%[UCOL]), %%ymm2                    \t\n"
        " vmovdqa (%[UCOL]), %%ymm3                    \t\n"
        " vgatherdpd (%[IMM_X],%%ymm0,8), %%zmm5%{%%k1%}   \t\n"
        " vgatherdpd (%[IMM_X],%%ymm1,8), %%zmm6%{%%k2%}   \t\n"
        " vmulpd 0x40(%[UVAL]), %%zmm5, %%zmm4            \t\n"
        " vfnmsub231pd (%[UVAL]), %%zmm6, %%zmm4      \t\n"
        " prefetcht2 -0xa00(%[UVAL])                       \t\n"
        " prefetcht2 -0x9c0(%[UVAL])                       \t\n"
        " vmovupd %%zmm4, (%[TMP])                         \t\n"
        " add $0x40, %[TMP]                                \t\n"
    
        " sub $0x80, %[UCOL]                               \t\n"
        " sub $0x100, %[UVAL]                              \t\n"
        " kxnorw %%k0, %%k0, %%k1                          \t\n"
        " kxnorw %%k0, %%k0, %%k2                          \t\n"
        " prefetcht2 -0x800(%[UCOL])                       \t\n"
        " vmovdqa 0x20(%[UCOL]), %%ymm0                    \t\n"
        " vmovdqa (%[UCOL]), %%ymm1                    \t\n"
        " vgatherdpd (%[IMM_X],%%ymm2,8), %%zmm5%{%%k1%}   \t\n"
        " vgatherdpd (%[IMM_X],%%ymm3,8), %%zmm6%{%%k2%}   \t\n"
        " vmulpd 0x40(%[UVAL]), %%zmm5, %%zmm4            \t\n"
        " vfnmsub231pd (%[UVAL]), %%zmm6, %%zmm4      \t\n"
        " prefetcht2 -0xa00(%[UVAL])                       \t\n"
        " prefetcht2 -0x9c0(%[UVAL])                       \t\n"
        " vmovupd %%zmm4, (%[TMP])                         \t\n"
        " add $0x40, %[TMP]                                \t\n"
    
        " sub $0x1, %[I]                                   \t\n"
        " jnz loop_b1                                      \t\n"
        " sub $0x200, %[TMP]                               \t\n"
    
        " sub $0x40, %[X]                                  \t\n"
        " sub $0x40, %[P]                                  \t\n"
        " sub $0x40, %[D]                                  \t\n"
        " movl $0x33, %[I]                                 \t\n"
        " kmovw %[I], %%k1                                 \t\n"
        " knotw %%k1, %%k2                                 \t\n"
        " vmovupd 0x180(%[TMP]), %%zmm2                    \t\n"
        " vmovupd 0x140(%[TMP]), %%zmm3                    \t\n"
        " vmovupd 0x100(%[TMP]), %%zmm5                    \t\n"
        " vmovupd 0xc0(%[TMP]), %%zmm6                     \t\n"
        " vmovupd 0x80(%[TMP]), %%zmm7                     \t\n"
        " vmovupd 0x40(%[TMP]), %%zmm8                     \t\n"
        " vmovupd (%[TMP]), %%zmm9                         \t\n"
        " vinsertf64x4 $0x0, %%ymm4, %%zmm6, %%zmm10       \t\n"
        " valignq $0x4, %%zmm4, %%zmm6, %%zmm6             \t\n"
        " vaddpd %%zmm6, %%zmm10, %%zmm10                  \t\n"
        " vinsertf64x4 $0x0, %%ymm2, %%zmm7, %%zmm4        \t\n"
        " valignq $0x4, %%zmm2, %%zmm7, %%zmm7             \t\n"
        " vaddpd %%zmm7, %%zmm4, %%zmm4                    \t\n"
        " vinsertf64x4 $0x0, %%ymm3, %%zmm8, %%zmm2        \t\n"
        " valignq $0x4, %%zmm3, %%zmm8, %%zmm8             \t\n"
        " vaddpd %%zmm8, %%zmm2, %%zmm2                    \t\n"
        " vinsertf64x4 $0x0, %%ymm5, %%zmm9, %%zmm3        \t\n"
        " valignq $0x4, %%zmm5, %%zmm9, %%zmm9             \t\n"
        " vaddpd %%zmm9, %%zmm3, %%zmm3                    \t\n"
        " vmovupd %%zmm2, %%zmm5                           \t\n"
        " vpermpd $0x4e, %%zmm10, %%zmm2%{%%k1%}           \t\n"
        " vpermpd $0x4e, %%zmm5, %%zmm10%{%%k2%}           \t\n"
        " vaddpd %%zmm2, %%zmm10, %%zmm5                   \t\n"
        " vmovupd %%zmm3, %%zmm2                           \t\n"
        " vpermpd $0x4e, %%zmm4, %%zmm3%{%%k1%}            \t\n"
        " vpermpd $0x4e, %%zmm2, %%zmm4%{%%k2%}            \t\n"
        " vaddpd %%zmm3, %%zmm4, %%zmm2                    \t\n"
        " vshufpd $0xaa, %%zmm2, %%zmm5, %%zmm3            \t\n"
        " vshufpd $0x55, %%zmm2, %%zmm5, %%zmm5            \t\n"
        " vaddpd %%zmm5, %%zmm3, %%zmm3                    \t\n"
        " vaddpd (%[P]), %%zmm3, %%zmm3                    \t\n"
        " vmulpd (%[D]), %%zmm3, %%zmm3                    \t\n"
        " vaddpd (%[X]), %%zmm3, %%zmm3                    \t\n"
        " vmovupd %%zmm3, (%[X])                           \t\n"
    
        " movl $0x4, %[I]                                  \t\n"
        " sub $0x1, %[NROW]                                \t\n"
        " jnz loop_b1                                      \t\n"
    

        " movl $0x20, %[I]                                 \t\n"
        " loop_b2:                                         \t\n"
    
        " sub $0x80, %[UCOL]                               \t\n"
        " sub $0x100, %[UVAL]                              \t\n"
        " kxnorw %%k0, %%k0, %%k1                          \t\n"
        " kxnorw %%k0, %%k0, %%k2                          \t\n"
        " vmovdqa 0x20(%[UCOL]), %%ymm2                    \t\n"
        " vmovdqa (%[UCOL]), %%ymm3                        \t\n"
        " vgatherdpd (%[IMM_X],%%ymm0,8), %%zmm5%{%%k1%}   \t\n"
        " vgatherdpd (%[IMM_X],%%ymm1,8), %%zmm6%{%%k2%}   \t\n"
        " vmulpd 0x40(%[UVAL]), %%zmm5, %%zmm4             \t\n"
        " vfnmsub231pd (%[UVAL]), %%zmm6, %%zmm4           \t\n"
        " vmovupd %%zmm2, %%zmm0                           \t\n"
        " vmovupd %%zmm3, %%zmm1                           \t\n"
    
    
        " sub $0x8, %[X]                                   \t\n"
        " sub $0x8, %[P]                                   \t\n"
        " sub $0x8, %[D]                                   \t\n"
        " vextractf64x4 $0x1, %%zmm4, %%ymm2               \t\n"
        " vaddpd %%ymm4, %%ymm2, %%ymm2                    \t\n"
        " vextractf128 $0x1, %%ymm2, %%xmm3                \t\n"
        " vaddpd %%xmm2, %%xmm3, %%xmm3                    \t\n"
        " vhaddpd %%xmm3, %%xmm3, %%xmm3                   \t\n"
        " vaddsd (%[P]), %%xmm3, %%xmm3                    \t\n"
        " vmulsd (%[D]), %%xmm3, %%xmm3                    \t\n"
        " vaddsd (%[X]), %%xmm3, %%xmm3                    \t\n"
        " vmovsd %%xmm3, (%[X])                            \t\n"
    
        " sub $0x1, %[I]                                   \t\n"
        " jnz loop_b2                                      \t\n"

        : [NROW]"+r"(nrow), [UCOL]"+r"(ucol), [UVAL]"+r"(uval), [X]"+r"(x), [IMM_X]"+r"(imm_x), [TMP]"+r"(tmp), [I]"+r"(i), [P]"+r"(p), [D]"+r"(d)
        :
        : "zmm0", "zmm1", "zmm2", "zmm3", "zmm4", "zmm5", "zmm6", "zmm7", "zmm8", "zmm9", "zmm10", "k1", "k2"
        );
    } else {
        asm volatile(

        " sub $0x80, %[UCOL]                               \t\n"
        " vmovdqa 0x20(%[UCOL]), %%ymm0                    \t\n"
        " vmovdqa (%[UCOL]), %%ymm1                        \t\n"
    
        " loop_b3:                                         \t\n"
    
        " sub $0x80, %[UCOL]                               \t\n"
        " sub $0x100, %[UVAL]                              \t\n"
        " kxnorw %%k0, %%k0, %%k1                          \t\n"
        " kxnorw %%k0, %%k0, %%k2                          \t\n"
        " prefetcht2 -0x800(%[UCOL])                       \t\n"
        " vmovdqa 0x20(%[UCOL]), %%ymm2                    \t\n"
        " vmovdqa (%[UCOL]), %%ymm3                        \t\n"
        " vgatherdpd (%[IMM_X],%%ymm0,8), %%zmm5%{%%k1%}   \t\n"
        " vgatherdpd (%[IMM_X],%%ymm1,8), %%zmm6%{%%k2%}   \t\n"
        " vmulpd 0x40(%[UVAL]), %%zmm5, %%zmm4             \t\n"
        " vfnmsub231pd (%[UVAL]), %%zmm6, %%zmm4           \t\n"
        " prefetcht2 -0xa00(%[UVAL])                       \t\n"
        " prefetcht2 -0xa40(%[UVAL])                       \t\n"
        " vmovupd %%zmm4, (%[TMP])                         \t\n"
        " add $0x40, %[TMP]                                \t\n"
        " vmovupd %%zmm2, %%zmm0                           \t\n"
        " vmovupd %%zmm3, %%zmm1                           \t\n"
    
        " sub $0x40, %[TMP]                                \t\n"
    
        " sub $0x8, %[X]                                   \t\n"
        " sub $0x8, %[P]                                   \t\n"
        " sub $0x8, %[D]                                   \t\n"
        " vextractf64x4 $0x1, %%zmm4, %%ymm2               \t\n"
        " vaddpd %%ymm4, %%ymm2, %%ymm2                    \t\n"
        " vextractf128 $0x1, %%ymm2, %%xmm3                \t\n"
        " vaddpd %%xmm2, %%xmm3, %%xmm3                    \t\n"
        " vhaddpd %%xmm3, %%xmm3, %%xmm3                   \t\n"
        " vaddsd (%[P]), %%xmm3, %%xmm3                    \t\n"
        " vmulsd (%[D]), %%xmm3, %%xmm3                    \t\n"
        " vaddsd (%[X]), %%xmm3, %%xmm3                    \t\n"
        " vmovsd %%xmm3, (%[X])                            \t\n"
    
        " sub $0x1, %[NROW]                                \t\n"
        " jnz loop_b3                                      \t\n"
    
        : [NROW]"+r"(nrow), [UCOL]"+r"(ucol), [UVAL]"+r"(uval), [X]"+r"(x), [IMM_X]"+r"(imm_x), [TMP]"+r"(tmp), [I]"+r"(i), [P]"+r"(p), [D]"+r"(d)
        :
        : "zmm0", "zmm1", "zmm2", "zmm3", "zmm4", "zmm5", "zmm6", "k1", "k2"
        );
    }
    
    return 0;
}