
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
 @file ComputeMG.cpp

 HPCG routine
 */

#include "ComputeMG.hpp"
#include "ComputeSPMV.hpp"
#include "ComputeSYMGS.hpp"
#include "ComputeRestriction_ref.hpp"
#include "ComputeProlongation_ref.hpp"

int compute_mg(const SparseMatrix &A, const Vector &r, Vector &x);

/*!
  @param[in] A the known system matrix
  @param[in] r the input vector
  @param[inout] x On exit contains the result of the multigrid V-cycle with r as the RHS, x is the approximation to Ax = r.

  @return returns 0 upon success and non-zero otherwise

  @see ComputeMG_ref
*/
int ComputeMG(const SparseMatrix  & A, const Vector & r, Vector & x) {
    A.isMgOptimized = true;
    return compute_mg(A, r, x);
}

int compute_mg(const SparseMatrix &A, const Vector &r, Vector &x) {
    ZeroVector(x);

    int ierr = 0;
    if (A.mgData != 0) {
        int n_presmooth = A.mgData->numberOfPresmootherSteps;
        for (int i=0; i<n_presmooth; ++i) {
            if ((ierr = ComputeSYMGS(A, r, x))) {
                return ierr;
            }
        }

        if ((ierr = ComputeSPMV(A, x, *A.mgData->Axf))) {
            return ierr;
        }
        if ((ierr = ComputeRestriction_ref(A, r))) {
            return ierr;
        }
        if ((ierr = ComputeMG(*A.Ac, *A.mgData->rc, *A.mgData->xc))) {
            return ierr;
        }
        if ((ierr = ComputeProlongation_ref(A, x))) {
            return ierr;
        }

        int n_postsmooth = A.mgData->numberOfPostsmootherSteps;
        for (int i=0; i<n_postsmooth; ++i) {
            if ((ierr = ComputeSYMGS(A, r, x))) {
                return ierr;
            }
        }
    } else {
        if ((ierr = ComputeSYMGS(A, r, x))) {
            return ierr;
        }
    }

    return 0;
}