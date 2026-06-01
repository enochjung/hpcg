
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
 @file OptimizeProblem.cpp

 HPCG routine
 */

#include "OptimizeProblem.hpp"

#include <vector>
#include <cassert>
#include <algorithm>
#include <numa.h>

#define NUMA_ALLOC(TYPE,LENGTH) ((TYPE*)numa_alloc_onnode(sizeof(TYPE)*(LENGTH),1))
#define NUMA_FREE(PTR,TYPE,LENGTH) numa_free((PTR),sizeof(TYPE)*(LENGTH))

static double allocated_memory = 0.0;
static int optimize_matrix(SparseMatrix *A);
static int build_custom_index_map(
    local_int_t* g2c,
    local_int_t* c2g,
    local_int_t nrow,
    local_int_t nx,
    local_int_t ny,
    local_int_t nz
);

/*!
  Optimizes the data structures used for CG iteration to increase the
  performance of the benchmark version of the preconditioned CG algorithm.

  @param[inout] A      The known system matrix, also contains the MG hierarchy in attributes Ac and mgData.
  @param[inout] data   The data structure with all necessary CG vectors preallocated
  @param[inout] b      The known right hand side vector
  @param[inout] x      The solution vector to be computed in future CG iteration
  @param[inout] xexact The exact solution vector

  @return returns 0 upon success and non-zero otherwise

  @see GenerateGeometry
  @see GenerateProblem
*/
int OptimizeProblem(SparseMatrix &A, CGData &data, Vector &b, Vector &x, Vector &xexact) {
    SparseMatrix *ptr = &A;

    int ierr = 0;
    while (ptr != 0) {
        if ((ierr = optimize_matrix(ptr))) {
            return ierr;
        }
        ptr = ptr->Ac;
    }

    return 0;
}

static int build_custom_index_map(
    local_int_t* g2c,
    local_int_t* c2g,
    local_int_t nrow,
    local_int_t nx,
    local_int_t ny,
    local_int_t nz
) {
    std::vector<local_int_t> level(nrow, 0);
    
    std::vector<local_int_t> level_counts(nrow, 0);

    for (local_int_t i=0; i<nrow; ++i) {
        local_int_t x = i % nx;
        local_int_t y = (i / nx) % ny;
        local_int_t z = i / (nx * ny);
        
        local_int_t max_prev_level = -1;

        if (z > 0) {
            local_int_t tz = z - 1;
            for (local_int_t dy=-1; dy<2; ++dy) {
                local_int_t ty = y + dy;
                if (ty >= 0 && ty < ny) {
                    for (local_int_t dx=-1; dx<2; ++dx) {
                        local_int_t tx = x + dx;
                        if (tx >= 0 && tx < nx) {
                            local_int_t j = tz * ny * nx + ty * nx + tx;
                            if (level[j] > max_prev_level) {
                                max_prev_level = level[j];
                            }
                        }
                    }
                }
            }
        }
        
        if (y > 0) {
            local_int_t ty = y - 1;
            for (local_int_t dx=-1; dx<2; ++dx) {
                local_int_t tx = x + dx;
                if (tx >= 0 && tx < nx) {
                    local_int_t j = z * ny * nx + ty * nx + tx;
                    if (level[j] > max_prev_level) {
                        max_prev_level = level[j];
                    }
                }
            }
        }

        if (x > 0) {
            local_int_t j = i - 1;
            if (level[j] > max_prev_level) {
                max_prev_level = level[j];
            }
        }

        level[i] = max_prev_level + 1;
        level_counts[level[i]] += 1;
    }

    std::vector<local_int_t> level_offsets(nrow, 0);
    local_int_t current_offset = 0;
    for (local_int_t i=0; i<nrow; ++i) {
        if (level_counts[i] == 0) {
            break;
        }
        level_offsets[i] = current_offset;
        current_offset += level_counts[i];
    }

    for (local_int_t i=0; i<nrow; ++i) {
        local_int_t lvl = level[i];
        local_int_t custom_idx = level_offsets[lvl];
        level_offsets[lvl] += 1;
        
        g2c[i] = custom_idx;
        c2g[custom_idx] = i;
    }

    return 0;
}

static int optimize_matrix(SparseMatrix *A) {
    int ierr;

    const local_int_t nrow = A->localNumberOfRows;

    local_int_t* cols = NUMA_ALLOC(local_int_t, nrow * 32 + 1024);
    double*      vals = NUMA_ALLOC(     double, nrow * 32 + 1024);
    double*      invd = NUMA_ALLOC(     double, nrow);
    allocated_memory += sizeof(local_int_t) * nrow * 32 + 1024;
    allocated_memory += sizeof(     double) * nrow * 32 + 1024;
    allocated_memory += sizeof(     double) * nrow;
    cols = cols + 512;
    vals = vals + 512;


    local_int_t* general_to_custom_idx = NUMA_ALLOC(local_int_t, nrow);
    local_int_t* custom_to_general_idx = NUMA_ALLOC(local_int_t, nrow);
    allocated_memory += sizeof(local_int_t) * nrow;
    allocated_memory += sizeof(local_int_t) * nrow;

    double* tmp_nrow = NUMA_ALLOC(double, nrow);
    double*   tmp_64 = NUMA_ALLOC(double,   64);
    allocated_memory += sizeof(double) * nrow;
    allocated_memory += sizeof(double) * 64;

    local_int_t nx = A->geom->nx;
    local_int_t ny = A->geom->ny;
    local_int_t nz = A->geom->nz;

    if ((ierr = build_custom_index_map(general_to_custom_idx, custom_to_general_idx, nrow, nx, ny, nz))) {
        return ierr;
    }

    for (local_int_t row=0; row<nrow; ++row) {
        local_int_t nnzs = (local_int_t)A->nonzerosInRow[row];
        local_int_t custom_row = general_to_custom_idx[row];

        local_int_t lnnz = 0;
        local_int_t unnz = 0;

        for (local_int_t i=0; i<nnzs; ++i) {
            local_int_t col = A->mtxIndL[row][i];
            local_int_t custom_col = general_to_custom_idx[col];
            double      val = A->matrixValues[row][i];

            if (custom_col < custom_row) {
                cols[custom_row * 32 + lnnz] = custom_col;
                vals[custom_row * 32 + lnnz] = val;
                lnnz += 1;
            }
            else if (custom_col == custom_row) {
                cols[custom_row * 32 + 16] = custom_col;
                vals[custom_row * 32 + 16] = val;
                invd[custom_row] = 1.0 / val;
            }
            else {
                cols[custom_row * 32 + 17 + unnz] = custom_col;
                vals[custom_row * 32 + 17 + unnz] = val;
                unnz += 1;
            }
        }
        if (lnnz > 0) {
            for (local_int_t i=lnnz; i<16; ++i) {
                cols[custom_row * 32 + i] = cols[custom_row * 32 + i - 1];
            }
        }
        if (unnz > 0) {
            for (local_int_t i=17+unnz; i<32; ++i) {
                cols[custom_row * 32 + i] = cols[custom_row * 32 + i - 1];
            }
        }
    }
    for (local_int_t i=0; i<128; ++i) {
        cols[-1-i] = cols[-i];
        vals[-1-i] = 0.0;
    }
    for (local_int_t i=0; i<128; ++i) {
        cols[nrow * 32 + i] = cols[nrow * 32 + i - 1];
        vals[nrow * 32 + i] = 0.0;
    }

    A->optimizationData = new MyELL;
    allocated_memory += sizeof(MyELL);

    A->optimizationData->nrow = nrow;
    A->optimizationData->cols = cols;
    A->optimizationData->vals = vals;
    A->optimizationData->invd = invd;
    A->optimizationData->general_to_custom_idx = general_to_custom_idx;
    A->optimizationData->custom_to_general_idx = custom_to_general_idx;
    A->optimizationData->tmp_nrow = tmp_nrow;
    A->optimizationData->tmp_64 = tmp_64;

    return 0;
}

// Helper function (see OptimizeProblem.hpp for details)
double OptimizeProblemMemoryUse(const SparseMatrix &A) {
    return allocated_memory;
}
