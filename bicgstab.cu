// bicgstab_ilu0.cu
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <cuda_runtime.h>
#include <cusparse.h>
#include <cublas_v2.h>

#define CHECK_CUDA(x) do{ cudaError_t e = (x); if(e != cudaSuccess){ \
  fprintf(stderr,"CUDA err %s:%d '%s'\n",__FILE__,__LINE__, cudaGetErrorString(e)); exit(1);} } while(0)
#define CHECK_CUSPARSE(x) do{ cusparseStatus_t s = (x); if(s != CUSPARSE_STATUS_SUCCESS){ \
  fprintf(stderr,"CUSPARSE err %s:%d %d\n",__FILE__,__LINE__, (int)s); exit(1);} } while(0)
#define CHECK_CUBLAS(x) do{ cublasStatus_t s = (x); if(s != CUBLAS_STATUS_SUCCESS){ \
  fprintf(stderr,"CUBLAS err %s:%d %d\n",__FILE__,__LINE__, (int)s); exit(1);} } while(0)

using real = float; // change to double if needed

// A: CSR matrix (host)
struct CSR {
    int m, n, nnz;
    std::vector<int> rowPtr; // size m+1
    std::vector<int> colIdx; // size nnz
    std::vector<real> vals;  // size nnz
};

// Helper: allocate and copy CSR to device buffers
struct DeviceCSR {
    int m, n, nnz;
    int *d_rowPtr, *d_colIdx;
    real *d_vals;
    DeviceCSR(): d_rowPtr(nullptr), d_colIdx(nullptr), d_vals(nullptr) {}
    void malloc_and_copy(const CSR &A){
        m = A.m; n = A.n; nnz = A.nnz;
        CHECK_CUDA(cudaMalloc((void**)&d_rowPtr, sizeof(int)*(m+1)));
        CHECK_CUDA(cudaMalloc((void**)&d_colIdx, sizeof(int)*nnz));
        CHECK_CUDA(cudaMalloc((void**)&d_vals, sizeof(real)*nnz));
        CHECK_CUDA(cudaMemcpy(d_rowPtr, A.rowPtr.data(), sizeof(int)*(m+1), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_colIdx, A.colIdx.data(), sizeof(int)*nnz, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_vals, A.vals.data(), sizeof(real)*nnz, cudaMemcpyHostToDevice));
    }
    void free_all(){
        if(d_rowPtr) cudaFree(d_rowPtr);
        if(d_colIdx) cudaFree(d_colIdx);
        if(d_vals) cudaFree(d_vals);
    }
};

// BiCGStab + ILU0 preconditioner implementation
// Assumes square A (m==n), single RHS b
int bicgstab_ilu0(
    const CSR &A_h, const real *b_h, real *x_h,
    int max_iter=1000, double tol=1e-6)
{
    // cuBLAS / cuSPARSE handles
    cusparseHandle_t cusparseH = nullptr;
    cublasHandle_t cublasH = nullptr;
    CHECK_CUSPARSE(cusparseCreate(&cusparseH));
    CHECK_CUBLAS(cublasCreate(&cublasH));

    int n = A_h.m;
    DeviceCSR A;
    A.m = A_h.m; A.n = A_h.n; A.nnz = A_h.nnz;
    A.malloc_and_copy(A_h);

    // device vectors
    real *d_x, *d_b, *d_r, *d_rhat, *d_v, *d_p, *d_s, *d_t, *d_tmp;
    size_t nbytes = sizeof(real)*n;
    CHECK_CUDA(cudaMalloc((void**)&d_x, nbytes));
    CHECK_CUDA(cudaMalloc((void**)&d_b, nbytes));
    CHECK_CUDA(cudaMalloc((void**)&d_r, nbytes));
    CHECK_CUDA(cudaMalloc((void**)&d_rhat, nbytes));
    CHECK_CUDA(cudaMalloc((void**)&d_v, nbytes));
    CHECK_CUDA(cudaMalloc((void**)&d_p, nbytes));
    CHECK_CUDA(cudaMalloc((void**)&d_s, nbytes));
    CHECK_CUDA(cudaMalloc((void**)&d_t, nbytes));
    CHECK_CUDA(cudaMalloc((void**)&d_tmp, nbytes)); // temporary for preconditioner solves

    CHECK_CUDA(cudaMemcpy(d_b, b_h, nbytes, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_x, x_h, nbytes, cudaMemcpyHostToDevice));
    cusparseHandle_t ctx;
    cusparseCreate(&ctx);
    cusparseSpSVDescr_t descr;
    cusparseSpSV_createDescr(&descr);
    cusparseMatDescr_t descrA;
    cusparseCreateMatDescr(&descrA);
    cusparseSetMatType(descrA, CUSPARSE_MATRIX_TYPE_GENERAL);
    cusparseConstSpMatDescr_t spMatDescr;
    cusparseCreateConstCsr(&spMatDescr, A_h.m, A_h.n, A.nnz, const void *csrRowOffsets, const void *csrColInd, const void *csrValues, cusparseIndexType_t csrRowOffsetsType, cusparseIndexType_t csrColIndType, cusparseIndexBase_t idxBase, cudaDataType valueType)
    
    //cusparseSpSV_solve(ctx, CUSPARSE_OPERATION_NON_TRANSPOSE, nullptr, cusparseConstSpMatDescr_t matA, cusparseConstDnVecDescr_t vecX, cusparseDnVecDescr_t vecY, cudaDataType computeType, cusparseSpSVAlg_t alg, cusparseSpSVDescr_t spsvDescr);
    //TODO: read cuSPARSE: 11.2. Incomplete LU Factorization: level 0

    //cusparseSetMatDiagType
    
    //cusparseSpSV_bufferSize(ctx, CUSPARSE_OPERATION_NON_TRANSPOSE, &A, cusparseConstSpMatDescr_t matA, cusparseConstDnVecDescr_t vecX, cusparseDnVecDescr_t vecY, cudaDataType computeType, cusparseSpSVAlg_t alg, cusparseSpSVDescr_t spsvDescr, size_t *bufferSize)
    /***** CG Code *****/
    /* ASSUMPTIONS:
       1. The cuSPARSE and cuBLAS libraries have been initialized.
       2. The appropriate memory has been allocated and set to zero.
       3. The matrix A (valA, csrRowPtrA, csrColIndA) and the incomplete-
          Cholesky upper triangular factor R (valR, csrRowPtrR, csrColIndR)
          have been computed and are present in the device (GPU) memory. */

    //create the info and analyse the lower and upper triangular factors
    /*
    cusparseCreateSolveAnalysisInfo(&inforRt);
    cusparseCreateSolveAnalysisInfo(&inforR);
    cusparseDcsrsv_analysis(handle,CUSPARSE_OPERATION_TRANSPOSE,
                          n, descrR, valR, csrRowPtrR, csrColIndR, inforRt);
    cusparseDcsrsv_analysis(handle,CUSPARSE_OPERATION_NON_TRANSPOSE,
                          n, descrR, valR, csrRowPtrR, csrColIndR, inforR);

    //1: compute initial residual r = f -  A x0 (using initial guess in x)
    cusparseDcsrmv(handle, CUSPARSE_OPERATION_NON_TRANSPOSE, n, n, 1.0,
                   descrA, valA, csrRowPtrA, csrColIndA, x, 0.0, r);
    cublasDscal(n,-1.0, r, 1);
    cublasDaxpy(n, 1.0, f, 1, r, 1);
    nrmr0 = cublasDnrm2(n, r, 1);

    //2: repeat until convergence (based on max. it. and relative residual)
    for (i=0; i<maxit; i++){
        //3: Solve M z = r (sparse lower and upper triangular solves)
        cusparseDcsrsv_solve(handle, CUSPARSE_OPERATION_TRANSPOSE,
                             n, 1.0, descrpR, valR, csrRowPtrR, csrColIndR,
                             inforRt, r, t);
        cusparseDcsrsv_solve(handle, CUSPARSE_OPERATION_NON_TRANSPOSE,
                             n, 1.0, descrpR, valR, csrRowPtrR, csrColIndR,
                             inforR, t, z);

        //4: \rho = r^{T} z
        rhop= rho;
        rho = cublasDdot(n, r, 1, z, 1);
        if (i == 0){
            //6: p = z
            cublasDcopy(n, z, 1, p, 1);
        }
        else{
            //8: \beta = rho_{i} / \rho_{i-1}
            beta= rho/rhop;
            //9: p = z + \beta p
            cublasDaxpy(n, beta, p, 1, z, 1);
            cublasDcopy(n, z, 1, p, 1);
        }

        //11: Compute q = A p (sparse matrix-vector multiplication)
        cusparseDcsrmv(handle, CUSPARSE_OPERATION_NON_TRANSPOSE, n, n, 1.0,
                       descrA, valA, csrRowPtrA, csrColIndA, p, 0.0, q);

        //12: \alpha = \rho_{i} / (p^{T} q)
        temp = cublasDdot(n, p, 1, q, 1);
        alpha= rho/temp;
        //13: x = x + \alpha p
        cublasDaxpy(n, alpha, p, 1, x, 1);
        //14: r = r - \alpha q
        cublasDaxpy(n,-alpha, q, 1, r, 1);

        //check for convergence
        nrmr = cublasDnrm2(n, r, 1);
        if (nrmr/nrmr0 < tol){
            break;
        }
    }

    //destroy the analysis info (for lower and upper triangular factors)
    cusparseDestroySolveAnalysisInfo(inforRt);
    cusparseDestroySolveAnalysisInfo(inforR);
    */
}

