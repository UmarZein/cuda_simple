#include <assert.h>
#include <chrono>
#include <cuda_runtime.h>
#include <device_launch_parameters.h>
#include <driver_types.h>
#include "cuda_helpers.cuh"

__global__ void matmul(float *C, const float *A, const float *B, const int N, const int M, const int K) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (row < N && col < K) {
        float sum = 0.0f;
        for (int i = 0; i < M; i++) {
            sum += A[row*M + i] * B[i*K + col];
        }
        C[row*K + col] = sum;
    }
}

template<int BDIMX, int BDIMY, int MTILE>
__global__ void matmul2(float *C, const float *A, const float *B, const int N, const int M, const int K) {
    __shared__ float a[BDIMY][MTILE];
    __shared__ float b[MTILE][BDIMX];
    const int N_TILES = BDIMY*MTILE+MTILE*BDIMX;
    const int BLOCKSIZE = BDIMX*BDIMY;
    const int tid = threadIdx.y * BDIMX + threadIdx.x;
    const int i = blockIdx.y * BDIMY + threadIdx.y;
    const int j = blockIdx.x * BDIMX + threadIdx.x;
    float sum = 0.0f;
    for (int m=0;m<(M-1)/MTILE+1;m++){
        for (int _tid2=tid; _tid2<N_TILES; _tid2+=BLOCKSIZE){
            const int tid2 = _tid2;
            if (tid2<BDIMY*MTILE){
                const int block_row = blockIdx.y*BDIMY;
                const int m_offset = m*MTILE;
                const int a_row = tid2/MTILE;
                const int a_col = tid2%MTILE;
                if ((block_row+a_row)<N && (m_offset+a_col)<M){
                    a[a_row][a_col]=A[(block_row+a_row)*M+m_offset+a_col];
                } else {
                    a[a_row][a_col] = 0.0;
                }
            } else {
                const int tid3 = tid2-BDIMY*MTILE;
                const int block_col = blockIdx.x*BDIMX;
                const int m_offset = m*MTILE;
                const int b_row = tid3/BDIMX;
                const int b_col = tid3%BDIMX;
                if ((m_offset+b_row)<M && (block_col+b_col)<K){
                    b[b_row][b_col] = B[(m_offset + b_row)*K + block_col+b_col];
                } else {
                    b[b_row][b_col] = 0.0;
                }
            }
        }
        __syncthreads();
        if (i<N && j<K){
            for (int t=0;t<MTILE;t++){
                sum+=a[threadIdx.y][t]*b[t][threadIdx.x];
            }
        }
        __syncthreads();
    }
    if (i<N && j<K){
        C[i*K + j] = sum;
    }
}

// CPU version
void cpu_matmul(ManagedArr &C, const ManagedArr &A, const ManagedArr &B) {
    for (int i=0; i<A.rows; i++) {
        for (int j=0; j<B.cols; j++) {
            float sum=0.0f;
            for (int k=0; k<A.cols; k++) sum += A(i,k)*B(k,j);
            C(i,j) = sum;
        }
    }
}

int main() {
    int N=32*8*100, M=32*8, K=32*8;
    auto A = randn(N, M);
    auto B = randn(M, K);
    auto C_gpu = empty(N, K);
    auto C_cpu = empty(N, K);

    constexpr int BDIMX = 16;
    constexpr int BDIMY = 8;
    constexpr int MTILE = 32;
    A.ensure_device();
    B.ensure_device();
    C_gpu.ensure_device();
    C_cpu.ensure_device();

    dim3 block(BDIMX, BDIMY);
    dim3 grid((K + BDIMX - 1) / BDIMX,
              (N + BDIMY - 1) / BDIMY);
    printf("block: %d %d\n", BDIMX, BDIMY);
    printf("grid: %d %d\n", (K + BDIMX - 1) / BDIMX,
              (N + BDIMY - 1) / BDIMY);

    launch_and_sync(matmul, grid, block, C_cpu,
                A.device_data(), B.device_data(), N, M, K);
    auto time_a = std::chrono::high_resolution_clock::now();

    //BUG: why does this always run 0.32 then 0.1 seconds even though they do the same thing, matmul2?
    launch_and_sync(matmul2<BDIMX,BDIMY,MTILE>, grid, block, C_gpu,
                A.device_data(), B.device_data(), N, M, K);
    //launch_and_sync(matmul, grid, block, C_cpu,
    //            A.device_data(), B.device_data(), N, M, K);
    //cpu_matmul(C_cpu,A,B);
    auto time_b = std::chrono::high_resolution_clock::now();
    launch_and_sync(matmul, grid, block, C_cpu,
                A.device_data(), B.device_data(), N, M, K);
    //matmul2<BDIMX,BDIMY,MTILE><<<grid, block>>>(A.data, B.data, C_gpu.data, N, M, K);
    auto time_c = std::chrono::high_resolution_clock::now();
    CUDA_CHECK(cudaDeviceSynchronize());
    check_equal(C_cpu, C_gpu);
    std::chrono::duration<double> elapsed_cpu = time_b - time_a;
    std::chrono::duration<double> elapsed_gpu = time_c - time_b;
    printf("CPU time: %.6f seconds\n", elapsed_cpu.count());
    printf("GPU time: %.6f seconds\n", elapsed_gpu.count());
}

