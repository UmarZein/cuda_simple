#include <cuda_runtime.h>

__global__ void add_arrays_kernel(const float* a, const float* b, float* c, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) c[idx] = a[idx] + b[idx];
}

extern "C" __declspec(dllexport)
void* gpu_alloc_float(int n) {
    float* d_ptr;
    if (cudaMalloc(&d_ptr, n * sizeof(float)) != cudaSuccess) return nullptr;
    return d_ptr;
}

extern "C" __declspec(dllexport)
void gpu_free(void* ptr) {
    if (ptr) cudaFree(ptr);
}

extern "C" __declspec(dllexport)
int gpu_copy_to_device(void* d_ptr, const float* h_ptr, int n) {
    return cudaMemcpy(d_ptr, h_ptr, n * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess ? 0 : -1;
}

extern "C" __declspec(dllexport)
int gpu_copy_to_host(const void* d_ptr, float* h_ptr, int n) {
    return cudaMemcpy(h_ptr, d_ptr, n * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess ? 0 : -1;
}

extern "C" __declspec(dllexport)
int gpu_add_arrays(const void* d_a, const void* d_b, void* d_c, int n) {
    int threads = 256;
    int blocks = (n + threads - 1) / threads;
    add_arrays_kernel<<<blocks, threads>>>((const float*)d_a, (const float*)d_b, (float*)d_c, n);
    return cudaDeviceSynchronize() == cudaSuccess ? 0 : -1;
}

