#ifndef UTILSCU
#define UTILSCU
#include <cuda_runtime.h>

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
#endif
