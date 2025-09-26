#pragma once
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cassert>
#include <cmath>
#include <random>

// Error-checking wrapper
#define CUDA_CHECK(err) \
    do { \
        cudaError_t e = (err); \
        if (e != cudaSuccess) { \
            fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(e)); \
            exit(1); \
        } \
    } while (0)

/// Managed array (Unified Memory, no manual memcpy)
struct ManagedArr {
    int rows, cols;
    float *d_ptr = nullptr;     // device pointer (lazy)
    std::vector<float> h_data;  // always valid host storage

    ManagedArr(int r, int c, bool init=false) : rows(r), cols(c), h_data(r*c) {
        if (init) std::fill(h_data.begin(), h_data.end(), 0.0f);
    }

    ~ManagedArr() {
        if (d_ptr) cudaFree(d_ptr);
    }

    inline int size() const { return rows*cols; }

    // host access is always safe
    inline float& operator()(int i, int j) { return h_data[i*cols + j]; }
    inline const float& operator()(int i, int j) const { return h_data[i*cols + j]; }

    // ensure device allocation, copy from host if needed
    void ensure_device() {
        if (!d_ptr) {
            CUDA_CHECK(cudaMalloc(&d_ptr, size()*sizeof(float)));
            CUDA_CHECK(cudaMemcpy(d_ptr, h_data.data(),
                                  size()*sizeof(float),
                                  cudaMemcpyHostToDevice));
        }
    }

    // pointer for kernel launch
    float* device_data() {
        ensure_device();
        return d_ptr;
    }

    // pull results back
    void sync_to_host() {
        if (d_ptr) {
            CUDA_CHECK(cudaMemcpy(h_data.data(), d_ptr,
                                  size()*sizeof(float),
                                  cudaMemcpyDeviceToHost));
        }
    }
};

// Helpers
inline ManagedArr empty(int r, int c) {
    return ManagedArr(r, c, false);
}
inline ManagedArr zeros(int r, int c) {
    return ManagedArr(r, c, true);
}

// Random normal fill on host
inline ManagedArr randn(int r, int c) {
    ManagedArr arr(r, c);
    static thread_local std::mt19937 gen(1234);
    std::normal_distribution<float> dist(0.0, 1.0);
    for (int i = 0; i < arr.size(); i++) {
        arr.h_data[i] = dist(gen);  // directly access h_data for speed
    }
    return arr;
}

// Auto grid/block calculator
inline dim3 make_grid(int n, int blockSize=256) {
    return dim3((n + blockSize - 1) / blockSize);
}
// Compare CPU vs GPU
inline void check_equal(ManagedArr& a, ManagedArr& b, float tol=1e-4) {
    assert(a.rows == b.rows);
    assert(a.cols == b.cols);
    // make sure both are synced back before checking
    a.sync_to_host();
    b.sync_to_host();
    for (int i = 0; i < a.rows; i++) {
        for (int j = 0; j < a.cols; j++) {
            float va = a(i, j);
            float vb = b(i, j);
            if (fabs(va - vb) > tol) {
                printf("[ERR] Mismatch at (%d,%d): %.5f vs %.5f\n", i, j, va, vb);
                return;
            }
        }
    }
    printf("[OK] Arrays match within tolerance %.1e\n", tol);
}

template<typename KernelFunc, typename... Args>
void launch_and_sync(KernelFunc k, dim3 grid, dim3 block,
                     ManagedArr& out, Args... args) {
    k<<<grid, block>>>(out.device_data(), args...);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    out.sync_to_host();
}

