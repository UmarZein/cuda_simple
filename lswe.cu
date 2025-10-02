#include <cuda_runtime.h>

#define BX 8 
#define BY 8 
#define UKIND 123 
#define VKIND 122 
#define HKIND 121 
#define AX1 1 
#define AX0 0 
#define AX_ 0 

__device__ float cdiff(const float *x, const float *coslat, const int H, const int W, const int axis, const int kind, const int i, const int j){
    const int ij=i*W+j;
    const bool LEFTMOST = j == 0;
    const bool RIGHTMOST = (W - 1 - j) == 0;
    const bool TOP = i == 0;
    const bool BOTTOM = (H - 1 - i) == 0;

    if (kind == UKIND) { // PROBLEM IN THIS BRANCH
        if (LEFTMOST) {
            return (x[ij + 1] + x[ij]) / 2.0f;
        } else if (RIGHTMOST) {
            // Error was here: sign flip is needed
            return (-x[ij] - x[ij - 1]) / 2.0f;
        } else {
            return (x[ij + 1] - x[ij - 1]) / 2.0f;
        }
    } else if (kind == VKIND) {
        if (TOP) {
            return (x[ij + W] * coslat[ij + W] + x[ij] * coslat[ij]) / 2.0f;
        } else if (BOTTOM) {
            // Error was here: sign flip is needed
            return (-x[ij] * coslat[ij] - x[ij - W] * coslat[ij - W]) / 2.0f;
        } else {
            return (x[ij + W] * coslat[ij + W] - x[ij - W] * coslat[ij - W]) / 2.0f;
        }
    } else if (kind == HKIND) {
        if (axis == AX1) { // LON
            if (LEFTMOST) return (x[ij + 1] - x[ij]) / 2.0f;
            if (RIGHTMOST) return (x[ij] - x[ij - 1]) / 2.0f;
            return (x[ij + 1] - x[ij - 1]) / 2.0f;
        } else { // LAT
            if (TOP) return (x[ij + W] - x[ij]) / 2.0f;
            if (BOTTOM) return (x[ij] - x[ij - W]) / 2.0f;
            return (x[ij + W] - x[ij - W]) / 2.0f;
        }
    }
    return 6969.6969f; // Should not be reached
}

__global__ void update_velocities(float *u, float *v, const float g, const float dt, const float R, const float *coslat, const float dlat, const float dlon, float *hcur, const int NLON, const int NLAT){
    // lat (NLAT,)
    // lon (NLON,)
    // latlon (NLAT, NLON, 2)
    // u (NLAT, NLON)
    // v (NLAT, NLON)
    // h (NLAT, NLON)
    // hprev (NLAT, NLON)
    // mask (NLAT, NLON)
    // coslat (NLAT, NLON)
    // new_h (NLAT, NLON)

    const int i = blockIdx.y*blockDim.y+threadIdx.y;
    const int j = blockIdx.x*blockDim.x+threadIdx.x;
    if (i >= NLAT || j >= NLON) {
        return;
    }
    const int ij = i*NLON+j;

    const bool LEFTMOST=j==0;
    const bool RIGHTMOST=(NLON-1-j)==0;
    const bool TOP=i==0;
    const bool BOTTOM=(NLAT-1-i)==0;
    // leapfrog odd-phase
    const float dh_dlon=cdiff(hcur,coslat,NLAT,NLON,AX1,HKIND,i,j);
    const float dh_dlat=cdiff(hcur,coslat,NLAT,NLON,AX0,HKIND,i,j);
    u[ij] = u[ij]-g*dt / (R*coslat[ij]*dlon)*dh_dlon;
    v[ij] = v[ij]-g*dt / (R*dlat)*dh_dlat;
    if (LEFTMOST || RIGHTMOST) {
        u[ij] = 0.0f;
    }
    if (TOP || BOTTOM) {
        v[ij] = 0.0f;
    }
}
__global__ void update_height(const float *u, const float *v, float *hprev, const float *hcur, float *new_h, const float *H, const float dt, const float R, const float *coslat, const float dlat, const float dlon, const int NLON, const int NLAT) {
    const int i = blockIdx.y*blockDim.y+threadIdx.y;
    const int j = blockIdx.x*blockDim.x+threadIdx.x;
    if (i >= NLAT || j >= NLON) {
        return;
    }
    const int ij = i*NLON+j;
    
    // leapfrog even-phase
    const float du = cdiff(u,coslat,NLAT,NLON,AX_,UKIND,i,j);
    const float dv = cdiff(v,coslat,NLAT,NLON,AX_,VKIND,i,j);
    const float term = du/dlon+dv/dlat;

    new_h[ij]=hprev[ij] - 2.0*dt*H[ij]*term/(R*coslat[ij]);
}
__global__ void apply_bcs_and_swap(float *hprev, float *hcur, const float *new_h, const int NLON, const int NLAT) {
    const int i = blockIdx.y * blockDim.y + threadIdx.y;
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= NLAT || j >= NLON) {
        return;
    }
    const int ij = i * NLON + j;

    const bool LEFTMOST = j == 0;
    const bool RIGHTMOST = (NLON - 1 - j) == 0;
    const bool TOP = i == 0;
    const bool BOTTOM = (NLAT - 1 - i) == 0;

    // Default to the calculated interior value
    float final_h = new_h[ij];

    // Apply Neumann boundary conditions by copying from the nearest interior cell.
    // The order here matters for corners. We let the latitudinal (TOP/BOTTOM)
    // conditions be potentially overwritten by longitudinal (LEFT/RIGHT) ones,
    // which is a common and stable choice.
    if (TOP) {
        final_h = new_h[ij + NLON]; // Copy from row below
    }
    if (BOTTOM) {
        final_h = new_h[ij - NLON]; // Copy from row above
    }
    if (LEFTMOST) {
        final_h = new_h[ij + 1];    // Copy from column to the right
    }
    if (RIGHTMOST) {
        final_h = new_h[ij - 1];    // Copy from column to the left
    }

    // Now handle the corners explicitly for clarity and correctness
    if (TOP && LEFTMOST) {
        final_h = new_h[(i + 1) * NLON + (j + 1)]; // new_h[ij + NLON + 1]
    }
    if (TOP && RIGHTMOST) {
        final_h = new_h[(i + 1) * NLON + (j - 1)]; // new_h[ij + NLON - 1]
    }
    if (BOTTOM && LEFTMOST) {
        final_h = new_h[(i - 1) * NLON + (j + 1)]; // new_h[ij - NLON + 1]
    }
    if (BOTTOM && RIGHTMOST) {
        final_h = new_h[(i - 1) * NLON + (j - 1)]; // new_h[ij - NLON - 1]
    }

    // Perform the leapfrog swap
    hprev[ij] = hcur[ij];
    hcur[ij] = final_h;
}

extern "C" __declspec(dllexport)
int do_tick(float *u, float *v, const float g, const float dt, const float R, const float *coslat, const float dlat, const float dlon, float *hprev, float *hcur, float *new_h, const float *H, const int NLON, const int NLAT){
    dim3 block(BX, BY);
    dim3 grid((NLON + BX - 1) / BX,   // ceil division for width
              (NLAT + BY - 1) / BY);  // ceil division for height

    // Kernel 1
    update_velocities<<<grid, block>>>(u, v, g, dt, R, coslat, dlat, dlon, hcur, NLON, NLAT);
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) return -2;
    if (cudaDeviceSynchronize() != cudaSuccess) return -3;
    
    // Kernel 2
    update_height<<<grid, block>>>(u, v, hprev, hcur, new_h, H, dt, R, coslat, dlat, dlon, NLON, NLAT);
    err = cudaGetLastError();
    if (err != cudaSuccess) return -4;
    if (cudaDeviceSynchronize() != cudaSuccess) return -5;

    // Kernel 3
    apply_bcs_and_swap<<<grid, block>>>(hprev, hcur, new_h, NLON, NLAT);

    err = cudaGetLastError();
    if (err != cudaSuccess) return -6;
    if (cudaDeviceSynchronize() != cudaSuccess) return -7;
    return 0;
}
__global__ void apply_bcs_and_swap_old(float *hprev, float *hcur, float *new_h, const int NLON, const int NLAT) {
    const int i = blockIdx.y*blockDim.y+threadIdx.y;
    const int j = blockIdx.x*blockDim.x+threadIdx.x;
    if (i >= NLAT || j >= NLON) {
        return;
    }
    const int ij = i*NLON+j;

    const bool LEFTMOST=j==0;
    const bool RIGHTMOST=(NLON-1-j)==0;
    const bool TOP=i==0;
    const bool BOTTOM=(NLAT-1-i)==0;
    float final_h = new_h[ij];
    if (LEFTMOST){
        final_h = new_h[ij+1];
    } else if (RIGHTMOST){
        final_h = new_h[ij-1];
    } else if (TOP){
        final_h = new_h[ij+NLON];
    } else if (BOTTOM){
        final_h = new_h[ij-NLON];
    }
    hprev[ij]=hcur[ij];
    hcur[ij]=final_h;
}
