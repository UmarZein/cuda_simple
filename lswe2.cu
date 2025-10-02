#include <cuda_runtime.h>

#define BX 8 
#define BY 8 
#define UKIND 123 
#define VKIND 122 
#define HKIND 121 
#define AX1 1 
#define AX0 0 
#define AX_ 0 

__global__ void update_velocities(float *u, float *v, const float g, const float dt, const float R, const float *coslat, const float dlat, const float dlon, const float *hcur, const float *H, const int NLON, const int NLAT){

    const int i = blockIdx.y*blockDim.y+threadIdx.y;
    const int j = blockIdx.x*blockDim.x+threadIdx.x;
    if (i >= NLAT-1 || j >= NLON-1) {
        return;
    }
    const int ij = i*NLON+j;

    const bool LEFTMOST=j==0;
    const bool RIGHTMOST=(NLON-2-j)==0;
    const bool TOP=i==0;
    const bool BOTTOM=(NLAT-2-i)==0;
    // leapfrog odd-phase
    if (j<NLON){
        const float dh_dlon=hcur[ij+1]-hcur[ij];
        u[ij] = u[ij]-g*dt / (R*coslat[ij]*dlon)*dh_dlon;
        if (LEFTMOST || RIGHTMOST) {
            u[ij] = 0.0f;
        }
    }
    if (i<NLAT){
        const float dh_dlat=hcur[ij+NLON]*coslat[ij+NLON]-hcur[ij]*coslat[ij];
        v[ij] = v[ij]-g*dt / (R*dlat)*dh_dlat;
        if (TOP || BOTTOM) {
            v[ij] = 0.0f;
        }
    }
}
__global__ void update_height(const float *u, const float *v, float *hprev, const float *hcur, float *new_h, const float *H, const float dt, const float R, const float *coslat, const float dlat, const float dlon, const int NLON, const int NLAT) {
    const int i = blockIdx.y*blockDim.y+threadIdx.y;
    const int j = blockIdx.x*blockDim.x+threadIdx.x;
    if (i >= NLAT || j >= NLON) {
        return;
    }
    const int ij = i*NLON+j;
    const bool LEFTMOST = j == 0;
    const bool RIGHTMOST = (NLON - 1 - j) == 0;
    const bool TOP = i == 0;
    const bool BOTTOM = (NLAT - 1 - i) == 0;
    // new_h,hprev,hcur: (NLAT, NLON)
    // u (NLAT, NLON-1)
    // v (NLAT-1, NLON)
    
    // leapfrog even-phase
    float du;
    if (LEFTMOST){
        du = u[ij]*H[ij];
    } else if (RIGHTMOST){
        du = -u[ij-1]*H[ij-1];
    }else
        du = u[ij]*H[ij]-u[ij-1]*H[ij-1];
    float dv;
    if (TOP){
        dv = v[ij]*H[ij];
    } else if (BOTTOM){
        dv = -v[ij-NLON]*H[ij-NLON];
    } else 
        dv = v[ij]*H[ij]-v[ij-NLON]*H[ij-NLON];
    const float term = du/dlon+dv/dlat;

    new_h[ij]=hprev[ij] - 2.0*dt*term/(R*coslat[ij]);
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
    // LSWE with staggered grid
    // u (NLAT, NLON-1)
    // v (NLAT-1, NLON)
    // coslat (NLAT, NLON)
    // hprev (NLAT, NLON)
    // h (NLAT, NLON)
    // new_h (NLAT, NLON)
    // H (NLAT, NLON) depth=H+h
    dim3 block(BX, BY);
    dim3 grid((NLON + BX - 1) / BX,   // ceil division for width
              (NLAT + BY - 1) / BY);  // ceil division for height

    // Kernel 1
    update_velocities<<<grid, block>>>(u, v, g, dt, R, coslat, dlat, dlon, hcur, H, NLON, NLAT);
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
