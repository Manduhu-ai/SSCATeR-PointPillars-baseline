#pragma once
#include "params.cuh"
#include "recv_queue.cuh"

struct GridQueue {
    int n_pillars = 0;
    GridParams g;
    float4* d_pts = nullptr;
    int* d_slot_cnt = nullptr;

    void alloc(const GridParams& gp, cudaStream_t st) {
        g = gp;
        n_pillars = g.nx * g.ny;
        size_t n_pts = (size_t)n_pillars * g.num_slots * g.pps;
        CUDA_CHECK(cudaMalloc(&d_pts, n_pts * sizeof(float4)));
        CUDA_CHECK(cudaMalloc(&d_slot_cnt, (size_t)n_pillars * g.num_slots * sizeof(int)));
        CUDA_CHECK(cudaMemsetAsync(d_slot_cnt, 0, (size_t)n_pillars * g.num_slots * sizeof(int), st));
    }
    void free_all() {
        if (d_pts) CUDA_CHECK(cudaFree(d_pts));
        if (d_slot_cnt) CUDA_CHECK(cudaFree(d_slot_cnt));
        d_pts = nullptr; d_slot_cnt = nullptr;
    }
    size_t bytes() const {
        return (size_t)n_pillars * g.num_slots * (g.pps * sizeof(float4) + sizeof(int));
    }
};

__global__ void grid_remove_chunk(const float4* __restrict__ old_pts, int n_old, int slot, GridParams g,
                                  int* __restrict__ slot_cnt, uint8_t* __restrict__ touched)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_old) return;
    float4 q = old_pts[i];
    int p = point_to_pillar(q.x, q.y, q.z, g);
    if (p < 0) return;
    slot_cnt[(size_t)p * g.num_slots + slot] = 0;
    touched[p] = 1;
}

__global__ void grid_add_chunk(const float4* __restrict__ new_pts, int n_new, int slot, GridParams g,
                               float4* __restrict__ grid_pts, int* __restrict__ slot_cnt,
                               uint8_t* __restrict__ touched)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_new) return;
    float4 q = new_pts[i];
    int p = point_to_pillar(q.x, q.y, q.z, g);
    if (p < 0) return;
    int k = atomicAdd(&slot_cnt[(size_t)p * g.num_slots + slot], 1);
    if (k < g.pps)
        grid_pts[((size_t)p * g.num_slots + slot) * g.pps + k] = q;
    touched[p] = 1;
}

static void grid_queue_update(GridQueue& gq, RecvQueue& recv, int slot,
                              const float4* h_new, int n_new, uint8_t* d_touched, cudaStream_t st)
{
    const int TPB = 256;
    int n_old = recv.count[slot];
    if (n_old > 0) {
        grid_remove_chunk<<<div_up(n_old, TPB), TPB, 0, st>>>(recv.slot_ptr(slot), n_old, slot, gq.g,
                                                               gq.d_slot_cnt, d_touched);
        KERNEL_CHECK("grid_remove_chunk");
    }
    recv.store(slot, h_new, n_new, st);
    n_new = recv.count[slot];
    if (n_new > 0) {
        grid_add_chunk<<<div_up(n_new, TPB), TPB, 0, st>>>(recv.slot_ptr(slot), n_new, slot, gq.g,
                                                            gq.d_pts, gq.d_slot_cnt, d_touched);
        KERNEL_CHECK("grid_add_chunk");
    }
}
