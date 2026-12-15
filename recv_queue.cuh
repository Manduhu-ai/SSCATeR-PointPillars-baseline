#pragma once
#include "params.cuh"

struct RecvQueue {
    int num_slots = 0;
    int capacity = 0;
    float4* d_points = nullptr;
    std::vector<int> count;

    void alloc(int slots, int cap) {
        num_slots = slots;
        capacity = cap;
        CUDA_CHECK(cudaMalloc(&d_points, (size_t)slots * cap * sizeof(float4)));
        count.assign(slots, 0);
    }
    void free_all() {
        if (d_points) CUDA_CHECK(cudaFree(d_points));
        d_points = nullptr;
    }
    float4* slot_ptr(int slot) const { return d_points + (size_t)slot * capacity; }

    void store(int slot, const float4* h_points, int n, cudaStream_t st) {
        if (n > capacity) {
            fprintf(stderr, "RecvQueue: chunk has %d points, capacity is %d -> truncated\n", n, capacity);
            n = capacity;
        }
        if (n > 0)
            CUDA_CHECK(cudaMemcpyAsync(slot_ptr(slot), h_points, (size_t)n * sizeof(float4),
                                       cudaMemcpyHostToDevice, st));
        count[slot] = n;
    }
};
