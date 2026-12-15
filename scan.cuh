#pragma once
#include "params.cuh"

constexpr int SCAN_THREADS = 1024;

__global__ void mask_to_words(const uint8_t* __restrict__ mask, int n, int n_words, uint32_t* __restrict__ words)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    bool pred = (i < n) && (mask[i] != 0);
    uint32_t bits = __ballot_sync(0xffffffffu, pred);
    if ((threadIdx.x & 31) == 0) {
        int w = i >> 5;
        if (w < n_words) words[w] = bits;
    }
}

__global__ void scan_words_single_block(const uint32_t* __restrict__ words, int n_words,
                                        uint32_t* __restrict__ word_prefix, uint32_t* __restrict__ total)
{
    __shared__ uint32_t s[SCAN_THREADS];
    int tid = threadIdx.x;
    int per = (n_words + SCAN_THREADS - 1) / SCAN_THREADS;
    int begin = tid * per;
    int end = min(begin + per, n_words);

    uint32_t local = 0;
    for (int w = begin; w < end; ++w) local += __popc(words[w]);
    s[tid] = local;
    __syncthreads();
    for (int off = 1; off < SCAN_THREADS; off <<= 1) {
        uint32_t v = (tid >= off) ? s[tid - off] : 0u;
        __syncthreads();
        s[tid] += v;
        __syncthreads();
    }
    uint32_t run = s[tid] - local;
    for (int w = begin; w < end; ++w) {
        word_prefix[w] = run;
        run += __popc(words[w]);
    }
    if (tid == SCAN_THREADS - 1) *total = s[tid];
}

__global__ void words_to_list(const uint32_t* __restrict__ words, const uint32_t* __restrict__ word_prefix,
                              int n, uint32_t* __restrict__ list)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    uint32_t w = words[i >> 5];
    int b = i & 31;
    if ((w >> b) & 1u) {
        uint32_t pos = word_prefix[i >> 5] + __popc(w & ((1u << b) - 1u));
        list[pos] = (uint32_t)i;
    }
}

struct Compactor {
    int max_sites = 0;
    uint32_t* d_words = nullptr;
    uint32_t* d_prefix = nullptr;
    uint32_t* d_total = nullptr;
    uint32_t* h_total = nullptr;

    void alloc(int max_n) {
        max_sites = max_n;
        int nw = div_up(max_n, WORD_BITS);
        CUDA_CHECK(cudaMalloc(&d_words, nw * sizeof(uint32_t)));
        CUDA_CHECK(cudaMalloc(&d_prefix, nw * sizeof(uint32_t)));
        CUDA_CHECK(cudaMalloc(&d_total, sizeof(uint32_t)));
        CUDA_CHECK(cudaMallocHost(&h_total, sizeof(uint32_t)));
    }
    void free_all() {
        if (d_words) CUDA_CHECK(cudaFree(d_words));
        if (d_prefix) CUDA_CHECK(cudaFree(d_prefix));
        if (d_total) CUDA_CHECK(cudaFree(d_total));
        if (h_total) CUDA_CHECK(cudaFreeHost(h_total));
        d_words = d_prefix = d_total = h_total = nullptr;
    }

    int compact(uint8_t* d_mask, int n, uint32_t* d_list, cudaStream_t st) {
        if (n > max_sites) { fprintf(stderr, "Compactor: n=%d > max=%d\n", n, max_sites); exit(1); }
        const int TPB = 256;
        int n_words = div_up(n, WORD_BITS);
        mask_to_words<<<div_up((long long)n_words * WORD_BITS, TPB), TPB, 0, st>>>(d_mask, n, n_words, d_words);
        KERNEL_CHECK("mask_to_words");
        scan_words_single_block<<<1, SCAN_THREADS, 0, st>>>(d_words, n_words, d_prefix, d_total);
        KERNEL_CHECK("scan_words_single_block");
        words_to_list<<<div_up(n, TPB), TPB, 0, st>>>(d_words, d_prefix, n, d_list);
        KERNEL_CHECK("words_to_list");
        CUDA_CHECK(cudaMemsetAsync(d_mask, 0, (size_t)n, st));
        CUDA_CHECK(cudaMemcpyAsync(h_total, d_total, sizeof(uint32_t), cudaMemcpyDeviceToHost, st));
        CUDA_CHECK(cudaStreamSynchronize(st));
        return (int)*h_total;
    }
};
