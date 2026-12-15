#pragma once
#include "params.cuh"
#include "nms.cuh"

constexpr int SCORE_BINS = 8192;

struct DecodeParams {
    int nx, ny;
    int A, NC, NH;
    int off_occ, off_loc, off_size, off_ang, off_hdg, off_clf;
    float score_thresh;
    float min_x, min_y, cell_x, cell_y, center_off, angle_sign;
    const float* anchors;
    const float* bias;
    const uint8_t* act[3];
};

__device__ __forceinline__ float sigmoidf_(float x) { return 1.0f / (1.0f + expf(-x)); }

__device__ __forceinline__ float anchor_score(const float* __restrict__ zh, const DecodeParams& dp, int s, int a)
{
    if (!(dp.act[0][s] | dp.act[1][s] | dp.act[2][s])) return -1.f;
    float sc = sigmoidf_(zh[(size_t)s * dp.NH + dp.off_occ + a] + dp.bias[dp.off_occ + a]);
    return (sc >= dp.score_thresh) ? sc : -1.f;
}

__device__ __forceinline__ int score_bin(float sc) { return min(SCORE_BINS - 1, (int)(sc * (float)SCORE_BINS)); }

__global__ void head_score_hist(const float* __restrict__ zh, DecodeParams dp, int* __restrict__ hist)
{
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (size_t)dp.nx * dp.ny * dp.A) return;
    int s = (int)(idx / dp.A), a = (int)(idx % dp.A);
    float sc = anchor_score(zh, dp, s, a);
    if (sc >= 0.f) atomicAdd(&hist[score_bin(sc)], 1);
}

__global__ void head_select_cutoff(const int* __restrict__ hist, int K, int* __restrict__ sel)
{
    __shared__ int s_sum[SCAN_THREADS];
    __shared__ int s_best;
    const int per = SCORE_BINS / SCAN_THREADS;
    const int tid = threadIdx.x;
    const int b0 = tid * per;
    int local = 0;
    for (int b = b0; b < b0 + per; ++b) local += hist[b];
    s_sum[tid] = local;
    if (tid == 0) s_best = SCORE_BINS;
    __syncthreads();
    for (int off = 1; off < SCAN_THREADS; off <<= 1) {
        int v = (tid + off < SCAN_THREADS) ? s_sum[tid + off] : 0;
        __syncthreads();
        s_sum[tid] += v;
        __syncthreads();
    }
    int running = s_sum[tid] - local;
    for (int b = b0 + per - 1; b >= b0; --b) {
        running += hist[b];
        if (running <= K) atomicMin(&s_best, b);
    }
    __syncthreads();
    if (tid == 0) {
        int best = s_best;
        if (best == SCORE_BINS) {
            sel[0] = SCORE_BINS - 1;
            sel[1] = K;
        } else {
            sel[0] = best;
            sel[1] = K;
        }
    }
}

__global__ void head_decode_select(const float* __restrict__ zh, DecodeParams dp, const int* __restrict__ sel,
                                   int* __restrict__ counter, Box3D* __restrict__ cand)
{
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (size_t)dp.nx * dp.ny * dp.A) return;
    int s = (int)(idx / dp.A), a = (int)(idx % dp.A);
    float sc = anchor_score(zh, dp, s, a);
    if (sc < 0.f || score_bin(sc) < sel[0]) return;
    int j = atomicAdd(counter, 1);
    if (j >= sel[1]) return;

    const float* h = zh + (size_t)s * dp.NH;
    const float* bb = dp.bias;
    const float* an = dp.anchors + a * 5;
    const float la = an[0], wa = an[1], ha = an[2], za = an[3], ya = an[4];
    const int ix = s / dp.ny, iy = s % dp.ny;
    const float xa = dp.min_x + ((float)ix + dp.center_off) * dp.cell_x;
    const float yac = dp.min_y + ((float)iy + dp.center_off) * dp.cell_y;
    const float diag = sqrtf(la * la + wa * wa);

    Box3D b;
    int ol = dp.off_loc + a * 3, os = dp.off_size + a * 3;
    b.x = (h[ol + 0] + bb[ol + 0]) * diag + xa;
    b.y = (h[ol + 1] + bb[ol + 1]) * diag + yac;
    b.z = (h[ol + 2] + bb[ol + 2]) * ha + za;
    b.l = expf(fminf(h[os + 0] + bb[os + 0], 10.f)) * la;
    b.w = expf(fminf(h[os + 1] + bb[os + 1], 10.f)) * wa;
    b.h = expf(fminf(h[os + 2] + bb[os + 2], 10.f)) * ha;
    float ang = fminf(fmaxf(h[dp.off_ang + a] + bb[dp.off_ang + a], -1.f), 1.f);
    b.yaw = ya + dp.angle_sign * asinf(ang);
    b.heading = sigmoidf_(h[dp.off_hdg + a] + bb[dp.off_hdg + a]);
    int best_c = 0;
    float best_v = h[dp.off_clf + a * dp.NC] + bb[dp.off_clf + a * dp.NC];
    for (int k = 1; k < dp.NC; ++k) {
        float v = h[dp.off_clf + a * dp.NC + k] + bb[dp.off_clf + a * dp.NC + k];
        if (v > best_v) { best_v = v; best_c = k; }
    }
    b.cls = best_c;
    b.score = sc;
    b.id = s * dp.A + a;
    cand[j] = b;
}

struct HeadDecoder {
    DecodeParams dp;
    int K = 4096;
    int* d_hist = nullptr;
    int* d_sel = nullptr;
    int* d_counter = nullptr;
    int* h_counter = nullptr;
    Box3D* d_cand = nullptr;
    float* d_anchors = nullptr;
    float* d_bias = nullptr;
    NmsBuffers nms;
    int last_num_candidates = 0;

    void alloc(const PPConfig& c, const std::vector<float>& anchors, const std::vector<float>& bias,
               const uint8_t* actD1, const uint8_t* actD2, const uint8_t* actD3) {
        K = std::min(c.nms_pre_max, NMS_MAX_BOXES);
        dp.nx = c.head_nx(); dp.ny = c.head_ny();
        dp.A = c.nb_anchors; dp.NC = c.nb_classes; dp.NH = c.head_channels();
        dp.off_occ = c.off_occ(); dp.off_loc = c.off_loc(); dp.off_size = c.off_size();
        dp.off_ang = c.off_ang(); dp.off_hdg = c.off_hdg(); dp.off_clf = c.off_clf();
        dp.score_thresh = c.score_thresh;
        dp.min_x = c.min_x; dp.min_y = c.min_y;
        dp.cell_x = 2.0f * c.voxel_x; dp.cell_y = 2.0f * c.voxel_y;
        dp.center_off = c.anchor_center_offset; dp.angle_sign = c.angle_sign;
        CUDA_CHECK(cudaMalloc(&d_anchors, anchors.size() * sizeof(float)));
        CUDA_CHECK(cudaMemcpy(d_anchors, anchors.data(), anchors.size() * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMalloc(&d_bias, bias.size() * sizeof(float)));
        CUDA_CHECK(cudaMemcpy(d_bias, bias.data(), bias.size() * sizeof(float), cudaMemcpyHostToDevice));
        dp.anchors = d_anchors; dp.bias = d_bias;
        dp.act[0] = actD1; dp.act[1] = actD2; dp.act[2] = actD3;
        CUDA_CHECK(cudaMalloc(&d_hist, SCORE_BINS * sizeof(int)));
        CUDA_CHECK(cudaMalloc(&d_sel, 2 * sizeof(int)));
        CUDA_CHECK(cudaMalloc(&d_counter, sizeof(int)));
        CUDA_CHECK(cudaMallocHost(&h_counter, sizeof(int)));
        CUDA_CHECK(cudaMalloc(&d_cand, (size_t)K * sizeof(Box3D)));
        nms.alloc(K, c.nms_post_max);
    }
    void free_all() {
        if (d_hist) CUDA_CHECK(cudaFree(d_hist));
        if (d_sel) CUDA_CHECK(cudaFree(d_sel));
        if (d_counter) CUDA_CHECK(cudaFree(d_counter));
        if (h_counter) CUDA_CHECK(cudaFreeHost(h_counter));
        if (d_cand) CUDA_CHECK(cudaFree(d_cand));
        if (d_anchors) CUDA_CHECK(cudaFree(d_anchors));
        if (d_bias) CUDA_CHECK(cudaFree(d_bias));
        nms.free_all();
        d_hist = d_sel = d_counter = h_counter = nullptr; d_cand = nullptr; d_anchors = d_bias = nullptr;
    }

    int run(const float* d_zhead, float iou_thresh, bool per_class, cudaStream_t st) {
        const int TPB = 256;
        long long total = (long long)dp.nx * dp.ny * dp.A;
        CUDA_CHECK(cudaMemsetAsync(d_hist, 0, SCORE_BINS * sizeof(int), st));
        CUDA_CHECK(cudaMemsetAsync(d_counter, 0, sizeof(int), st));
        head_score_hist<<<div_up(total, TPB), TPB, 0, st>>>(d_zhead, dp, d_hist);
        KERNEL_CHECK("head_score_hist");
        head_select_cutoff<<<1, SCAN_THREADS, 0, st>>>(d_hist, K, d_sel);
        KERNEL_CHECK("head_select_cutoff");
        head_decode_select<<<div_up(total, TPB), TPB, 0, st>>>(d_zhead, dp, d_sel, d_counter, d_cand);
        KERNEL_CHECK("head_decode_select");
        CUDA_CHECK(cudaMemcpyAsync(h_counter, d_counter, sizeof(int), cudaMemcpyDeviceToHost, st));
        CUDA_CHECK(cudaStreamSynchronize(st));
        int n = std::min(*h_counter, K);
        last_num_candidates = n;
        return run_nms(nms, d_cand, n, iou_thresh, per_class, st);
    }
};
