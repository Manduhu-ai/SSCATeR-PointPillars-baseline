#pragma once
#include "params.cuh"

struct Box3D {
    float x, y, z;
    float l, w, h;
    float yaw;
    float score;
    float heading;
    int cls;
    int id;
};

constexpr int NMS_TPB = 64;
constexpr int NMS_MAX_BOXES = 4096;

__host__ __device__ inline void box_corners_bev(float cx, float cy, float l, float w, float yaw, float* px, float* py)
{
    float c = cosf(yaw), s = sinf(yaw);
    const float dx[4] = { 0.5f * l, -0.5f * l, -0.5f * l,  0.5f * l};
    const float dy[4] = { 0.5f * w,  0.5f * w, -0.5f * w, -0.5f * w};
    for (int i = 0; i < 4; ++i) {
        px[i] = cx + dx[i] * c - dy[i] * s;
        py[i] = cy + dx[i] * s + dy[i] * c;
    }
}

__host__ __device__ inline float rotated_iou_bev(float ax, float ay, float al, float aw, float ayaw,
                                                 float bx, float by, float bl, float bw, float byaw)
{
    float area_a = al * aw, area_b = bl * bw;
    if (!(area_a > 0.f) || !(area_b > 0.f)) return 0.f;
    float ra = 0.5f * sqrtf(al * al + aw * aw), rb = 0.5f * sqrtf(bl * bl + bw * bw);
    float ddx = bx - ax, ddy = by - ay;
    if (ddx * ddx + ddy * ddy > (ra + rb) * (ra + rb)) return 0.f;

    float px[16], py[16], qx[16], qy[16];
    box_corners_bev(ax, ay, al, aw, ayaw, px, py);
    float cxs[4], cys[4];
    box_corners_bev(bx, by, bl, bw, byaw, cxs, cys);
    int n = 4;
    for (int e = 0; e < 4 && n > 0; ++e) {
        float x1 = cxs[e], y1 = cys[e], x2 = cxs[(e + 1) & 3], y2 = cys[(e + 1) & 3];
        float ex = x2 - x1, ey = y2 - y1;
        int m = 0;
        for (int i = 0; i < n; ++i) {
            int j = (i + 1 == n) ? 0 : i + 1;
            float si = ex * (py[i] - y1) - ey * (px[i] - x1);
            float sj = ex * (py[j] - y1) - ey * (px[j] - x1);
            bool in_i = si >= 0.f, in_j = sj >= 0.f;
            if (in_i) { qx[m] = px[i]; qy[m] = py[i]; ++m; }
            if (in_i != in_j) {
                float tt = si / (si - sj);
                qx[m] = px[i] + tt * (px[j] - px[i]);
                qy[m] = py[i] + tt * (py[j] - py[i]);
                ++m;
            }
        }
        n = m;
        for (int i = 0; i < n; ++i) { px[i] = qx[i]; py[i] = qy[i]; }
    }
    float inter = 0.f;
    for (int i = 0; i < n; ++i) {
        int j = (i + 1 == n) ? 0 : i + 1;
        inter += px[i] * py[j] - px[j] * py[i];
    }
    inter = fmaxf(0.5f * inter, 0.f);
    float uni = area_a + area_b - inter;
    return (uni > 0.f) ? inter / uni : 0.f;
}

__global__ void rank_sort_boxes(const Box3D* __restrict__ in, int n, Box3D* __restrict__ out)
{
    __shared__ float s_score[256];
    __shared__ int s_id[256];
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    float si = 0.f; int idi = 0;
    if (i < n) { si = in[i].score; idi = in[i].id; }
    int rank = 0;
    for (int base = 0; base < n; base += 256) {
        int j = base + threadIdx.x;
        if (threadIdx.x < 256) {
            s_score[threadIdx.x] = (j < n) ? in[j].score : -1.f;
            s_id[threadIdx.x] = (j < n) ? in[j].id : 0x7fffffff;
        }
        __syncthreads();
        int lim = min(256, n - base);
        if (i < n)
            for (int k = 0; k < lim; ++k)
                rank += (s_score[k] > si) || (s_score[k] == si && s_id[k] < idi);
        __syncthreads();
    }
    if (i < n) out[rank] = in[i];
}

__global__ void nms_mask_kernel(const Box3D* __restrict__ boxes, int n, float thresh, int per_class,
                                unsigned long long* __restrict__ mask)
{
    const int row_blk = blockIdx.y, col_blk = blockIdx.x;
    if (row_blk > col_blk) return;
    const int col_blocks = (n + NMS_TPB - 1) / NMS_TPB;
    const int row_size = min(n - row_blk * NMS_TPB, NMS_TPB);
    const int col_size = min(n - col_blk * NMS_TPB, NMS_TPB);

    __shared__ float sb[NMS_TPB][6];
    if ((int)threadIdx.x < col_size) {
        const Box3D& b = boxes[col_blk * NMS_TPB + threadIdx.x];
        sb[threadIdx.x][0] = b.x; sb[threadIdx.x][1] = b.y; sb[threadIdx.x][2] = b.l;
        sb[threadIdx.x][3] = b.w; sb[threadIdx.x][4] = b.yaw; sb[threadIdx.x][5] = (float)b.cls;
    }
    __syncthreads();
    if ((int)threadIdx.x < row_size) {
        const int i = row_blk * NMS_TPB + threadIdx.x;
        const Box3D bi = boxes[i];
        unsigned long long bits = 0ULL;
        int start = (row_blk == col_blk) ? (int)threadIdx.x + 1 : 0;
        for (int j = start; j < col_size; ++j) {
            if (per_class && (int)sb[j][5] != bi.cls) continue;
            float iou = rotated_iou_bev(bi.x, bi.y, bi.l, bi.w, bi.yaw, sb[j][0], sb[j][1], sb[j][2], sb[j][3], sb[j][4]);
            if (iou > thresh) bits |= 1ULL << j;
        }
        mask[(size_t)i * col_blocks + col_blk] = bits;
    }
}

__global__ void nms_greedy_warp(const unsigned long long* __restrict__ mask, int n, int max_out,
                                int* __restrict__ keep, int* __restrict__ n_keep)
{
    const int lane = threadIdx.x;
    const int col_blocks = (n + NMS_TPB - 1) / NMS_TPB;
    unsigned long long rem0 = 0ULL, rem1 = 0ULL;
    int cnt = 0;
    for (int i = 0; i < n && cnt < max_out; ++i) {
        const int w = i >> 6, b = i & 63;
        unsigned long long mine = (w < 32) ? rem0 : rem1;
        unsigned long long word = __shfl_sync(0xffffffffu, mine, w & 31);
        if (!((word >> b) & 1ULL)) {
            if (lane == 0) keep[cnt] = i;
            ++cnt;
            const unsigned long long* row = mask + (size_t)i * col_blocks;
            if (lane >= w && lane < col_blocks) rem0 |= row[lane];
            if (lane + 32 >= w && lane + 32 < col_blocks) rem1 |= row[lane + 32];
        }
    }
    if (lane == 0) *n_keep = cnt;
}

__global__ void gather_kept_boxes(const Box3D* __restrict__ sorted, const int* __restrict__ keep,
                                  const int* __restrict__ n_keep, Box3D* __restrict__ out)
{
    int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k < *n_keep) out[k] = sorted[keep[k]];
}

struct NmsBuffers {
    Box3D* d_sorted = nullptr;
    unsigned long long* d_mask = nullptr;
    int* d_keep = nullptr;
    int* d_n_keep = nullptr;
    Box3D* d_out = nullptr;
    int* h_n_keep = nullptr;
    Box3D* h_out = nullptr;
    int max_out = 0;

    void alloc(int max_boxes, int max_out_) {
        max_out = max_out_;
        int col_blocks = div_up(max_boxes, NMS_TPB);
        CUDA_CHECK(cudaMalloc(&d_sorted, (size_t)max_boxes * sizeof(Box3D)));
        CUDA_CHECK(cudaMalloc(&d_mask, (size_t)max_boxes * col_blocks * sizeof(unsigned long long)));
        CUDA_CHECK(cudaMalloc(&d_keep, (size_t)max_boxes * sizeof(int)));
        CUDA_CHECK(cudaMalloc(&d_n_keep, sizeof(int)));
        CUDA_CHECK(cudaMalloc(&d_out, (size_t)max_out * sizeof(Box3D)));
        CUDA_CHECK(cudaMallocHost(&h_n_keep, sizeof(int)));
        CUDA_CHECK(cudaMallocHost(&h_out, (size_t)max_out * sizeof(Box3D)));
    }
    void free_all() {
        if (d_sorted) CUDA_CHECK(cudaFree(d_sorted));
        if (d_mask) CUDA_CHECK(cudaFree(d_mask));
        if (d_keep) CUDA_CHECK(cudaFree(d_keep));
        if (d_n_keep) CUDA_CHECK(cudaFree(d_n_keep));
        if (d_out) CUDA_CHECK(cudaFree(d_out));
        if (h_n_keep) CUDA_CHECK(cudaFreeHost(h_n_keep));
        if (h_out) CUDA_CHECK(cudaFreeHost(h_out));
        d_sorted = nullptr; d_mask = nullptr; d_keep = nullptr; d_n_keep = nullptr; d_out = nullptr;
        h_n_keep = nullptr; h_out = nullptr;
    }
};

static int run_nms(NmsBuffers& nb, const Box3D* d_cand, int n, float iou_thresh, bool per_class, cudaStream_t st)
{
    if (n <= 0) return 0;
    if (n > NMS_MAX_BOXES) { fprintf(stderr, "run_nms: n=%d > %d\n", n, NMS_MAX_BOXES); exit(1); }
    rank_sort_boxes<<<div_up(n, 256), 256, 0, st>>>(d_cand, n, nb.d_sorted);
    KERNEL_CHECK("rank_sort_boxes");
    int col_blocks = div_up(n, NMS_TPB);
    dim3 grid(col_blocks, col_blocks);
    nms_mask_kernel<<<grid, NMS_TPB, 0, st>>>(nb.d_sorted, n, iou_thresh, per_class ? 1 : 0, nb.d_mask);
    KERNEL_CHECK("nms_mask_kernel");
    nms_greedy_warp<<<1, 32, 0, st>>>(nb.d_mask, n, nb.max_out, nb.d_keep, nb.d_n_keep);
    KERNEL_CHECK("nms_greedy_warp");
    gather_kept_boxes<<<div_up(nb.max_out, 256), 256, 0, st>>>(nb.d_sorted, nb.d_keep, nb.d_n_keep, nb.d_out);
    KERNEL_CHECK("gather_kept_boxes");
    CUDA_CHECK(cudaMemcpyAsync(nb.h_n_keep, nb.d_n_keep, sizeof(int), cudaMemcpyDeviceToHost, st));
    CUDA_CHECK(cudaStreamSynchronize(st));
    int k = *nb.h_n_keep;
    if (k > 0) {
        CUDA_CHECK(cudaMemcpyAsync(nb.h_out, nb.d_out, (size_t)k * sizeof(Box3D), cudaMemcpyDeviceToHost, st));
        CUDA_CHECK(cudaStreamSynchronize(st));
    }
    return k;
}
