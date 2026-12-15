#pragma once

#ifndef _CRT_SECURE_NO_WARNINGS
#define _CRT_SECURE_NO_WARNINGS
#endif
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <algorithm>
#include <cstring>
#include <cmath>
#include <vector>
#include <string>
#include <cuda_runtime.h>
#include <cublas_v2.h>

#define CUDA_CHECK(call)                                                                              \
    do {                                                                                              \
        cudaError_t e_ = (call);                                                                      \
        if (e_ != cudaSuccess) {                                                                      \
            fprintf(stderr, "CUDA error '%s' at %s:%d: %s\n", #call, __FILE__, __LINE__,              \
                    cudaGetErrorString(e_));                                                          \
            exit(EXIT_FAILURE);                                                                       \
        }                                                                                             \
    } while (0)

#define CUBLAS_CHECK(call)                                                                            \
    do {                                                                                              \
        cublasStatus_t s_ = (call);                                                                   \
        if (s_ != CUBLAS_STATUS_SUCCESS) {                                                            \
            fprintf(stderr, "cuBLAS error %d at %s:%d\n", (int)s_, __FILE__, __LINE__);               \
            exit(EXIT_FAILURE);                                                                       \
        }                                                                                             \
    } while (0)

static bool g_debug_sync = false;

#define KERNEL_CHECK(name)                                                                            \
    do {                                                                                              \
        cudaError_t e_ = cudaGetLastError();                                                          \
        if (e_ == cudaSuccess && g_debug_sync) e_ = cudaDeviceSynchronize();                          \
        if (e_ != cudaSuccess) {                                                                      \
            fprintf(stderr, "Kernel '%s' failed (%s:%d): %s\n", name, __FILE__, __LINE__,             \
                    cudaGetErrorString(e_));                                                          \
            exit(EXIT_FAILURE);                                                                       \
        }                                                                                             \
    } while (0)

constexpr float PP_PI = 3.14159265358979323846f;
constexpr int   WORD_BITS = 32;

static inline int div_up(long long a, long long b) { return (int)((a + b - 1) / b); }

enum : uint32_t {
    FLAG_NONZERO = 1u,
    FLAG_TOGGLED = 2u,
    FLAG_ACTIVE  = 4u,
};

struct PPConfig {
    float min_x = 0.0f,    max_x = 80.64f;
    float min_y = -40.32f, max_y = 40.32f;
    float min_z = -11.0f,  max_z = 11.0f;
    float voxel_x = 0.16f, voxel_y = 0.16f;

    int num_slots = 10;
    int points_per_slot = 20;
    int max_points_per_frame = 40000;
    bool pfn_include_padding = true;

    int pfn_channels = 64;
    int channels = 64;
    int num_subm[3] = {3, 5, 5};
    int conv_kernel = 3, conv_pad = 1;
    int deconv_stride[3] = {1, 2, 4};
    int deconv_kernel[3] = {3, 3, 3};
    int deconv_pad[3] = {1, 1, 1};

    int nb_anchors = 21;
    int nb_classes = 1;
    float anchor_center_offset = 0.5f;
    float angle_sign = -1.0f;

    float score_thresh = 0.3f;
    float nms_iou_thresh = 0.1f;
    int nms_pre_max = 4096;
    int nms_post_max = 500;
    bool nms_per_class = false;

    int gemm_chunk_rows = 32768;
    int refresh_period = 1000;
    float delta_eps = 0.0f;
    uint32_t seed = 1234;

    int nx() const { return (int)std::lround((max_x - min_x) / voxel_x); }
    int ny() const { return (int)std::lround((max_y - min_y) / voxel_y); }
    int head_nx() const { return nx() / 2; }
    int head_ny() const { return ny() / 2; }
    int head_channels() const { return nb_anchors * (9 + nb_classes); }

    int off_occ()  const { return 0; }
    int off_loc()  const { return nb_anchors; }
    int off_size() const { return 4 * nb_anchors; }
    int off_ang()  const { return 7 * nb_anchors; }
    int off_hdg()  const { return 8 * nb_anchors; }
    int off_clf()  const { return 9 * nb_anchors; }
};

struct GridParams {
    float min_x, min_y, min_z, max_z;
    float vx, vy;
    int nx, ny;
    int num_slots;
    int pps;
};

static inline GridParams make_grid_params(const PPConfig& c) {
    GridParams g;
    g.min_x = c.min_x; g.min_y = c.min_y; g.min_z = c.min_z; g.max_z = c.max_z;
    g.vx = c.voxel_x;  g.vy = c.voxel_y;
    g.nx = c.nx();     g.ny = c.ny();
    g.num_slots = c.num_slots;
    g.pps = c.points_per_slot;
    return g;
}

__host__ __device__ __forceinline__ int point_to_pillar(float x, float y, float z, const GridParams& g) {
    if (!(z >= g.min_z && z < g.max_z)) return -1;
    float fx = (x - g.min_x) / g.vx;
    float fy = (y - g.min_y) / g.vy;
    if (!(fx >= 0.0f && fx < (float)g.nx && fy >= 0.0f && fy < (float)g.ny)) return -1;
    int ix = (int)fx;
    int iy = (int)fy;
    if (ix >= g.nx) ix = g.nx - 1;
    if (iy >= g.ny) iy = g.ny - 1;
    return ix * g.ny + iy;
}

struct Rng {
    uint64_t s;
    explicit Rng(uint64_t seed) : s(seed * 6364136223846793005ULL + 1442695040888963407ULL) {}
    uint32_t next() {
        uint64_t old = s;
        s = old * 6364136223846793005ULL + 1442695040888963407ULL;
        uint32_t xorshifted = (uint32_t)(((old >> 18u) ^ old) >> 27u);
        uint32_t rot = (uint32_t)(old >> 59u);
        return (xorshifted >> rot) | (xorshifted << ((32u - rot) & 31u));
    }
    float uniform() { return (next() >> 8) * (1.0f / 16777216.0f); }
    float uniform(float a, float b) { return a + (b - a) * uniform(); }
    float normal() {
        float u1 = uniform(), u2 = uniform();
        if (u1 < 1e-7f) u1 = 1e-7f;
        return std::sqrt(-2.0f * std::log(u1)) * std::cos(2.0f * PP_PI * u2);
    }
};
