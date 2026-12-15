#pragma once
#include "params.cuh"

struct PFNParams {
    const float* w;
    const float* bn_s;
    const float* bn_t;
    int C;
    int include_padding;
};

__global__ void pillar_feature_net(const uint32_t* __restrict__ list, int m, GridParams g,
                                   const float4* __restrict__ grid_pts, const int* __restrict__ slot_cnt,
                                   PFNParams pf, float* __restrict__ pseudo,
                                   uint8_t* __restrict__ act0, int* __restrict__ tog0, int frame)
{
    int r = blockIdx.x;
    int c = threadIdx.x;
    if (r >= m || c >= pf.C) return;

    const uint32_t p = list[r];
    const int* cnt = slot_cnt + (size_t)p * g.num_slots;
    const float4* pts = grid_pts + (size_t)p * g.num_slots * g.pps;

    int n = 0;
    float sx = 0.f, sy = 0.f, sz = 0.f;
    for (int b = 0; b < g.num_slots; ++b) {
        int k = min(cnt[b], g.pps);
        for (int j = 0; j < k; ++j) {
            float4 q = pts[b * g.pps + j];
            sx += q.x; sy += q.y; sz += q.z;
        }
        n += k;
    }
    if (c == 0) {
        uint8_t now_active = (n > 0) ? 1 : 0;
        if (now_active != act0[p]) { act0[p] = now_active; tog0[p] = frame; }
    }
    float* out = pseudo + (size_t)p * pf.C;
    if (n == 0) { out[c] = 0.f; return; }

    const float mx = sx / (float)n, my = sy / (float)n, mz = sz / (float)n;
    const int ix = (int)(p / (uint32_t)g.ny), iy = (int)(p % (uint32_t)g.ny);
    const float cx = g.min_x + ((float)ix + 0.5f) * g.vx;
    const float cy = g.min_y + ((float)iy + 0.5f) * g.vy;

    float w[9];
    #pragma unroll
    for (int k = 0; k < 9; ++k) w[k] = pf.w[k * pf.C + c];
    const float s = pf.bn_s[c], t = pf.bn_t[c];

    float best = 0.f;
    const int max_total = g.num_slots * g.pps;
    if (pf.include_padding && n < max_total) best = fmaxf(t, 0.f);

    for (int b = 0; b < g.num_slots; ++b) {
        int k = min(cnt[b], g.pps);
        for (int j = 0; j < k; ++j) {
            float4 q = pts[b * g.pps + j];
            float v = w[0] * q.x + w[1] * q.y + w[2] * q.z + w[3] * q.w
                    + w[4] * (q.x - mx) + w[5] * (q.y - my) + w[6] * (q.z - mz)
                    + w[7] * (q.x - cx) + w[8] * (q.y - cy);
            v = fmaxf(s * v + t, 0.f);
            best = fmaxf(best, v);
        }
    }
    out[c] = best;
}

static void run_pillar_feature_net(const uint32_t* d_list, int m, const GridParams& g, const float4* d_grid_pts,
                                   const int* d_slot_cnt, const PFNParams& pf, float* d_pseudo,
                                   uint8_t* d_act0, int* d_tog0, int frame, cudaStream_t st)
{
    if (m <= 0) return;
    pillar_feature_net<<<m, pf.C, 0, st>>>(d_list, m, g, d_grid_pts, d_slot_cnt, pf, d_pseudo, d_act0, d_tog0, frame);
    KERNEL_CHECK("pillar_feature_net");
}
