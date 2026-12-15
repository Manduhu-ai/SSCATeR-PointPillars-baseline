#pragma once
#include "params.cuh"
#include "scan.cuh"

struct ActGroup {
    std::string name;
    int n_sites = 0;
    int* d_cnt = nullptr;
    uint8_t* d_act = nullptr;
    int* d_tog = nullptr;

    void alloc(const std::string& nm, int n, bool with_cnt) {
        name = nm; n_sites = n;
        if (with_cnt) CUDA_CHECK(cudaMalloc(&d_cnt, (size_t)n * sizeof(int)));
        CUDA_CHECK(cudaMalloc(&d_act, (size_t)n));
        CUDA_CHECK(cudaMalloc(&d_tog, (size_t)n * sizeof(int)));
    }
    void reset(cudaStream_t st) {
        if (d_cnt) CUDA_CHECK(cudaMemsetAsync(d_cnt, 0, (size_t)n_sites * sizeof(int), st));
        CUDA_CHECK(cudaMemsetAsync(d_act, 0, (size_t)n_sites, st));
        CUDA_CHECK(cudaMemsetAsync(d_tog, 0xff, (size_t)n_sites * sizeof(int), st));
    }
    void free_all() {
        if (d_cnt) CUDA_CHECK(cudaFree(d_cnt));
        if (d_act) CUDA_CHECK(cudaFree(d_act));
        if (d_tog) CUDA_CHECK(cudaFree(d_tog));
        d_cnt = nullptr; d_act = nullptr; d_tog = nullptr;
    }
};

struct SparseLevel {
    std::string name;
    int nx = 0, ny = 0, n_sites = 0, C = 0;
    float* d_z = nullptr;
    float* d_a = nullptr;
    uint8_t* d_touched = nullptr;
    uint32_t* d_list = nullptr;
    int m = 0;

    int n_slices = 1;
    ActGroup* groups[3] = {nullptr, nullptr, nullptr};
    bool owner[3] = {false, false, false};
    bool identity = false;
    float* d_bn_s = nullptr;
    float* d_bn_t = nullptr;
    std::vector<float> h_bn_s, h_bn_t;

    void alloc(const std::string& nm, int nx_, int ny_, int C_, bool with_state) {
        name = nm; nx = nx_; ny = ny_; n_sites = nx * ny; C = C_;
        CUDA_CHECK(cudaMalloc(&d_z, (size_t)n_sites * C * sizeof(float)));
        if (with_state) {
            CUDA_CHECK(cudaMalloc(&d_a, (size_t)n_sites * C * sizeof(float)));
            CUDA_CHECK(cudaMalloc(&d_touched, (size_t)n_sites));
            CUDA_CHECK(cudaMalloc(&d_list, (size_t)n_sites * sizeof(uint32_t)));
            CUDA_CHECK(cudaMalloc(&d_bn_s, (size_t)C * sizeof(float)));
            CUDA_CHECK(cudaMalloc(&d_bn_t, (size_t)C * sizeof(float)));
        }
    }
    void reset(cudaStream_t st) {
        CUDA_CHECK(cudaMemsetAsync(d_z, 0, (size_t)n_sites * C * sizeof(float), st));
        if (d_a) CUDA_CHECK(cudaMemsetAsync(d_a, 0, (size_t)n_sites * C * sizeof(float), st));
        if (d_touched) CUDA_CHECK(cudaMemsetAsync(d_touched, 0, (size_t)n_sites, st));
        m = 0;
    }
    void upload_bn() {
        CUDA_CHECK(cudaMemcpy(d_bn_s, h_bn_s.data(), C * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_bn_t, h_bn_t.data(), C * sizeof(float), cudaMemcpyHostToDevice));
    }
    size_t bytes() const {
        size_t b = (size_t)n_sites * C * sizeof(float);
        if (d_a) b += (size_t)n_sites * (C * sizeof(float) + 1 + sizeof(uint32_t));
        return b;
    }
    void free_all() {
        if (d_z) CUDA_CHECK(cudaFree(d_z));
        if (d_a) CUDA_CHECK(cudaFree(d_a));
        if (d_touched) CUDA_CHECK(cudaFree(d_touched));
        if (d_list) CUDA_CHECK(cudaFree(d_list));
        if (d_bn_s) CUDA_CHECK(cudaFree(d_bn_s));
        if (d_bn_t) CUDA_CHECK(cudaFree(d_bn_t));
        d_z = d_a = d_bn_s = d_bn_t = nullptr; d_touched = nullptr; d_list = nullptr;
    }
};

enum ScatterMode : int {
    SCATTER_NEW_GROUP = 0,
    SCATTER_SUBM = 1,
    SCATTER_HEAD = 2,
};

struct SparseConvLayer {
    std::string name;
    int K = 3, S = 1, P = 1;
    bool transposed = false;
    int Cin = 0, Cout = 0;
    SparseLevel* in = nullptr;
    SparseLevel* out = nullptr;
    int out_ch_off = 0;
    int mode = SCATTER_SUBM;
    ActGroup* out_group = nullptr;
    std::vector<float> h_W;
    float* d_W = nullptr;

    int taps() const { return K * K; }
    void upload() {
        if (!d_W) CUDA_CHECK(cudaMalloc(&d_W, h_W.size() * sizeof(float)));
        CUDA_CHECK(cudaMemcpy(d_W, h_W.data(), h_W.size() * sizeof(float), cudaMemcpyHostToDevice));
    }
    void free_all() { if (d_W) CUDA_CHECK(cudaFree(d_W)); d_W = nullptr; }
};

struct SparseConvContext {
    cudaStream_t stream = nullptr;
    cublasHandle_t cublas = nullptr;
    Compactor compactor;
    float* d_dA = nullptr;
    uint32_t* d_flags = nullptr;
    float* d_dY = nullptr;
    int max_rows = 0, chunk = 0, max_N = 0;
    size_t max_dA = 0;
    float delta_eps = 0.0f;

    void alloc(int max_rows_, size_t max_dA_elems, int chunk_, int max_N_) {
        max_rows = max_rows_; max_dA = max_dA_elems; chunk = chunk_; max_N = max_N_;
        CUDA_CHECK(cudaMalloc(&d_dA, max_dA * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_flags, (size_t)max_rows * sizeof(uint32_t)));
        CUDA_CHECK(cudaMalloc(&d_dY, (size_t)chunk * max_N * sizeof(float)));
        compactor.alloc(max_rows);
    }
    size_t bytes() const {
        return max_dA * sizeof(float) + (size_t)max_rows * sizeof(uint32_t) + (size_t)chunk * max_N * sizeof(float);
    }
    void free_all() {
        if (d_dA) CUDA_CHECK(cudaFree(d_dA));
        if (d_flags) CUDA_CHECK(cudaFree(d_flags));
        if (d_dY) CUDA_CHECK(cudaFree(d_dY));
        compactor.free_all();
        d_dA = nullptr; d_flags = nullptr; d_dY = nullptr;
    }
};

__global__ void update_activity(const uint32_t* __restrict__ list, int m, const int* __restrict__ cnt,
                                uint8_t* __restrict__ act, int* __restrict__ tog, int frame)
{
    int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= m) return;
    uint32_t s = list[r];
    uint8_t now_active = (cnt[s] > 0) ? 1 : 0;
    if (now_active != act[s]) { act[s] = now_active; tog[s] = frame; }
}

struct SliceAct {
    const uint8_t* act[3];
    const int* tog[3];
    int slice_C;
};

__global__ void finalize_gather(const uint32_t* __restrict__ list, int m, int C,
                                const float* __restrict__ z, float* __restrict__ a,
                                const float* __restrict__ bn_s, const float* __restrict__ bn_t, int identity,
                                SliceAct sa, int frame, float delta_eps,
                                float* __restrict__ dA, uint32_t* __restrict__ flags)
{
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (size_t)m * C) return;
    int r = (int)(idx / C), c = (int)(idx % C);
    uint32_t s = list[r];
    int k = c / sa.slice_C;
    bool active = sa.act[k][s] != 0;
    size_t o = (size_t)s * C + c;
    float an = 0.f;
    if (active) {
        float zn = z[o];
        an = identity ? zn : fmaxf(bn_s[c] * zn + bn_t[c], 0.f);
    }
    float d = an - a[o];
    if (fabsf(d) <= delta_eps && sa.tog[k][s] != frame) d = 0.f;
    else a[o] = an;
    dA[(size_t)r * C + c] = d;
    uint32_t f = (d != 0.f) ? FLAG_NONZERO : 0u;
    if (c == 0) {
        if (sa.tog[0][s] == frame) f |= FLAG_TOGGLED;
        if (sa.act[0][s]) f |= FLAG_ACTIVE;
    }
    if (f) atomicOr(&flags[r], f);
}

struct ConvGeom {
    int K, S, P, transposed;
    int in_ny;
    int out_nx, out_ny;
};

__global__ void conv_scatter_add(const float* __restrict__ dY, int rows,
                                 const uint32_t* __restrict__ list, const uint32_t* __restrict__ flags,
                                 ConvGeom g, int Cout, float* __restrict__ zout, int ld_out, int ch_off, int mode,
                                 uint8_t* __restrict__ touched, int* __restrict__ cnt_out,
                                 const uint8_t* __restrict__ act_out)
{
    const int T = g.K * g.K;
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (size_t)rows * T * Cout) return;
    int c = (int)(idx % Cout);
    size_t rt = idx / Cout;
    int t = (int)(rt % T);
    int r = (int)(rt / T);

    uint32_t f = flags[r];
    if (!(f & (FLAG_NONZERO | FLAG_TOGGLED))) return;

    uint32_t s = list[r];
    int ix = (int)(s / (uint32_t)g.in_ny), iy = (int)(s % (uint32_t)g.in_ny);
    int kx = t / g.K, ky = t % g.K;
    int ox, oy;
    if (!g.transposed) {
        int nx = ix - kx + g.P, ny = iy - ky + g.P;
        if (nx < 0 || ny < 0 || (nx % g.S) != 0 || (ny % g.S) != 0) return;
        ox = nx / g.S; oy = ny / g.S;
    } else {
        ox = ix * g.S + kx - g.P; oy = iy * g.S + ky - g.P;
        if (ox < 0 || oy < 0) return;
    }
    if (ox >= g.out_nx || oy >= g.out_ny) return;
    uint32_t o = (uint32_t)ox * (uint32_t)g.out_ny + (uint32_t)oy;

    if (f & FLAG_NONZERO)
        atomicAdd(&zout[(size_t)o * ld_out + ch_off + c], dY[rt * Cout + c]);

    if (c == 0) {
        if (mode == SCATTER_NEW_GROUP) {
            touched[o] = 1;
            if (f & FLAG_TOGGLED) atomicAdd(&cnt_out[o], (f & FLAG_ACTIVE) ? 1 : -1);
        } else if (mode == SCATTER_SUBM) {
            if (act_out[o] || (o == s && (f & FLAG_TOGGLED))) touched[o] = 1;
        }
    }
}

static void level_finalize(SparseConvContext& ctx, SparseLevel& L, int frame, bool compact = true)
{
    if (compact) L.m = ctx.compactor.compact(L.d_touched, L.n_sites, L.d_list, ctx.stream);
    if (L.m == 0) return;
    if (L.m > ctx.max_rows || (size_t)L.m * L.C > ctx.max_dA) { fprintf(stderr, "level %s too large\n", L.name.c_str()); exit(1); }
    const int TPB = 256;
    for (int k = 0; k < L.n_slices; ++k) {
        if (!L.owner[k]) continue;
        ActGroup* G = L.groups[k];
        update_activity<<<div_up(L.m, TPB), TPB, 0, ctx.stream>>>(L.d_list, L.m, G->d_cnt, G->d_act, G->d_tog, frame);
        KERNEL_CHECK("update_activity");
    }
    SliceAct sa;
    for (int k = 0; k < 3; ++k) {
        ActGroup* G = L.groups[k < L.n_slices ? k : 0];
        sa.act[k] = G->d_act;
        sa.tog[k] = G->d_tog;
    }
    sa.slice_C = L.C / L.n_slices;
    CUDA_CHECK(cudaMemsetAsync(ctx.d_flags, 0, (size_t)L.m * sizeof(uint32_t), ctx.stream));
    finalize_gather<<<div_up((long long)L.m * L.C, TPB), TPB, 0, ctx.stream>>>(
        L.d_list, L.m, L.C, L.d_z, L.d_a, L.d_bn_s, L.d_bn_t, L.identity ? 1 : 0, sa, frame, ctx.delta_eps, ctx.d_dA,
        ctx.d_flags);
    KERNEL_CHECK("finalize_gather");
}

static void gemm_rows(cublasHandle_t h, const float* dA, int rows, int Cin, const float* W, int N, float* dY)
{
    const float alpha = 1.0f, beta = 0.0f;
    CUBLAS_CHECK(cublasSgemm(h, CUBLAS_OP_T, CUBLAS_OP_N, N, rows, Cin, &alpha, W, Cin, dA, Cin, &beta, dY, N));
}

static void sparse_conv_forward(SparseConvContext& ctx, SparseConvLayer& Ly)
{
    SparseLevel& in = *Ly.in;
    SparseLevel& out = *Ly.out;
    if (in.m == 0) return;
    if (in.C != Ly.Cin) { fprintf(stderr, "%s: Cin mismatch\n", Ly.name.c_str()); exit(1); }
    const int T = Ly.taps();
    const int N = T * Ly.Cout;
    if (N > ctx.max_N) { fprintf(stderr, "%s: N too large\n", Ly.name.c_str()); exit(1); }

    ConvGeom g;
    g.K = Ly.K; g.S = Ly.S; g.P = Ly.P; g.transposed = Ly.transposed ? 1 : 0;
    g.in_ny = in.ny; g.out_nx = out.nx; g.out_ny = out.ny;

    int* cnt = (Ly.mode == SCATTER_NEW_GROUP) ? Ly.out_group->d_cnt : nullptr;
    const uint8_t* act = (Ly.mode == SCATTER_SUBM) ? Ly.out_group->d_act : nullptr;
    const int TPB = 256;
    for (int r0 = 0; r0 < in.m; r0 += ctx.chunk) {
        int rows = std::min(ctx.chunk, in.m - r0);
        gemm_rows(ctx.cublas, ctx.d_dA + (size_t)r0 * in.C, rows, in.C, Ly.d_W, N, ctx.d_dY);
        conv_scatter_add<<<div_up((long long)rows * N, TPB), TPB, 0, ctx.stream>>>(
            ctx.d_dY, rows, in.d_list + r0, ctx.d_flags + r0, g, Ly.Cout, out.d_z, out.C, Ly.out_ch_off, Ly.mode,
            out.d_touched, cnt, act);
        KERNEL_CHECK("conv_scatter_add");
    }
}
