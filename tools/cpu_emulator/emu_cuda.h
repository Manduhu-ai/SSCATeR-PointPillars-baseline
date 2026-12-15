#pragma once
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <cmath>
#include <vector>
#include <functional>
#include <algorithm>
#include <chrono>
#include <ucontext.h>

#define __global__
#define __device__
#define __host__
#define __forceinline__ inline
#define __constant__
#define __shared__ static
#define __restrict__ __restrict
#define __launch_bounds__(...)

struct dim3 {
    unsigned x, y, z;
    dim3(unsigned a = 1, unsigned b = 1, unsigned c = 1) : x(a), y(b), z(c) {}
};
struct emu_uint3 { unsigned x, y, z; };

inline emu_uint3 threadIdx, blockIdx;
inline dim3 blockDim, gridDim;

struct alignas(16) float4 { float x, y, z, w; };
struct alignas(8) float2 { float x, y; };
inline float4 make_float4(float x, float y, float z, float w) { return float4{x, y, z, w}; }
inline float2 make_float2(float x, float y) { return float2{x, y}; }

inline int min(int a, int b) { return a < b ? a : b; }
inline int max(int a, int b) { return a > b ? a : b; }
inline unsigned min(unsigned a, unsigned b) { return a < b ? a : b; }
inline unsigned max(unsigned a, unsigned b) { return a > b ? a : b; }
inline long long min(long long a, long long b) { return a < b ? a : b; }
inline long long max(long long a, long long b) { return a > b ? a : b; }

namespace emu {
struct Fiber { ucontext_t ctx; bool done = false; unsigned tid = 0; };
inline ucontext_t g_sched;
inline std::vector<Fiber> g_fibers;
inline std::vector<std::vector<char>> g_stacks;
inline int g_cur = -1;
inline bool g_in_fiber_mode = false;
inline const std::function<void()>* g_body = nullptr;
inline std::vector<uint64_t> g_xchg;
constexpr size_t STACK = 256 * 1024;

inline unsigned linear_tid() { return threadIdx.x + blockDim.x * (threadIdx.y + blockDim.y * threadIdx.z); }
inline void set_tid(unsigned t) {
    threadIdx.x = t % blockDim.x;
    threadIdx.y = (t / blockDim.x) % blockDim.y;
    threadIdx.z = t / (blockDim.x * blockDim.y);
}

inline void fiber_entry() {
    (*g_body)();
    g_fibers[g_cur].done = true;
    swapcontext(&g_fibers[g_cur].ctx, &g_sched);
}

inline void barrier() {
    if (!g_in_fiber_mode) {
        fprintf(stderr, "emu: barrier in a kernel launched without fibre mode (convert.py detection)\n");
        abort();
    }
    swapcontext(&g_fibers[g_cur].ctx, &g_sched);
}

inline void run_block_fibers(unsigned nthreads, const std::function<void()>& body) {
    g_body = &body;
    if (g_fibers.size() < nthreads) { g_fibers.resize(nthreads); }
    if (g_stacks.size() < nthreads) { g_stacks.resize(nthreads); }
    for (unsigned t = 0; t < nthreads; ++t) {
        if (g_stacks[t].empty()) g_stacks[t].resize(STACK);
        Fiber& f = g_fibers[t];
        f.done = false; f.tid = t;
        getcontext(&f.ctx);
        f.ctx.uc_stack.ss_sp = g_stacks[t].data();
        f.ctx.uc_stack.ss_size = STACK;
        f.ctx.uc_link = nullptr;
        makecontext(&f.ctx, (void (*)())fiber_entry, 0);
    }
    g_xchg.assign(nthreads, 0);
    g_in_fiber_mode = true;
    bool any_alive = true;
    while (any_alive) {
        any_alive = false;
        for (unsigned t = 0; t < nthreads; ++t) {
            if (g_fibers[t].done) continue;
            g_cur = (int)t;
            set_tid(t);
            swapcontext(&g_sched, &g_fibers[t].ctx);
            if (!g_fibers[t].done) any_alive = true;
        }
    }
    g_in_fiber_mode = false;
    g_cur = -1;
}

inline long long g_launches = 0;

inline void launch(bool needs_sync, dim3 grid, dim3 block, const std::function<void()>& body) {
    ++g_launches;
    if (grid.x == 0 || grid.y == 0 || grid.z == 0 || grid.y > 65535 || grid.z > 65535 || block.x == 0 ||
        block.x * block.y * block.z > 1024) {
        fprintf(stderr, "emu: invalid launch configuration grid(%u,%u,%u) block(%u,%u,%u)\n", grid.x, grid.y,
                grid.z, block.x, block.y, block.z);
        abort();
    }
    gridDim = grid;
    blockDim = block;
    unsigned nthreads = block.x * block.y * block.z;
    for (unsigned bz = 0; bz < grid.z; ++bz)
        for (unsigned by = 0; by < grid.y; ++by)
            for (unsigned bx = 0; bx < grid.x; ++bx) {
                blockIdx.x = bx; blockIdx.y = by; blockIdx.z = bz;
                if (needs_sync) run_block_fibers(nthreads, body);
                else
                    for (unsigned t = 0; t < nthreads; ++t) { set_tid(t); body(); }
            }
}
inline void launch(bool s, int g, int b, const std::function<void()>& body) { launch(s, dim3(g), dim3(b), body); }
inline void launch(bool s, dim3 g, int b, const std::function<void()>& body) { launch(s, g, dim3(b), body); }
inline void launch(bool s, int g, dim3 b, const std::function<void()>& body) { launch(s, dim3(g), b, body); }
inline void launch(bool s, unsigned g, unsigned b, const std::function<void()>& body) { launch(s, dim3(g), dim3(b), body); }
inline void launch(bool s, long long g, int b, const std::function<void()>& body) { launch(s, dim3((unsigned)g), dim3(b), body); }
}

inline void __syncthreads() { emu::barrier(); }

inline unsigned __ballot_sync(unsigned, int pred) {
    unsigned t = emu::linear_tid();
    emu::g_xchg[t] = pred ? 1 : 0;
    __syncthreads();
    unsigned w = t / 32, r = 0, n = blockDim.x * blockDim.y * blockDim.z;
    for (unsigned l = 0; l < 32; ++l) {
        unsigned i = w * 32 + l;
        if (i < n && emu::g_xchg[i]) r |= 1u << l;
    }
    __syncthreads();
    return r;
}
template <class T>
inline T emu_shfl(T v, int src) {
    static_assert(sizeof(T) <= 8, "shfl");
    unsigned t = emu::linear_tid();
    uint64_t bits = 0;
    memcpy(&bits, &v, sizeof(T));
    emu::g_xchg[t] = bits;
    __syncthreads();
    unsigned w = t / 32;
    uint64_t got = emu::g_xchg[w * 32 + (unsigned)(src & 31)];
    __syncthreads();
    T out;
    memcpy(&out, &got, sizeof(T));
    return out;
}
inline int __shfl_sync(unsigned, int v, int src) { return emu_shfl(v, src); }
inline unsigned __shfl_sync(unsigned, unsigned v, int src) { return emu_shfl(v, src); }
inline float __shfl_sync(unsigned, float v, int src) { return emu_shfl(v, src); }
inline unsigned long long __shfl_sync(unsigned, unsigned long long v, int src) { return emu_shfl(v, src); }

inline int __popc(unsigned x) { return __builtin_popcount(x); }
inline int __popcll(unsigned long long x) { return __builtin_popcountll(x); }
inline int __ffs(int x) { return __builtin_ffs(x); }

inline int atomicAdd(int* p, int v) { int o = *p; *p = o + v; return o; }
inline unsigned atomicAdd(unsigned* p, unsigned v) { unsigned o = *p; *p = o + v; return o; }
inline float atomicAdd(float* p, float v) { float o = *p; *p = o + v; return o; }
inline unsigned atomicOr(unsigned* p, unsigned v) { unsigned o = *p; *p = o | v; return o; }
inline int atomicMin(int* p, int v) { int o = *p; *p = std::min(o, v); return o; }
inline int atomicMax(int* p, int v) { int o = *p; *p = std::max(o, v); return o; }
inline int atomicExch(int* p, int v) { int o = *p; *p = v; return o; }

typedef int cudaError_t;
constexpr cudaError_t cudaSuccess = 0;
typedef void* cudaStream_t;
struct emu_event { std::chrono::high_resolution_clock::time_point t; };
typedef emu_event* cudaEvent_t;
enum cudaMemcpyKind { cudaMemcpyHostToHost, cudaMemcpyHostToDevice, cudaMemcpyDeviceToHost, cudaMemcpyDeviceToDevice, cudaMemcpyDefault };
struct cudaDeviceProp { char name[256]; int major, minor; size_t totalGlobalMem; };

inline const char* cudaGetErrorString(cudaError_t) { return "emu error"; }
inline cudaError_t cudaGetLastError() { return cudaSuccess; }
inline cudaError_t cudaDeviceSynchronize() { return cudaSuccess; }
inline cudaError_t cudaGetDeviceProperties(cudaDeviceProp* p, int) {
    strcpy(p->name, "CPU emulator"); p->major = 0; p->minor = 0; p->totalGlobalMem = 0; return cudaSuccess;
}
inline size_t g_emu_bytes = 0;
template <class T> inline cudaError_t cudaMalloc(T** p, size_t n) {
    void* m = malloc(n ? n : 1);
    if (!m) return 2;
    memset(m, 0xff, n);
    g_emu_bytes += n;
    *p = (T*)m;
    return cudaSuccess;
}
template <class T> inline cudaError_t cudaMallocHost(T** p, size_t n) { return cudaMalloc(p, n); }
inline cudaError_t cudaFree(void* p) { free(p); return cudaSuccess; }
inline cudaError_t cudaFreeHost(void* p) { free(p); return cudaSuccess; }
inline cudaError_t cudaMemcpy(void* d, const void* s, size_t n, cudaMemcpyKind) { memmove(d, s, n); return cudaSuccess; }
inline cudaError_t cudaMemcpyAsync(void* d, const void* s, size_t n, cudaMemcpyKind, cudaStream_t = 0) { memmove(d, s, n); return cudaSuccess; }
inline cudaError_t cudaMemset(void* d, int v, size_t n) { memset(d, v, n); return cudaSuccess; }
inline cudaError_t cudaMemsetAsync(void* d, int v, size_t n, cudaStream_t = 0) { memset(d, v, n); return cudaSuccess; }
inline cudaError_t cudaStreamCreate(cudaStream_t* s) { *s = (void*)1; return cudaSuccess; }
inline cudaError_t cudaStreamDestroy(cudaStream_t) { return cudaSuccess; }
inline cudaError_t cudaStreamSynchronize(cudaStream_t) { return cudaSuccess; }
inline cudaError_t cudaEventCreate(cudaEvent_t* e) { *e = new emu_event(); return cudaSuccess; }
inline cudaError_t cudaEventDestroy(cudaEvent_t e) { delete e; return cudaSuccess; }
inline cudaError_t cudaEventRecord(cudaEvent_t e, cudaStream_t = 0) { e->t = std::chrono::high_resolution_clock::now(); return cudaSuccess; }
inline cudaError_t cudaEventSynchronize(cudaEvent_t) { return cudaSuccess; }
inline cudaError_t cudaEventElapsedTime(float* ms, cudaEvent_t a, cudaEvent_t b) {
    *ms = (float)std::chrono::duration<double, std::milli>(b->t - a->t).count(); return cudaSuccess;
}

typedef int cublasStatus_t;
constexpr cublasStatus_t CUBLAS_STATUS_SUCCESS = 0;
typedef void* cublasHandle_t;
enum cublasOperation_t { CUBLAS_OP_N = 0, CUBLAS_OP_T = 1 };
inline cublasStatus_t cublasCreate(cublasHandle_t* h) { *h = (void*)1; return 0; }
inline cublasStatus_t cublasDestroy(cublasHandle_t) { return 0; }
inline cublasStatus_t cublasSetStream(cublasHandle_t, cudaStream_t) { return 0; }
inline cublasStatus_t cublasSgemm(cublasHandle_t, cublasOperation_t ta, cublasOperation_t tb, int m, int n, int k,
                                  const float* alpha, const float* A, int lda, const float* B, int ldb,
                                  const float* beta, float* C, int ldc) {
    for (int j = 0; j < n; ++j)
        for (int i = 0; i < m; ++i) {
            double acc = 0.0;
            for (int p = 0; p < k; ++p) {
                float a = (ta == CUBLAS_OP_N) ? A[i + (size_t)p * lda] : A[p + (size_t)i * lda];
                float b = (tb == CUBLAS_OP_N) ? B[p + (size_t)j * ldb] : B[j + (size_t)p * ldb];
                acc += (double)a * (double)b;
            }
            float& c = C[i + (size_t)j * ldc];
            c = (float)(*alpha * acc + ((*beta != 0.f) ? *beta * c : 0.f));
        }
    return 0;
}
