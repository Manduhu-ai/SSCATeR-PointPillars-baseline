#pragma once
#include "params.cuh"
#include <cerrno>
#ifdef _WIN32
#include <direct.h>
#else
#include <sys/stat.h>
#include <sys/types.h>
#endif

static bool make_directories(const std::string& path)
{
    for (size_t i = 1; i <= path.size(); ++i) {
        if (i < path.size() && path[i] != '/' && path[i] != '\\') continue;
        std::string part = path.substr(0, i);
#ifdef _WIN32
        if (part.size() == 2 && part[1] == ':') continue;
        int r = _mkdir(part.c_str());
#else
        int r = mkdir(part.c_str(), 0755);
#endif
        if (r != 0 && errno != EEXIST) return false;
    }
    return true;
}

static bool read_floats(const std::string& path, std::vector<float>& out, size_t expected)
{
    FILE* f = fopen(path.c_str(), "rb");
    if (!f) return false;
    out.resize(expected);
    size_t got = fread(out.data(), sizeof(float), expected, f);
    fclose(f);
    if (got != expected) {
        fprintf(stderr, "weights: %s has %zu floats, expected %zu\n", path.c_str(), got, expected);
        exit(1);
    }
    return true;
}

static bool write_floats(const std::string& path, const float* data, size_t n)
{
    FILE* f = fopen(path.c_str(), "wb");
    if (!f) {
        fprintf(stderr, "cannot write %s (is the folder writable?)\n", path.c_str());
        exit(EXIT_FAILURE);
    }
    size_t written = fwrite(data, sizeof(float), n, f);
    fclose(f);
    if (written != n) {
        fprintf(stderr, "short write to %s (disk full?)\n", path.c_str());
        exit(EXIT_FAILURE);
    }
    return true;
}

static std::vector<float> conv_weight_from_pytorch(const std::vector<float>& w, int Cout, int Cin, int K,
                                                   bool kernel_yx = false)
{
    std::vector<float> o((size_t)K * K * Cout * Cin);
    for (int f = 0; f < Cout; ++f)
        for (int c = 0; c < Cin; ++c)
            for (int k0 = 0; k0 < K; ++k0)
                for (int k1 = 0; k1 < K; ++k1) {
                    int t = kernel_yx ? (k1 * K + k0) : (k0 * K + k1);
                    o[((size_t)t * Cout + f) * Cin + c] = w[(((size_t)f * Cin + c) * K + k0) * K + k1];
                }
    return o;
}

static std::vector<float> deconv_weight_from_pytorch(const std::vector<float>& w, int Cin, int Cout, int K,
                                                     bool kernel_yx = false)
{
    std::vector<float> o((size_t)K * K * Cout * Cin);
    for (int c = 0; c < Cin; ++c)
        for (int f = 0; f < Cout; ++f)
            for (int k0 = 0; k0 < K; ++k0)
                for (int k1 = 0; k1 < K; ++k1) {
                    int t = kernel_yx ? (k1 * K + k0) : (k0 * K + k1);
                    o[((size_t)t * Cout + f) * Cin + c] = w[(((size_t)c * Cout + f) * K + k0) * K + k1];
                }
    return o;
}

struct WeightSource {
    std::string dir;
    Rng rng;
    bool kernel_yx = false;
    explicit WeightSource(const std::string& d, uint32_t seed, bool yx = false) : dir(d), rng(seed), kernel_yx(yx) {}

    bool load(const std::string& name, std::vector<float>& v, size_t n) {
        if (dir.empty()) return false;
        if (read_floats(dir + "/" + name, v, n)) return true;
        fprintf(stderr, "weights: %s/%s not found -> random init\n", dir.c_str(), name.c_str());
        return false;
    }
    void normal(std::vector<float>& v, size_t n, float std_) {
        v.resize(n);
        for (auto& x : v) x = std_ * rng.normal();
    }
    void uniform(std::vector<float>& v, size_t n, float a, float b) {
        v.resize(n);
        for (auto& x : v) x = rng.uniform(a, b);
    }
    void bn(const std::string& name, std::vector<float>& s, std::vector<float>& t, int C) {
        if (!load(name + ".bn_scale.bin", s, C)) uniform(s, C, 0.8f, 1.2f);
        if (!load(name + ".bn_shift.bin", t, C)) uniform(t, C, -0.1f, 0.1f);
    }
};

static std::vector<float> default_anchors(int A)
{
    const float sizes[7][4] = {
        {3.9f, 1.6f, 1.56f, -1.0f},
        {0.8f, 0.6f, 1.73f, -0.6f},
        {1.76f, 0.6f, 1.73f, -0.6f},
        {5.0f, 2.0f, 2.2f, -0.8f},
        {10.0f, 2.6f, 3.4f, -0.3f},
        {12.0f, 2.9f, 3.2f, -0.4f},
        {2.5f, 1.4f, 1.4f, -1.0f},
    };
    const float yaws[3] = {0.0f, PP_PI / 3.0f, 2.0f * PP_PI / 3.0f};
    std::vector<float> a((size_t)A * 5);
    for (int i = 0; i < A; ++i) {
        const float* s = sizes[(i / 3) % 7];
        a[i * 5 + 0] = s[0]; a[i * 5 + 1] = s[1]; a[i * 5 + 2] = s[2]; a[i * 5 + 3] = s[3];
        a[i * 5 + 4] = yaws[i % 3];
    }
    return a;
}
