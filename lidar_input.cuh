#pragma once
#include "params.cuh"

struct SimObject { float x, y, vx, vy, l, w, h, yaw, z0; };

struct SyntheticLidar {
    PPConfig cfg;
    Rng rng;
    std::vector<SimObject> objs;
    int ground_per_chunk, points_per_object, clutter_per_chunk;

    SyntheticLidar(const PPConfig& c, int n_objects, int ground, int per_obj, int clutter)
        : cfg(c), rng(c.seed * 7919u + 17u), ground_per_chunk(ground), points_per_object(per_obj),
          clutter_per_chunk(clutter) {
        for (int i = 0; i < n_objects; ++i) objs.push_back(random_object());
    }

    SimObject random_object() {
        SimObject o;
        bool ped = rng.uniform() < 0.3f;
        o.l = ped ? 0.8f : rng.uniform(3.5f, 4.8f);
        o.w = ped ? 0.6f : rng.uniform(1.5f, 1.9f);
        o.h = ped ? 1.75f : rng.uniform(1.4f, 1.7f);
        o.x = rng.uniform(cfg.min_x + 0.1f * (cfg.max_x - cfg.min_x), cfg.max_x - 1.0f);
        o.y = rng.uniform(cfg.min_y + 1.0f, cfg.max_y - 1.0f);
        o.yaw = rng.uniform(-PP_PI, PP_PI);
        float speed = ped ? rng.uniform(0.5f, 1.5f) : rng.uniform(0.0f, 15.0f);
        o.vx = speed * std::cos(o.yaw); o.vy = speed * std::sin(o.yaw);
        o.z0 = -1.73f;
        return o;
    }

    void make_chunk(int frame, std::vector<float4>& pts) {
        pts.clear();
        const float dt = 0.01f;
        for (auto& o : objs) {
            o.x += o.vx * dt; o.y += o.vy * dt;
            if (o.x < cfg.min_x || o.x > cfg.max_x || o.y < cfg.min_y || o.y > cfg.max_y) o = random_object();
        }
        int k = frame % 10;
        float a0 = (-90.0f + 18.0f * k) * PP_PI / 180.0f, a1 = a0 + 18.0f * PP_PI / 180.0f;
        float rmax = std::sqrt(cfg.max_x * cfg.max_x + std::max(cfg.max_y * cfg.max_y, cfg.min_y * cfg.min_y));
        auto in_sector = [&](float x, float y) { float a = std::atan2(y, x); return a >= a0 && a < a1; };

        for (int i = 0; i < ground_per_chunk; ++i) {
            float r = 1.0f + rmax * rng.uniform() * rng.uniform();
            float a = rng.uniform(a0, a1);
            pts.push_back(make_float4(r * std::cos(a), r * std::sin(a), -1.73f + 0.03f * rng.normal(), rng.uniform(0.f, 0.3f)));
        }
        for (const auto& o : objs) {
            if (!in_sector(o.x, o.y)) continue;
            float c = std::cos(o.yaw), s = std::sin(o.yaw);
            for (int i = 0; i < points_per_object; ++i) {
                float u = rng.uniform(-0.5f, 0.5f), side = rng.uniform();
                float lx, ly;
                if (side < 0.5f) { lx = u * o.l; ly = (rng.uniform() < 0.5f ? -0.5f : 0.5f) * o.w; }
                else             { lx = (rng.uniform() < 0.5f ? -0.5f : 0.5f) * o.l; ly = u * o.w; }
                float z = o.z0 + rng.uniform() * o.h;
                pts.push_back(make_float4(o.x + lx * c - ly * s, o.y + lx * s + ly * c, z, rng.uniform(0.2f, 0.9f)));
            }
        }
        for (int i = 0; i < clutter_per_chunk; ++i) {
            float r = rng.uniform(1.0f, rmax * 1.1f);
            float a = rng.uniform(a0, a1);
            pts.push_back(make_float4(r * std::cos(a), r * std::sin(a), rng.uniform(-2.0f, 2.5f), rng.uniform()));
        }
    }
};

struct KittiChunker {
    std::vector<std::string> files;
    size_t next_file = 0;
    std::vector<std::vector<float4>> chunks;
    int next_chunk = 10;

    bool load_next() {
        if (next_file >= files.size()) return false;
        const std::string& fn = files[next_file++];
        FILE* f = fopen(fn.c_str(), "rb");
        if (!f) { fprintf(stderr, "cannot open %s\n", fn.c_str()); return false; }
        std::vector<float4> all;
        float4 p;
        while (fread(&p, sizeof(float), 4, f) == 4) all.push_back(p);
        fclose(f);
        chunks.assign(10, std::vector<float4>());
        for (const auto& q : all) {
            float a = std::atan2(q.y, q.x);
            int k = (int)((a + PP_PI) / (2.0f * PP_PI) * 10.0f);
            k = std::min(std::max(k, 0), 9);
            chunks[k].push_back(q);
        }
        next_chunk = 0;
        return true;
    }
    bool make_chunk(std::vector<float4>& pts) {
        if (next_chunk >= 10 && !load_next()) return false;
        pts = chunks[next_chunk++];
        return true;
    }
};
