# SSCATeR: 3D object detection every 10 ms on a LiDAR stream (baseline)

![Each 10 ms chunk recomputes only the pillars that changed, sends the change through the network with gather, GEMM and scatter-add, and runs the detection head on the GPU](docs/sscater_pipeline.png)

This is a GPU implementation of PointPillars for a LiDAR stream that arrives in **10 ms chunks**:

* A 100 ms window is kept as 10 slots of 10 ms.
* For every chunk, only the pillars that gained or lost points are recomputed.
* The changes are pushed through the network **incrementally** with **gather → cuBLAS GEMM → scatter-add** sparse convolutions.
* The full **SSD detection head** runs on the GPU, from the head convolution through decoding and top-K to rotated BEV NMS.

The design: receive queue, grid queue, bit-mask compaction, scatter-based sparse conv, subM convs and deconv merge.

## SSCATeR repositories

| repository | what it is |
|---|---|
| **SSCATeR-PointPillars-baseline** (this repository) | the complete streaming pipeline: receive and grid queues, incremental scatter-based sparse convolution (gather → cuBLAS GEMM → scatter-add), SSD detection head on the GPU |
| [SSCATeR-PointPillars-optimized](https://github.com/Manduhu-ai/SSCATeR-PointPillars-optimized) | the same network and results, 2.4× faster in FP32 and 4.3× faster with FP16 Tensor Cores (3.06 / 1.74 ms per 10 ms chunk on an RTX 3080 Ti Laptop GPU) |
| [SSCATeR-PointPillars-KITTI](https://github.com/Manduhu-ai/SSCATeR-PointPillars-KITTI) | OpenPCDet's trained KITTI PointPillars (Car, Pedestrian, Cyclist) on KITTI sweeps: the same boxes as OpenPCDet's network, the busiest 10 ms chunk in 3.6 ms with FP16 |

## Paper

This work is related to the paper:

A. Dow, M. Manduhu, M. Santos, B. Bartlett, G. Dooly and J. Riordan, "SSCATeR: Sparse Scatter-Based Convolution Algorithm with Temporal Data Recycling for Real-Time 3D Object Detection in LiDAR Point Clouds," *IEEE Sensors Journal*, vol. 26, no. 6, pp. 7853–7874, Mar. 2026.
[doi:10.1109/JSEN.2026.3658228](https://doi.org/10.1109/JSEN.2026.3658228) · [arXiv:2512.08557](https://arxiv.org/abs/2512.08557)

## Build

```
# Linux
nvcc -O3 -std=c++17 -arch=native -o cuda_pp cuda_pp.cu -lcublas        # CUDA >= 11.6 for -arch=native
#   (older CUDA: -arch=sm_75 / sm_86 / sm_89 ... for your GPU)

# Windows (MSVC as the host compiler)
nvcc -O3 -std=c++17 -arch=native -o cuda_pp cuda_pp.cu -lcublas -ccbin "C:\Program Files\Microsoft Visual Studio\2022\Enterprise\VC\Tools\MSVC\14.36.32532\bin\Hostx64\x64"

# or CMake (3.18+)
cmake -B build -DCMAKE_BUILD_TYPE=Release && cmake --build build --config Release
```

Only one translation unit is involved: `cuda_pp.cu` includes all the `.cuh` files.

## Run

```
./cuda_pp                          # synthetic scanning LiDAR, 200 chunks, prints a status line every 10 chunks
./cuda_pp --kitti 000000.bin 000001.bin ...    # KITTI sweeps, each split into 10 azimuth chunks of 36 deg
./cuda_pp --weights my_weights/    # trained weights (see "Weights")
./cuda_pp --debug                  # sync + error check after every kernel (slow, for debugging)
./cuda_pp --help
```

The output ends with the average GPU time per stage and per chunk (the budget is 10 ms).

## Check the GPU results against a dense reference (recommended first test)

```
./cuda_pp --small --frames 40 --dump dump_dir
python3 tools/check_reference.py dump_dir          # needs numpy (shapely optional)
```

`check_reference.py` takes the dumped chunks and rebuilds the 100 ms window. It then recomputes the whole network **from scratch** with dense NumPy convolutions (no incremental update, no scatter). Next it compares every feature map, the head output and the final NMS boxes with what the GPU computed incrementally. Finally it prints `RESULT: PASS` or the first mismatching map and position.

### Testing without a GPU

`tools/cpu_emulator/` runs the same kernels on a CPU (Linux, small configurations only). It emulates `__syncthreads`, warp ballot and shuffle, atomics and SGEMM, and fills newly allocated memory with NaN so that missing initialisation shows up. `sh tools/cpu_emulator/run_tests.sh` checks these configurations against the reference (worst relative error about 1e-6):

* default (40 chunks, including a full refresh)
* 150 chunks without refresh
* top-K overflow
* per-class NMS
* OpenPCDet-style deconvs (`--deconv-kernel 1 2 4 --deconv-pad 0 0 0`)
* TF "same" padding (`--conv-pad 0 --deconv-pad 0 0 0`)
* 21 anchors / 1 class
* another seed with a lower score threshold

The rotated IoU agrees with shapely to within 6e-6 over 20,000 random and degenerate box pairs.

On a real GPU, float atomics are summed in a non-deterministic order, so expect differences around 1e-6. If a pillar receives more than 20 points in one 10 ms chunk, the GPU keeps an arbitrary 20. The checker reports such cases.

## Pipeline (per 10 ms chunk)

| step | file | what |
|---|---|---|
| 1 | `grid_queue.cuh`, `recv_queue.cuh` | Expire the chunk that leaves the window (`slot_cnt = 0`), copy the new chunk into the recv ring, append its points to their pillars and mark changed pillars |
| 2 | `scan.cuh` | Compaction: byte mask → 32-bit ballot words → single-block prefix sum → ordered list of changed sites |
| 3 | `pillar_feature_net.cuh` | PFN for the changed pillars: 9-d features → linear → BN → ReLU → max, written straight into the pseudo image (the scatter) |
| 4 | `sparse_conv.cuh` | Backbone. Block 1 is a stride-2 conv plus 3 subM; blocks 2 and 3 are a stride-2 conv plus 5 subM each. Three deconvs (strides 1/2/4) write into one 192-channel concat |
| 5 | `sparse_conv.cuh` | Head: one 1×1 conv with `A*(9+NC)` outputs (occ, loc, size, angle, heading, clf), using the same incremental scatter |
| 6 | `detection_head.cuh`, `nms.cuh` | Decode, then select the top-K without a full sort (score histogram), then sort and run rotated-BEV NMS (64×64 bitmask tiles, then a one-warp greedy pass) |

### How the incremental sparse conv works (`sparse_conv.cuh`)

Every level stores `z` (the linear conv output, which is what the scatter-adds accumulate into) and `a` (the activation last sent to the next layer). Both are NHWC (`[site][C]`).

For every changed site:

```
a_new = active ? ReLU(bn_s*z + bn_t) : 0 ;   d = a_new - a_old ;   a_old = a_new      (finalize_gather)
dY    = d · W                     (cuBLAS, rows = changed sites)
z_out[target(site, tap)] += dY    (conv_scatter_add, atomicAdd) ; target marked "changed"
```

Because convolution is linear, `z` stays exact without recomputing the unchanged sites. Activity follows spconv semantics:

* A stride-2 conv or deconv output is active if at least one input in its receptive field is active. This is tracked with counts that are updated when an input switches on or off.
* A subM output has the same active set as its input.
* Inactive sites are exactly 0.

## Weights (`weights.cuh`)

Without `--weights`, the network uses deterministic random weights. They are identical on Windows and Linux, which is good for timing and for the reference check.

`--weights DIR` loads raw little-endian float32 files in **PyTorch layout**:

| file | shape |
|---|---|
| `pfn.weight.bin` | `[C][9]` (`nn.Linear(9, C, bias=False)`) |
| `pfn.bn_scale.bin`, `pfn.bn_shift.bin` | `[C]` folded BN: `s = γ/√(var+ε)`, `t = β − mean·s` |
| `block{1,2,3}.conv0.weight.bin`, `block{b}.subm{i}.weight.bin` | `[Cout][Cin][3][3]` (`nn.Conv2d`) |
| `deconv{1,2,3}.weight.bin` | `[Cin][Cout][K][K]` (`nn.ConvTranspose2d`) |
| `<layer>.bn_scale.bin`, `<layer>.bn_shift.bin` | `[Cout]` folded BN (add `s·bias` to the shift if the conv has a bias) |
| `head.weight.bin`, `head.bias.bin` | `[A*(9+NC)][3C][1][1]`, `[A*(9+NC)]`: occ, loc, size, angle, heading, clf concatenated in this order |
| `anchors.bin` | `[A][5]`: length, width, height, z_center, yaw |

Two conventions to check against your training code:

* **Grid orientation.** The BEV grid here is x-major (`site = ix*ny + iy`, as in the Keras PointPillars implementation). If you trained on a `[C][y][x]` tensor (OpenPCDet and most PyTorch code), add `--kernel-yx`.
* **Padding.** Use `i = S·o + k − P` for convs and `o = S·i + k − P` for deconvs. With PyTorch `padding=1`, P = 1 (the default). With TensorFlow `"same"` on a stride-2 layer, P = 0 (`--conv-pad 0`). For OpenPCDet-style up-sampling, use `--deconv-kernel 1 2 4 --deconv-pad 0 0 0`.

**Decoding** follows the Keras PointPillars convention for its occ / loc / size / angle / heading / clf heads:

* `x = loc·diag + x_a`, `z = loc·h_a + z_a`, `l = exp(size)·l_a`
* `yaw = yaw_a − asin(angle)` (`angle_sign`)
* anchor centre at `(ix + 0.5)·2·voxel + min` (`anchor_center_offset`)

The default anchor table has 21 entries: 7 sizes × 3 yaws. This is a placeholder, so pass your own with `anchors.bin`.

## Performance notes

**Memory.** The default configuration uses about 1.4 GB of device memory. 785 MB of that is the grid queue (504 × 504 pillars × 10 slots × 20 points). Lower `points_per_slot` in `params.cuh` if that is too much.

**Why deep levels change a lot.** Changes spread through the receptive field. One chunk changes a wedge of pillars, but block 3 (1/8 resolution with five subM layers), after up-sampling, touches a large part of the concat map. The high-resolution block-1 layers are where the incremental update saves the most.

**`--delta-eps E` (default 0, exact).** Activation changes with `|d| ≤ E` are held back. The residual is kept and sent once it grows, so the error stays bounded and does not drift. On the `--small` test scene, E = 0.05 cut the number of changed concat sites by about 45%, and the top boxes moved by a median of 5 mm.

**`--refresh N` (default 1000).** A full recompute every N chunks, which flushes float rounding drift. Over 150 chunks without a refresh, the drift was 3e-6.

**Keep cuBLAS in FP32.** Do not enable TF32 (`NVIDIA_TF32_OVERRIDE` or `CUBLAS_TF32_TENSOR_OP_MATH`): its rounding error accumulates in the incremental sums.

**Host syncs.** There are about 20 small host syncs per chunk, because cuBLAS needs the row counts on the host. With `--debug` off, they cost about 10–20 µs each.

## Files

| file | contents |
|---|---|
| `cuda_pp.cu` | pipeline and `main` (command line, timing, dumps) |
| `params.cuh` | configuration, error checking, shared helpers |
| `recv_queue.cuh`, `grid_queue.cuh` | the 100 ms window: receive ring and per-pillar point slots |
| `scan.cuh` | mask → ordered list of changed sites (ballot, prefix sum) |
| `pillar_feature_net.cuh` | pillar feature net and scatter to the pseudo image |
| `sparse_conv.cuh` | incremental gather → GEMM → scatter-add sparse convolution |
| `detection_head.cuh`, `nms.cuh` | SSD decode, top-K, rotated BEV NMS |
| `weights.cuh` | weight initialisation and loading |
| `lidar_input.cuh` | synthetic scanning LiDAR and KITTI input |
| `tools/check_reference.py` | dense NumPy reference |
| `tools/cpu_emulator/` | CPU emulation for testing without a GPU |
| `docs/sscater_pipeline.png` | the diagram at the top |
| `LICENSE`, `CITATION.cff` | Apache License 2.0; citation data for GitHub's "Cite this repository" |

## Citation

If you use this code, please cite:

```bibtex
@article{dow2026sscater,
  title   = {{SSCATeR}: Sparse Scatter-Based Convolution Algorithm with Temporal Data Recycling for Real-Time {3D} Object Detection in {LiDAR} Point Clouds},
  author  = {Dow, Alexander and Manduhu, Manduhu and Santos, Matheus and Bartlett, Ben and Dooly, Gerard and Riordan, James},
  journal = {IEEE Sensors Journal},
  volume  = {26},
  number  = {6},
  pages   = {7853--7874},
  year    = {2026},
  doi     = {10.1109/JSEN.2026.3658228}
}
```

## License

Copyright 2026 Manduhu. The code is licensed under the [Apache License 2.0](LICENSE).
