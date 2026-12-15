# CUDA streaming sparse PointPillars (scatter-based sparse convolution)

This is a GPU implementation of PointPillars for a LiDAR stream that arrives in **10 ms chunks**:

* A 100 ms window is kept as 10 slots of 10 ms.
* For every chunk, only the pillars that gained or lost points are recomputed.
* The changes are pushed through the network **incrementally** with **gather → cuBLAS GEMM → scatter-add** sparse convolutions.
* The full **SSD detection head** runs on the GPU, from the head convolution through decoding and top-K to rotated BEV NMS.

This is the corrected and completed version of `Manduhu-ai/cuda_pointpillars`. The design is unchanged: receive queue, grid queue, bit-mask compaction, scatter-based sparse conv, subM convs and deconv merge. The bugs that stopped it from working are listed below.

## Build

```
# Linux
nvcc -O3 -std=c++17 -arch=native -o cuda_pp cuda_pp.cu -lcublas        # CUDA >= 11.6 for -arch=native
#   (older CUDA: -arch=sm_75 / sm_86 / sm_89 ... for your GPU)

# Windows (as in tips_for_coding.docx)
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

I developed this without a GPU, so I validated it as follows:

* **Compile check.** The CUDA code compiles warning-free with clang's CUDA front end and the real `ptxas` (sm_80, no register spills). The host code links against cudart and cuBLAS 12.9.
* **CPU emulation.** The kernels were executed in a CPU emulation of CUDA (`tools/cpu_emulator/`). That emulation runs fibres for `__syncthreads` and covers ballot/shuffle, atomics and a reference SGEMM. `cudaMalloc` fills memory with NaN there, so any missing initialisation shows up.
* **Test configurations.** These all pass, with a worst relative error of about 1e-6:
  * default, and 150 chunks without refresh
  * top-K overflow
  * per-class NMS
  * OpenPCDet-style deconvs (`--deconv-kernel 1 2 4 --deconv-pad 0 0 0`)
  * TF "same" padding
  * 21 anchors / 1 class
  * PyTorch-layout weight loading
  * KITTI input
  * the full 504 × 504 / 64-channel configuration
* **Mutation testing.** The checker fails when the original delta bug or other subtle bugs are re-introduced.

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

## Bugs fixed (original file → problem)

**Data layout and the incremental update (`conv_2D_block_*.cuh`, `detection_head.cuh`)**
1. The gather read `dev_a[pixel*C + c]` (NHWC), but the pseudo image and every scatter wrote `[c][pixel]` (NCHW).
2. The compact matrix was written row-major but passed to cuBLAS as column-major.
3. `compact_active_channel` applied BN/ReLU to the *difference of pre-activations*. The ReLU must be applied first: `ReLU(BN(z_new)) - ReLU(BN(z_old))`.
4. It also returned `channel_value`, so BN was never applied at all.
5. The first conv of every block used the full input instead of the delta. It was atomically added every frame into a buffer that was never cleared, so the output grew without bound.
6. `compact_active_index` was never launched, so every level ≥ 1 used a stale or garbage site list.
7. `conv_stride_2_b2` and `conv_stride_2_b3` were passed the level-0 list and prefix array.
8. subM decided "is this output site active?" with `dev_final[channel 0] != 0`. That read an uninitialised buffer while other threads were atomically adding to it.
9. `pix_x = posi / i_w; pix_y = posi % i_h` only works when the grid is square.
10. The deconv masks were never reset, so the set of changed sites grew every frame.

**Pillar Feature Net (`compact_changed_pillar.cuh`, `conv_1D.cuh`)**
11. The GEMM used `m = #pillars` instead of `#pillars × 200`, so only 1/200 of the points went through the linear layer.
12. In `scatter_back_to_grid`, every thread read the same element (`+ threadIdx.x` was missing).
13. The max was computed in an `unsigned int` shared array, so floats were truncated and negative values broken.
14. The reduction read past the 200-element shared array, because 200 threads is not a power of two.
15. The pillar mean was `sum / 200` instead of `sum / n`, and the sums were also stored as `unsigned int`.
16. The pillar centre was `round(x/vx)*vx`: no `min_x` offset, and `vx` was used for y as well.
17. Empty point slots were not masked out.

**Compaction / scan (`scan.cuh`, `scan_1.cuh`)**
18. The mask was launched as `<<<img_width, img_height>>>` (504 or 126 threads per block). Warps then straddle two 32-bit words, so ballot bits landed in the wrong word, and a partial warp with mask `0xffffffff` is undefined behaviour.
19. `word_id = (idx+31)/32` rounded up instead of down.
20. `scan_word` read one word past the end of the array.
21. In `scan_grid`, the shared `sum` was only initialised in block 0.
22. Also in `scan_grid`, each block read the totals of earlier blocks while those blocks were already adding their own offsets (a race that double counts).

**Point streaming (`grid_queue.cuh`, `recv_queue.cuh`)**
23. `round()` was used instead of `floor()`, with no range check, so points at the border wrote outside the grid.
24. `if (cnt < 20) atomicAdd(...)` raced: several threads passed the check and wrote into the next block or the next pillar.
25. Deletion read `recv[front*20 + i]` instead of `recv[front*24000 + i]`.
26. The pillar queue index went to −1 after frame 20 (`-1 % 10 == -1` in C), so every later point was written into the previous pillar.
27. The window held 9 chunks instead of 10, because the new chunk was written before the old one was read.
28. Points at (0,0,0) could not be told apart from empty slots.

**Host side (`cuda_pp.cu`)**
29. No weight was ever initialised (`cudaMalloc` returns garbage).
30. `dev_active_posi_compact_1` was allocated with 24,000 entries but memset with 254,016.
31. A frame with no changes launched `<<<0, 200>>>`, which is an error.
32. `frame_id` was copied as an `int` into a `float` symbol.
33. Events were created every frame and never destroyed.
34. Nothing was checked for errors.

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

* **Grid orientation.** The BEV grid here is x-major (`site = ix*ny + iy`, as in your code and in the Keras PointPillars). If you trained on a `[C][y][x]` tensor (OpenPCDet and most PyTorch code), add `--kernel-yx`.
* **Padding.** Use `i = S·o + k − P` for convs and `o = S·i + k − P` for deconvs. With PyTorch `padding=1`, P = 1 (the default). With TensorFlow `"same"` on a stride-2 layer, P = 0 (`--conv-pad 0`). For OpenPCDet-style up-sampling, use `--deconv-kernel 1 2 4 --deconv-pad 0 0 0`.

**Decoding** follows the Keras PointPillars convention, which your head design (occ / loc / size / angle / heading / cls) follows too:

* `x = loc·diag + x_a`, `z = loc·h_a + z_a`, `l = exp(size)·l_a`
* `yaw = yaw_a − asin(angle)` (`angle_sign`)
* anchor centre at `(ix + 0.5)·2·voxel + min` (`anchor_center_offset`)

The default anchor table has 21 entries: 7 sizes × 3 yaws. This is a placeholder, so pass your own with `anchors.bin`.

## Performance notes

**Memory.** The default configuration uses about 1.4 GB of device memory. 785 MB of that is the grid queue (504 × 504 pillars × 10 slots × 20 points). Lower `points_per_slot` in `params.cuh` if that is too much.

**Why deep levels change a lot.** Changes spread through the receptive field. One chunk changes a wedge of pillars, but block 3 (1/8 resolution with five subM layers), after up-sampling, touches a large part of the concat map. The high-resolution block-1 layers are where the incremental update saves the most.

**`--delta-eps E` (default 0, exact).** Activation changes with `|d| ≤ E` are held back. The residual is kept and sent once it grows, so the error stays bounded and does not drift. In the test, E = 0.05 cut the number of changed concat sites by about 45%, and the top boxes moved by a median of 5 mm.

**`--refresh N` (default 1000).** A full recompute every N chunks, which flushes float rounding drift. Over 150 chunks without a refresh, the drift was 3e-6.

**Keep cuBLAS in FP32.** Do not enable TF32 (`NVIDIA_TF32_OVERRIDE` or `CUBLAS_TF32_TENSOR_OP_MATH`): its rounding error accumulates in the incremental sums.

**Host syncs.** There are about 20 small host syncs per chunk, because cuBLAS needs the row counts on the host. With `--debug` off, they cost about 10–20 µs each.

## Files

| file | replaces |
|---|---|
| `params.cuh` | `params.cuh` (config struct instead of `__constant__` symbols + host globals) |
| `recv_queue.cuh`, `grid_queue.cuh` | same names |
| `scan.cuh` | `scan.cuh`, `scan_1.cuh`, `compact_changed_pillar_index` |
| `pillar_feature_net.cuh` | `compact_changed_pillar.cuh`, `conv_1D.cuh`, PFN part of `matrix_mul.cuh` |
| `sparse_conv.cuh` | `conv_2D_block_1/2/3.cuh`, `matrix_mul.cuh`, `mask_merge_deconv.cuh` |
| `detection_head.cuh`, `nms.cuh` | `detection_head.cuh` (+ decode, top-K, NMS, which were missing) |
| `weights.cuh`, `lidar_input.cuh` | new: weight init/loading, synthetic LiDAR, KITTI input |
| `cuda_pp.cu` | `cuda_pp.cu` |
| `tools/check_reference.py` | new: dense NumPy reference |
| `tools/cpu_emulator/` | new: run the kernels on a CPU (Linux, small configs only) with `run_tests.sh` |
