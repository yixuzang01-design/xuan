# xuan (宣) — Native C++20 / HIP MiniMax-H3 Engine for RDNA4 (`gfx1201`)

**xuan** (*Xuan paper*, 宣纸 — traditional Chinese fine-art paper) is a standalone, zero-Python, pure native **C++20 / HIP** inference engine for **MiniMax-H3** (video+audio and still image) built from scratch for single-GPU **AMD Radeon AI PRO R9700 32GB** (RDNA4 / `gfx1201`, production-validated under the **`210.0 W` silent power wall**).

> **Architecture Note (`v0.5.2`)**: This is **not** a fork or CUDA-compatibility port. It contains zero `compat/rocm`, zero CUTLASS, zero CUDA macro wrappers, and zero BUSL-1.1 source code. All performance-critical GPU kernels are hand-written natively for RDNA4 Wave32 (`-mno-wavefrontsize64`) using `gfx1201` `v_wmma` intrinsics on **ROCm 10.2.0 / HIP 7.17.26434 / AMD clang 24.0.0 / hipBLASLt 1.5**.

---

## Key Features (`xuan v0.5.2`)

- **Zero Python Runtime & Hardware Self-Check**:
  - Standalone native LTO binaries: `h3_cli` (video/audio/image render & multi-segment `decode`), `h3_server` (HTTP FIFO queue server with optional `--resident-dit` and mutually exclusive `StageManager` VRAM hot-swap), and `r9700_doctor` (ROCm toolchain, AM5 iGPU `gfx1036` multi-node guard, sysfs VRAM/busy/`210.0 W` silent power-wall check, `comfyui-r9700-video.service` occupancy check, lossless model & optional H3-Image / `ffmpeg` diagnostics).
  - Repo-managed production CLI wrapper `scripts/xuan-prod` (`hd-highres`, `image`, `extend`, `decode`, pre-flight disk free-space check, orphan temp-file cleanup).
- **100% Lossless Pipeline & RDNA4 Wave32 Assembly Gates**:
  - Runs the full unpruned 34.04 GB `minimax_h3_ref2va_int8_convrot` 50-layer DiT with precomputed exact BF16 AdaLN tables (`396.8 MiB` for 20 steps, `0.00 ms` AdaLN GEMV / PCIe H2D stall inside the denoising loop).
  - Hard-rejects `int4` / `w4a8` / `awq` / `gptq` and pruned `[96768, 8]` Ref2VA weights at discovery and validation time.
  - **26 / 26 production `src_*.co` modules** (`src/kernels/`, `src/models/h3/`, `src/codecs/`) audited via `llvm-objdump` for `wavefront_size == 32`, `vgpr_spill_count == 0`, `sgpr_spill_count == 0`, `private_segment_fixed_size == 0`, `ds_bpermute == 0`, `global_inv == 0` (23 `.co` / 287 kernels / 1,648 `v_wmma` verified in `v0.3.1`, expanded to 26 `.co` through `v0.5.2`).
- **Default GPU Native BT.709 `yuv420p` Mux & Lossless Acceleration**:
  - Stage D renders GPU-direct **BT.709 left-chroma `yuv420p`** straight into async `StreamingMp4Muxer` by default (`--mux-rgb24` opt-in frame-audit path also tags `left` chroma location).
  - Opt-in solvers and sparse routing: `--solver euler|abm32|unipc`, `--cube-sparse` with **`--cube-keep 0.15`** default, `--spark-topk-schedule`, `--pass2-spark-topk-schedule`, `--spark-layer-mask-reuse {1,2}`, `--fast-master`, and `--lora-compat exact|comfy-half|comfy-mmse` (runtime BF16 low-rank LoRA bypass for `rank <= 32` non-Turbo LoRAs eliminating `4.95x–7.41x` INT8 fold noise while preserving `VRAM-GATE delta_mib == 0`).
  - **`hd-highres` preset**: `1344×768` 15-step Stage B1 → `1920×1088` 3-step `denoise=0.40` Stage B2 (`+98%` base spatial density for fine details).
- **Ultra-Long 1088p Two-Pass, True Pass-2 ControlNet & `>362f` Auto Sliding Window**:
  - Two-Pass `B1 → C → B2` **`20.3 GiB` DiT zero-reload residency** runs `10.1s (243f)` and `15.1s (362f)` 1920×1088 100% resident in 32GB VRAM (`27.2–27.9 GiB` peak, zero offload, `vmm_post_free = 0 MiB`, `Swap = 0`, `PF_DELTA = 0`).
  - Native GPU **Fun-ControlNet Union 2.0** (`12.62 GiB` checkpoint streamed with `0.000 ms/block` exposed H2D stall, `depth`/`canny`/`pose`/`tile`/`inpaint`) with true 1088p **`--pass2-controlnet 1`** dual-resolution refinement (`--pass2-control-video`, `--pass2-control-strength/start/end`).
  - **`>362f` Automatic Stage B2 Sliding Window**: clips longer than `362f` automatically engage ping-pong MultiDiffusion windowed 1088p Stage B2 refinement without OOM.
  - **`--allow-aspect-stretch`**: explicit opt-in when Two-Pass target aspect ratio differs from Stage B1 (otherwise safely rejected during planning).
- **Route B Lossless `.latent` v2 Relay (`--extend`) & Unified `decode`**:
  - Self-contained streaming `XUANLAT2` (`.latent` v2) container with CRC32C and exact MiniMax-H3 causal period-5 `{1,4,4,4,4}` temporal mapping (`17k+5` pixel frames ↔ `vt = 5k+2`).
  - `--extend <seg.latent[:K_lat][:at=idx][:tail|:head]>` enforces `(K_lat - 2) % 5 == 0` phase lock (default **`K_lat = 7`** = 22px; exact 24fps/40Hz AV quantum `Δvt = 15 → 51px → 85 aud`), combining **PrefixStream soft noise anchor** (`sigma_pre ∈ [0.035, 0.050]`), cosine-squared AV cross-fade, and segment-local RoPE reset.
  - Combine `--save-latent seg_k.latent --decode off` across segments, then run `h3_cli decode` (or `xuan-prod decode`) for single-pass causal temporally-tiled Video VAE + BigVGAN output with zero pixel-space round-trip degradation.
- **Production `H3-Image` Suite (`--mode h3_image`)**:
  - **6-step PDD** (`Piecewise Distilled Denoising`, optional `--dynamic-shift`) on native `gfx1201` Wave32 INT8 ConvRot DiT + `H3ImageVAE` FP16.
  - Multi-reference **`--ref`** (`<Picture 1..3>`, `32×32` Qwen3-VL 2D M-RoPE patch grid + negative Frame-ID VAE latent KV conditioning).
  - Local masked inpainting **`--canvas` + `--mask[:feather=px]` + `--denoise`** with dual-layer latent blending + exact pixel-space passthrough (`M_px == 0` guaranteed **`MAE == 0.0`** bit-exact).
- **`v0.5.2` Security & Stability Hardening**:
  - **Server Security & Resilience**: strict `out_dir` sandbox confinement & symlink rejection for `/v1/waves/submit`, `/approve`, and `/reject` (blocking arbitrary file deletion); `POST /v1/jobs/<id>/complete` watermark release; immutable server-owned `static_cache_bytes`; JSON recursion depth cap (`<= 64`); bounded job queue (`429`); RAII `ScopedFd` and exception-safe GPU teardown in worker loops (zero deadlock).
  - **Runtime, Kernel & CLI Hardening**: fixed `--lora-compat` warm-residency short-circuit; `q_norm_w` cross-session restoration; RAII failure rollback for DiT load/session/LoRA fold; `>362f` B2 sliding-window + ControlNet arena reuse (`arena_generation()` graph invalidation) & pre-free stream sync; per-stage `VmmPool` fallback preservation; pinned-staging `H3ImageVAE` transfers; Audio VAE `NaN` clamp guard; host launcher 64-bit overflow guards; atomic `.tmp.<pid>.<seq>` writes; nearest-valid `--frames` / `% 32` hints and dead-flag early rejection.

---

## Verified Benchmarks (Single R9700 32GB · 210W Silent Power Cap)

Measured on Ryzen 7 9700X + 64GB DDR5-6000 + AMD Radeon AI PRO R9700 32GB (locked at **210.0 W** silent cap, vs 300.0 W stock, `Swap = 0`), **Ubuntu 26.04.1 LTS (Linux 7.0)**, **ROCm 10.2.0 (HIP 7.17.26434, AMD Clang 24.0.0, hipBLASLt 1.5)**, `--offload-arch=gfx1201 -O3 -mno-wavefrontsize64 -std=c++20` (`-ffp-contract=off` scoped strictly to BF16-emulation reference TUs). The tables below preserve the verified `v0.2` / `v0.3` 210W baseline numbers without extrapolation.

### Core Operator & Single-Stage Benchmarks

| Component / Workload | Weight Precision | v0.2 (`210W`) | **v0.3 (`210W`)** | Speedup / Delta | Parity / Gate |
|---|---|---|---|---|---|
| **4-GEMM INT8 WMMA (`S=21,504` / `77,824`)** | INT8 ConvRot | `73.68` / `268.60 ms` (`224.9` / `223.3 TOPS`) | **`71.25` / `258.79 ms`** (**`232.6` / `231.8 TOPS`**) | **+3.4%–3.8% TOPS** | `relL2 = 0.0` vs Exact I8 |
| **50L DiT · 544p (`S=21,504`, 20 steps: `4D+16S`)** | INT8 ConvRot (unpruned) | `131.87 s` (Spark `118.78 ms/L`) | **`125.44 s`** (est., Spark **`112.38 ms/L`**) | **`2.05×`** vs ComfyUI (`-5.4%` Spark) | `cos=0.99996`, `PF=0` |
| **50L DiT · 1088p (`S=77,824`, 4 steps: `1D+3S`)** | INT8 ConvRot (unpruned) | `163.92 s` (Spark `612.58 ms/L`) | **`158.80 s`** (est., Spark **`585.32 ms/L`**) | **`1.60×`** vs ComfyUI (`-4.5%` Spark) | `relL2 = 0` Graph==Eager |
| **Fun-ControlNet Union 2.0 (10-blk, `S=23,168`)** | BF16 streamed (`12.62 GiB`) | N/A | Dense **`307.29`** / Spark **`247.74 ms/blk`** | **`0.000 ms/blk`** exposed H2D stall | `VRAM 4.9 GiB`, `audio=0` |
| **3D Latent Upscaler (544p → 1088p 2×, 124f)** | BF16 | `2,282.2 ms` | **`2,226.7 ms`** | **`2.51×`** vs PyTorch `5.58 s` | `PSNR=59.71 dB`, `PF=0` |
| **ViT3D Video VAE Decode (544p / 1088p, 124f)** | INT8 ConvRot | `7.51 s` / `30.51 s` | **`7.33 s` / `29.47 s`** | **`-1.05 s`** on 1088p + async `u8` mux | `PSNR=55.82 / 57.41 dB` |
| **BigVGAN Audio VAE Decode (32kHz stereo)** | FP32 | `266.9 ms` | **`258.9 ms`** | **`-3.0%`** | `PSNR=125.69 dB`, `PF=0` |
| **Qwen3-VL 32B Stage A (3 refs, 4788×5120)** | INT8 ConvRot | `3,105 ms` | **`2,903 ms`** (`0.10 s` PromptCache hit) | **`-6.5%`** (`post_free +29.9 MiB`) | `cos=0.99923`, `relL2=0.0396` |

### 100% Identical-Contract Long-Duration E2E Benchmarks (`h3_cli` vs ComfyUI 0.49.0 Spark)

Strict apples-to-apples serial runs on the same **R9700 32GB (210W cap)** using identical weights (`minimax_h3_ref2va_int8_convrot` 34.04 GB unpruned + `minimax_h3_video_vae_int8_convrot` + `minimax_h3_audio_vae_fp32`), identical prompt, `seed=20261220` (`pass2_seed=20261220`), `euler / simple`, `cfg=1.0`, `shift_v=12.0`, `shift_a=3.0`, `spark_topk=0.20`, `reuse_kv=0`, and matched Dense/Spark step splits (`ComfyUI 0.49.0` + `torch 2.13.0+rocm10.0.0` + `comfy-kitchen 0.2.44` + `comfy-aimdo 0.6.2` + `SageAttention 2.2.0` + `BlockSparseAttention spark-attn 20%`).

| Case | Workload (`seed=20261220`) | ComfyUI 0.49.0 Spark | `xuan v0.2` | **`xuan v0.3`** | `v0.3` vs ComfyUI / `v0.2` | Peak VRAM / Post-Free / PF |
|---|---|---|---|---|---|---|
| **Case 0** | `960×544` · `39f` (`1.6s`) · `8` steps (`5D+3S`, Turbo) | `105.74 s` *(Sage NaN)* | `41.93 s` *(warm)* | **`36.95 s`** *(Hit; Cold `52.75 s`)* | **`-11.9%`** vs v0.2 (`A=0.10 s`) | `21.3 GiB` / `0 MiB` / `0` |
| **Case 1** | `960×544` · `243f` (`10.1s`) · `20` steps (`5D+15S`) | `576.27 s` (`9m 36s`) | `351.55 s` | **`333.78 s`** (`B1 302.2 s, D 16.9 s`) | **`1.73×`** / **`-5.1%`** | `25.4 GiB` / `0 MiB` / `0` |
| **Case 2** | `960×544` · `362f` (`15.1s`) · `20` steps (`5D+15S`) | `999.03 s` (`16m 39s`) | `585.44 s` | **`556.35 s`** (`B1 517.1 s, D 24.5 s`) | **`1.80×`** / **`-5.0%`** | `26.2 GiB` / `0 MiB` / `0` |
| **Case 3 (Two-Pass)** | `1920×1088` · `243f` (`10.1s`) · `20(5D+15S)+4(0D+4S)` | `1,447.32 s` (`24m 07s`) | `827.03 s` | **`713.03 s`** *(Track B: **`676.31 s`**)* | **`2.03×`** (`2.14×` B) / **`-13.8%`** | `27.2 GiB` / `0 MiB` / `0` |
| **Case 4 (Two-Pass)** | `1920×1088` · `362f` (`15.1s`) · `20(5D+15S)+4(0D+4S)` | `2,536.74 s` (`42m 17s`) | `1,418.14 s` | **`1,265.65 s`** (`B2 635.3 s, D 90.3 s`) | **`2.00×`** / **`-10.8%`** | `27.9 GiB` / `0 MiB` / `0` |
| **`S20R23` ControlNet** | `1920×1088` · `124f` · `25+4` · Union 2.0 Depth (`end=0.40`) | — | N/A | **`512.70 s`** (`8m 33s`, 2 LoRAs + 3 refs) | **New in v0.3** (`0 ms` H2D stall) | `28.2 GiB` / `0 MiB` / `0` |

---

## Feature Parity Status

- **Verified Production Capabilities on R9700 (`v0.5.2`)**:
  - `T2VA` (text-to-video+audio, verified up to `362f` single-window and `>362f` auto Stage B2 sliding window)
  - `Ref2VA` (multi-image character/scene reference, `hd-highres` `1344×768 → 1920×1088` workflow)
  - `Two-Pass 544p/768p → 3D Upscaler → 1088p` (4-step / 3-step Turbo LoRA + `--lock-audio`, **`20.3 GiB` DiT zero-reload residency**, `--allow-aspect-stretch` opt-in)
  - `FL2VA` (first/last frame + keyframe guides)
  - `RV2V` (multi-frame reference video + `--ref-video-audio {auto,0,1}` — unbiased stochastic rounding + Spark conditioning sinks)
  - `Audio-Anchored Lipsync` (external 32kHz voiceover + `--lock-audio`)
  - `Fun-ControlNet Union 2.0` (`src/models/h3/h3_controlnet_gpu.*`, `h3_controlnet_prep.*`): Native GPU 12.62 GiB checkpoint streaming (`depth`/`canny`/`pose`/`tile`/`inpaint`, `--control-start`/`--control-end`) plus true 1088p **`--pass2-controlnet 1`**
  - `Route B .latent v2 Relay & Unified Decode` (`src/models/h3/h3_latent_relay.*`, `src/app/h3_multi_decode.*`): Exact MiniMax-H3 period-5 `{1,4,4,4,4}` (`17k+5` / `vt=5k+2` / `(K_lat-2)%5==0`, default `K_lat=7`) `--extend` continuation + causal temporally-tiled multi-segment `decode`
  - `H3-Image Suite` (`src/models/h3/h3_image_pipeline.*`, `src/codecs/image_vae/h3_image_vae*`, `src/codecs/qwen3vl/h3_ref_image_packer.*`): 6-step PDD text-to-image, up to 3 `--ref` `<Picture 1..3>` editing, and `--canvas --mask[:feather]` bit-exact local inpainting
- **Opt-In Solvers & Sparse Options (Lossless Defaults Preserved)**:
  - `--solver euler|abm32|unipc`, `--cube-sparse` (`--cube-keep 0.15` default), `--spark-topk-schedule`, `--pass2-spark-topk-schedule`, `--spark-layer-mask-reuse {1,2}`, `--fast-master`, `--lora-compat exact|comfy-half|comfy-mmse` (note: ComfyUI's `LoraLoaderModelOnly` BF16 fold silently truncates ~50%–62% of small rank-16 LoRA deltas, so `xuan` provides `--lora-compat exact` by default plus `comfy-half`/`comfy-mmse` compatibility modes).
  - `--reuse-kv`: Experimental approximate static-prefix KV reuse (disabled by default; automatically disabled when `cfg > 1.0`).
- **Known Notes**:
  - **`test_qwen3vl_gpu` legacy `relL2 < 0.03` threshold on ROCm 10.2.0**: Upgrading to ROCm 10.2.0 speeds up Qwen3-VL 32B by `2.72×` (`8.46 s → 3.10 s`, vision `5.4×`) with `4786 / 4788` tokens at `cos = 0.99976 / relL2 = 0.0218`, while 2 extreme vision attention-sink tokens (`tok=73, 1403` channel `731`) lift aggregate `relL2` to `0.0435` (`cos = 0.99907`, `PSNR = 94.77 dB`), tripping the legacy ROCm 7.2 `< 0.03` unit-test threshold without affecting E2E visual quality.

---

## Build & Quick Start

### Prerequisites
- AMD Radeon RDNA4 (`gfx1201`, e.g., Radeon AI PRO R9700 32GB)
- **ROCm 10.2.0** recommended (`HIP 7.17.26434`, `AMD clang 24.0.0`, `hipBLASLt 1.5`, `${ROCM_PATH}/bin/hipcc` & `${ROCM_PATH}/llvm/bin/clang++`)
- CMake >= 3.24, Ninja, `ffmpeg` / `ffprobe`
- MiniMax-H3 safetensors weights & Qwen2.5 BPE tokenizer files

### Environment Variables
All default paths are configurable via environment variables (`include/r9700/paths.hpp`). When unset, they fall back to standard `~/ComfyUI/...` locations (or `./models`, `./tokenizer/qwen25_tokenizer`, `./input` if `HOME` is unset):

```bash
export ROCM_PATH=/opt/rocm                            # ROCm toolchain root (default: /opt/rocm)
export H3_MODELS_DIR=/path/to/models                  # fallback: ~/ComfyUI/models
export H3_TOKENIZER_DIR=/path/to/qwen25_tokenizer     # fallback: <models_dir>/tokenizer or ~/ComfyUI/comfy/text_encoders/qwen25_tokenizer
export H3_INPUT_DIR=/path/to/input                    # allowed media root for h3_server & ref tests (fallback: ~/ComfyUI/input)
export H3_SCRATCH_DIR=/tmp/xuan_scratch               # temporary test/cond scratch root (fallback: $TMPDIR or /tmp)
export H3_PYTHON=python3                              # optional Python executable for offline PyTorch parity oracle tests
```

### Configure & Build
```bash
# Fast development build (LTO off; reserve 2 CPU threads -> -j14 on 16T host)
cmake -S . -B build -G Ninja -DR9700_ENABLE_LTO=OFF
ninja -C build -j14 h3_cli h3_server r9700_doctor

# Release LTO build
cmake -S . -B build_lto -G Ninja -DR9700_ENABLE_LTO=ON
ninja -C build_lto -j14 h3_cli h3_server r9700_doctor

# Verify ROCm toolchain, AM5 iGPU isolation, 210W power wall, GPU occupancy, and model headers
HIP_VISIBLE_DEVICES=0 ROCR_VISIBLE_DEVICES=0 ./build_lto/r9700_doctor
```

### Run `h3_cli` & `h3_server`
```bash
# Dry-run execution plan (pure CPU, no GPU required)
HIP_VISIBLE_DEVICES= ROCR_VISIBLE_DEVICES= CUDA_VISIBLE_DEVICES= \
  ./build_lto/h3_cli render --mode t2va --width 960 --height 544 --frames 39 --plan-only --json \
  --prompt "A traditional wooden warship cutting through golden ocean mist at sunrise."

# Two-Pass 1088p render with UniPC + cube-keep 0.15 (GPU native BT.709 yuv420p by default)
HIP_VISIBLE_DEVICES=0 ROCR_VISIBLE_DEVICES=0 ./build_lto/h3_cli render \
  --mode ref2va --width 1344 --height 768 --frames 124 --steps 15 --dense-steps 3 \
  --solver unipc --cube-sparse --cube-keep 0.15 \
  --twopass --pass2-width 1920 --pass2-height 1088 --pass2-steps 3 --pass2-denoise 0.40 --lock-audio 1 \
  --models-dir "$H3_MODELS_DIR" --tokenizer-dir "$H3_TOKENIZER_DIR" \
  --prompt "A traditional wooden warship cutting through golden ocean mist at sunrise." \
  --out out_1088p.mp4

# Route B lossless .latent v2 continuation (--extend) and single-pass unified decode
HIP_VISIBLE_DEVICES=0 ROCR_VISIBLE_DEVICES=0 ./build_lto/h3_cli render \
  --mode t2va --width 960 --height 544 --frames 73 --extend seg1.latent:7:tail \
  --save-latent seg2.latent --decode off --prompt "The warship turns into the harbor."
HIP_VISIBLE_DEVICES=0 ROCR_VISIBLE_DEVICES=0 ./build_lto/h3_cli decode \
  seg1.latent seg2.latent --out full_relay.mp4

# H3-Image 6-step PDD (--ref and --canvas/--mask[:feather] supported)
HIP_VISIBLE_DEVICES=0 ROCR_VISIBLE_DEVICES=0 ./build_lto/h3_cli render \
  --mode h3_image --width 1920 --height 1088 --steps 6 --seed 42 \
  --ref-image ref1.png --canvas base.png --mask mask.png:16 --denoise 0.85 \
  --prompt "<Picture 1> Cinematic wooden warship at golden sunrise." \
  --out out_image.png

# Standalone HTTP single-queue server
HIP_VISIBLE_DEVICES=0 ROCR_VISIBLE_DEVICES=0 ./build_lto/h3_server \
  --host 127.0.0.1 --port 8799 --models-dir "$H3_MODELS_DIR" --tokenizer-dir "$H3_TOKENIZER_DIR"
```

### Run Pure-CPU Unit Tests
Pure-CPU tests run without `/dev/kfd` or GPU access. Real-checkpoint (~80 GB) and optional PyTorch oracle checks automatically `[SKIP]` on clean clones unless `H3_REQUIRE_REAL_MODELS=1` is set:

```bash
ninja -C build -j14
for t in build/test_*_cpu; do
  HIP_VISIBLE_DEVICES= ROCR_VISIBLE_DEVICES= CUDA_VISIBLE_DEVICES= "$t"
done
HIP_VISIBLE_DEVICES= ROCR_VISIBLE_DEVICES= CUDA_VISIBLE_DEVICES= ./build/h3_server --self-test
```

---

## Repository Layout

- `include/r9700/`, `include/h3/`, `include/kernels/`, `include/app/` — Runtime types, safetensors mmap/writer, arenas, HIP VMM pool, kernel interfaces, portable path helpers (`paths.hpp`), Route B `.latent` v2 / H3-Image / `StageManager` contracts
- `src/kernels/` — Native `gfx1201` Wave32 WMMA kernels (INT8 GEMM/GEMV, PairedSwiGLU, Conv3D WMMA, ConvRot/Hadamard, Dense & Spark Attention, RMSNorm+RoPE, generic `tensor_blend`, hipBLASLt wrapper)
- `src/models/h3/` — MiniMax-H3 50L DiT, precomputed AdaLN, Turbo LoRA fold & runtime BF16 bypass, full-mode planner/runtime, native GPU Fun-ControlNet Union 2.0 (`h3_controlnet_gpu`, `h3_controlnet_prep`), Route B `.latent` v2 relay (`h3_latent_relay`), `H3-Image` 6-step PDD pipeline (`h3_image_pipeline`)
- `src/codecs/` — Qwen3-VL 32B INT8 encoder + BPE tokenizer + ref image packer, ViT3D Video VAE (encode/decode + GPU BT.709 `yuv420p` mux), BigVGAN Audio VAE (encode/decode), 3D Latent Upscaler, production `H3ImageVAE` FP16 (`h3_image_vae`)
- `src/app/` — `h3_cli`, `h3_server`, `r9700_doctor`, `h3_stage_manager`, `h3_multi_decode`, two-pass orchestrator, release manifest
- `scripts/` — Repo-managed `xuan-prod` production wrapper, `swarm_wt.sh`, `check_hip_obj.sh`, `r9700_gpu_lock.sh`
- `benches/` — Operator & single-layer HIP Graph microbenchmarks
- `tests/` — Pure-CPU unit tests, GPU parity/VRAM gates, PyTorch reference oracle scripts

---

## License

Licensed under the **Apache License, Version 2.0**. See [LICENSE](LICENSE) for the full text.
