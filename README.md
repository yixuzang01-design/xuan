# xuan (宣) — Native C++20 / HIP MiniMax-H3 Engine for RDNA4 (`gfx1201`)

**xuan** (*Xuan paper*, 宣纸 — traditional Chinese fine-art paper) is a standalone, zero-Python, pure native **C++20 / HIP** inference engine for **MiniMax-H3** (video+audio and still image) built from scratch for single-GPU **AMD Radeon AI PRO R9700 32GB** (RDNA4 / `gfx1201`, production-validated under the **`210.0 W` silent power wall**).

> **Architecture Note (`v0.6.0`)**: This is **not** a fork or CUDA-compatibility port. It contains zero `compat/rocm`, zero CUTLASS, zero CUDA macro wrappers, and zero BUSL-1.1 source code. All performance-critical GPU kernels are hand-written natively for RDNA4 Wave32 (`-mno-wavefrontsize64`, single flag source `cmake/hip_device_flags.txt`) using `gfx1201` `v_wmma` intrinsics on **ROCm 10.2.0 / HIP 7.17.26434 / AMD clang 24.0.0 / hipBLASLt 1.5**.

---

## Key Features (`xuan v0.6.0`)

- **Zero Python Runtime & Hardware Self-Check**:
  - Standalone native LTO binaries: `h3_cli` (video/audio/image render & multi-segment `decode`), `h3_server` (HTTP FIFO queue server with optional `--resident-dit` and mutually exclusive `StageManager` VRAM hot-swap), and `r9700_doctor` (ROCm toolchain, AM5 iGPU `gfx1036` multi-node guard, sysfs VRAM/busy/`210.0 W` silent power-wall check, `comfyui-r9700-video.service` occupancy check, lossless model & optional H3-Image / `ffmpeg` diagnostics).
  - Repo-managed production CLI wrapper `scripts/xuan-prod` (`hd-highres`, `image`, `extend`, `decode`, pre-flight disk free-space check, orphan temp-file cleanup).
- **100% Lossless Pipeline & RDNA4 Wave32 Assembly Gates**:
  - Runs the full unpruned 34.04 GB `minimax_h3_ref2va_int8_convrot` 50-layer DiT with precomputed exact BF16 AdaLN tables (`396.8 MiB` for 20 steps, `0.00 ms` AdaLN GEMV / PCIe H2D stall inside the denoising loop).
  - Hard-rejects `int4` / `w4a8` / `awq` / `gptq` and pruned `[96768, 8]` Ref2VA weights at discovery and validation time.
  - **40 / 40 `build_lto/hip_objs/*.co` modules** (including **26 / 26 production `src_*.co`**, **571 kernels**, **6,776 `v_wmma_*`**) audited via `llvm-objdump` for `wavefront_size == 32`, `vgpr_spill_count == 0`, `sgpr_spill_count == 0`, `private_segment_fixed_size == 0`, `ds_bpermute == 0`, `global_inv == 0`, `buffer_gl[01]_inv == 0`, `ds_load_tr == 0`, `global_load_tr == 0`, `v_swmmac == 0`; model-agnostic base (`include/r9700/`, `src/kernels/`, `src/runtime/`) has **0** model-term leaks.
- **Default GPU Native BT.709 `yuv420p` Mux & Lossless Acceleration**:
  - Stage D renders GPU-direct **BT.709 left-chroma `yuv420p`** straight into async `StreamingMp4Muxer` by default (`--mux-rgb24` opt-in frame-audit path also tags `left` chroma location).
  - Opt-in solvers and sparse routing: `--solver euler|abm32|unipc`, `--cube-sparse` / `--cube-sparse-v2` (3D temporal halo + `t0>=0.35` anchor floor + Stage C 3D Laplacian prior) with **`--cube-keep 0.15`** default, `--spark-topk-schedule`, `--pass2-spark-topk-schedule`, `--spark-layer-mask-reuse {1,2}`, **`--fast-master`** (Discipline-D verified: `UniPC bh2+ 14+3` + `Cube-Sparse 2.0` + `sink_decouple` + `outlier_protect`, `O=15`), and `--lora-compat exact|comfy-half|comfy-mmse` (fused `PairedSwiGLU + Multi-LoRA` runtime BF16 low-rank bypass for `rank <= 32` non-Turbo LoRAs eliminating `4.95x–7.41x` INT8 fold noise while preserving `VRAM-GATE delta_mib == 0`).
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
- **`v0.6.0` RDNA4 Architecture & Throughput Upgrades**:
  - **`VmmPool v2` + `LifetimePlanner` + Zero-Copy Handoff**: 3-aperture (`Persistent/Transient/Handoff`) VMM allocator with 64 MiB huge-page prefix / 2 MiB tail micro-blocks, `release_warm_slabs()`, `PinnedSlabPool`, and device-to-device B1→C→B2→D relay (`Swap == 0 B`, `vmm_post_free == 0 MiB`, `PF_DELTA == 0`).
  - **`Mega-Graph v2` & Full-Stack Codec Acceleration**: `GraphExecLruPool` with epoch validation, `12-Seg SuperBlock` ControlNet graph chain (`S20R23 P2-CN` **`-25.4%`**), single-pass B1+B2 joint AdaLN precomputation, Stage D ViT3D `B_tile=45 / B_attn=3` MALL-locked attention, Stage C `Upscaler3D` `W_c=192` single-pass global GN (`3.43×` PyTorch), Stage A `Qwen3-VL` Wave-Local `G=256` grouped activation quantization (`relL2 = 0.01249 < 0.025`), co-resident `H3ImageVAE` (`4.03–4.22 s` warm 1088p repeats), 12-thread parallel lossless PNG, and GPU-resident `4×F32` B2 sliding window.
  - **Discipline-D Verified Guardrails & Server Hardening**: All Wave 3 approximations (`EXP-01..08`) were falsified on R9700 (`210.0 W`); failed switches are hard-rejected on both CLI and HTTP JSON, and `h3_server --resident-dit` masked inpaint / eviction guards are verified bit-exact (`MAE == 0.0`).

---

## Verified Benchmarks (Single R9700 32GB · 210W Silent Power Cap)

Measured on Ryzen 7 9700X + 64GB DDR5-6000 + AMD Radeon AI PRO R9700 32GB (locked at **210.0 W** silent cap, vs 300.0 W stock, `Swap = 0`), **Ubuntu 26.04.1 LTS (Linux 7.0)**, **ROCm 10.2.0 (HIP 7.17.26434, AMD Clang 24.0.0, hipBLASLt 1.5)**, `--offload-arch=gfx1201 -O3 -mno-wavefrontsize64 -std=c++20` (`-ffp-contract=off` scoped strictly to BF16-emulation reference TUs). All VRAM figures below are unclamped hardware `card_peak` readings with `PF_DELTA = 0`, `vmm_post_free = 0 MiB`, and `Swap = 0 B`.

### 100% Identical-Contract Long-Duration E2E Benchmarks (`h3_cli` vs ComfyUI 0.49.0 Spark)

Strict apples-to-apples serial runs on the same **R9700 32GB (210W cap)** using identical weights (`minimax_h3_ref2va_int8_convrot` 34.04 GB unpruned + `minimax_h3_video_vae_int8_convrot` + `minimax_h3_audio_vae_fp32`), identical prompt, `seed=20261220` (`pass2_seed=20261220`), `cfg=1.0`, `shift_v=12.0`, `shift_a=3.0`, `spark_topk=0.20`, and matched Dense/Spark step splits (`ComfyUI 0.49.0` + `torch 2.13.0+rocm10.0.0` + `comfy-kitchen 0.2.44` + `comfy-aimdo 0.6.2` + `SageAttention 2.2.0` + `BlockSparseAttention spark-attn 20%`).

| Case | Workload (`210.0 W` Silent Cap) | ComfyUI 0.49.0 Spark | `xuan v0.5.x` | **`xuan v0.6.0`** | Stage Breakdown (`A/B1/C/B2/D`) | Speedup vs ComfyUI | Peak VRAM / Post-Free / PF |
|---|---|---:|---:|---:|---|---|---|
| **Case 3 (Track A Lossless)** | `1920×1088` · `243f` (`10.1s`) · Euler `20+4` | `1,447.32 s` (`24m07s`) | `642.82 s` | **`625.65 s`** (`10m26s`) | `0.12 / 277.93 / 3.54 / 298.20 / 44.47 s` | **`2.31×`** (`-13.7 min`) | `26.37 GiB` / `0 MiB` / `0` |
| **Case 3 (Track A+ `--fast-master`)** | `1920×1088` · `243f` (`10.1s`) · **UniPC `14+3` + Cube2** | `1,447.32 s` (`24m07s`) | `462.05 s` | **`450.40 s`** (`7m30s`) | `0.14 / 190.89 / 3.55 / 210.16 / 44.27 s` | **`3.21×`** (`-16.6 min`) | `26.27 GiB` / `0 MiB` / `0` |
| **Case 4 (Track A Lossless)** | `1920×1088` · `362f` (`15.1s`) · Euler `20+4` | `2,536.74 s` (`42m17s`) | `1,221.64 s` | **`1,148.99 s`** (`19m09s`) | `0.12 / 502.73 / 5.17 / 573.64 / 65.82 s` | **`2.21×`** (`-23.1 min`) | `27.69 GiB` / `0 MiB` / `0` |
| **20.0s Auto B2 Sliding Window** | `1920×1088` · `481f` (`20.0s`) · UniPC + 4-win GPU B2 | — | `1,134.45 s` | **`1,095.16 s`** (`18m15s`) | `0.12 / 499.49 / 6.78 / 500.07 / 87.27 s` | `-39.3 s` vs `v0.5.0` | `25.79 GiB` / `0 MiB` / `0` |
| **1088p Dual-Pass ControlNet** | `1920×1088` · `124f` (`5.2s`) · `--pass2-controlnet 1` | `639.2 s` *(no CN)* | `382.59 s` | **`285.30 s`** (`4m45s`) | `1.30 / 134.75 / 2.12 / 121.37 / 24.06 s` | **`2.24×`** vs bare ComfyUI (`-25.4%` vs `v0.5.0`; `refine` **`167.42 s`**) | `27.58 GiB` / `0 MiB` / `0` |
| **Non-2× High-Res Two-Pass** | `1344×768 → 1920×1088` · `124f` (`hd-highres`, `v0.5.0`) | — | `331.56 s` | `331.56 s` *(ref)* | `0.10 / 209.46 / 2.55 / 92.95 / 25.00 s` | `+98%` base spatial density | `23.84 GiB` / `0 MiB` / `0` |

### Full-Suite Production Benchmarks (`v0.6.0` · `210.0 W` Silent Cap)

| Workload | Configuration | Wall Time | Peak VRAM | Parity / Gate |
|---|---|---:|---:|---|
| **544p Single-Pass & Multimodal** | `960×544`: T2VA `73f` / FL2VA `73f` / RV2V `39f` / AudioLock `73f` | T2VA Cold `98.52 s` / Warm **`73.29 s`**<br>Multimodal `113.98 / 106.19 / 128.63 s` | `22.0 – 26.8 GiB` | 544p `39f` Turbo + 10L CN **`53.55 s`** (`25.51 GiB`) |
| **Route B `.latent` v2 Relay + Decode** | `960×544` · 2-seg `90f` / 4-seg `192f` | Unified Decode **`6.64 s`** / **`12.73 s`** | **`6.92 GiB`** (`< 15 GiB`) | **`0.000 ms`** AV drift, BT.709 4/4 green |
| **`H3-Image` 6-Step PDD (`1920×1088`)** | Cold / `h3_server --resident-dit` co-resident `H3ImageVAE` | Cold `28.97 s` / Repeat **`4.03–4.22 s`** | `24.82` / **`21.67 GiB`** | Stage D `0.38–0.47 s` (`-22%` vs `v0.5.2`), Graph==Eager `relL2=0` |
| **`H3-Image` 3-Ref 2K & Local Inpaint** | `2048×1152` 3-Ref / `1920×1088` `--canvas --mask:16` | 3-Ref 2K **`49.47 s`** / Inpaint **`32.27 s`** | `27.46` / `24.82 GiB` | `-5.60 s` vs `v0.5.1`; Protected pixels **`MAE == 0.0`** (bit-exact) |
| **Video ↔ Image Bidirectional Hot-Swap** | `h3_server --resident-dit` (`v0.6.0`) | Img→Video `47.57 s` / Video→Img **`16.53 s`** | `25.62` / `21.68 GiB` | `.cond` HIT, `vmm_post_free=0 MiB`, `Swap=0 B`, `kfd=[]` |
| **Core Operator & Codec Gates (`210W`)** | Wave32 INT8 GEMM / ViT3D 1088p `124f` INT8 VAE / Upscaler3D `W_c=192` | `209.7–240.7 TOPS` / **`22.51 s` (`2.14×` PT)** / **`1.63 s` (`3.43×` PT)** | — | `40/40` `.co` `0 spill`, Qwen3-VL **`relL2=0.01249`**, Upscaler3D `relL2=0.00496` |

> *Note*: All 6 primary long-duration, ControlNet, and `H3-Image` benchmarks above were freshly measured on `v0.6.0` (`build_lto/`, `210.0 W` silent cap, `Swap=0 B`, `PF_DELTA=0`, `vmm_post_free=0 MiB`); reproducible via `scripts/v060_verify/run_bench_matrix.py`.

---

## RX 7900 XTX (`gfx1100` / RDNA3) Community Branch

An isolated, zero-pollution porting branch is available for **AMD Radeon RX 7900 XTX 24GB (`gfx1100`)** contributors: [`7900xtx`](https://github.com/yixuzang01-design/xuan/tree/7900xtx).

- **5/5 Offline Hard Gates Pre-Verified** (ROCm 10.2.0 / Clang 24, no GPU required): `26/26` `gfx1201` `.co` 0-diff vs `main`, `26/26` `gfx1100` `.hip` 0-spill (`514` kernels / `4,956` `v_wmma` / `max_lds=32768 B`), `311/311` targets linked with `-DXUAN_TARGET_ARCH=gfx1100`, `30/30` pure-CPU tests including model-agnostic `BlockStreamer` (lossless 34 GB Unpruned DiT on 24 GB VRAM with zero INT4).
- **Ready for Real-Card Verification & Tuning**: Clone with `git clone -b 7900xtx https://github.com/yixuzang01-design/xuan.git` and see [`docs/7900XTX_PORTING_ROADMAP.md`](https://github.com/yixuzang01-design/xuan/blob/7900xtx/docs/7900XTX_PORTING_ROADMAP.md) (includes a Copy-Paste startup prompt for **Antigravity / Claude Code / Codex** and `scripts/pack_7900xtx_verify_bundle.sh`).

---

## Feature Parity Status

- **Verified Production Capabilities on R9700 (`v0.6.0`)**:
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
  - **`test_qwen3vl_gpu` ROCm 10.2.0 precision resolved in `v0.6.0`**: Wave-Local `G=256` grouped activation quantization cuts Qwen3-VL 32B aggregate `relL2` from `0.0435` down to **`0.01249`** (`cos = 0.999922`, `PSNR = 105.61 dB`), passing `< 0.025` cleanly with zero spill.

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
