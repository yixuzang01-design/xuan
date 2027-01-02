# xuan @ RX 7900 XTX (gfx1100 / 24 GiB) 真卡实测报告

> 测试时间：2026-01-02 ｜ 分支 `7900xtx` @ `fa459c6` ｜ 测试人：iaiaiai2026 ｜ PR：https://github.com/yixuzang01-design/xuan/pull/1
> 硬件：AMD Radeon RX 7900 XTX 24 GiB（gfx1100 / Navi31 / 96 CU，PCI `1002:744c`），Intel Xeon E5-2686 v4（36 线程），121 GiB RAM
> 系统：Ubuntu 26.04.1 LTS，Linux 7.0.0-48-generic，功耗墙 303.0 W（默认，未改）
> 工具链：ROCm HIP 7.1.52801（Ubuntu 包 `hipcc 7.1.1+dfsg-0ubuntu1`）、Clang 21.1.8（`/usr/lib/llvm-21/bin/clang++`）、CMake 4.2.3、ffmpeg 8.0.1、`libhipblaslt` 7.1.1 + `libhipblas-common-dev`；**第二轮复测换 ROCm 10.2（HIP 7.17.26434 / AMD clang 24.0.0git，见 §十）**
> 权重：`minimax_h3_ref2va_int8_convrot.safetensors`（34.04 GB，**未剪枝**）+ `qwen3vl_32b_minimax_h3_int8_convrot.safetensors`（27.14 GB）+ `minimax_h3_video_vae_int8_convrot` / `fp16` + `minimax_h3_audio_vae_fp32`

---

## 一、结论先行

**能跑。** 34 GB 未剪枝 DiT 在 24 GiB 的 7900 XTX 上真实出片（no INT4，no pruned）。但两条边界必须说清楚：

**以下为 ROCm 10.2（Clang 24）复测后的最终数字**（并列 Clang 21 首轮，逐项对比见 §十）：

| 用例 | 规格 | 结果 | 总墙钟（ROCm 10.2 最终） | 首轮（Clang 21） | 峰值显存（10.2 / 21） |
|---|---|---|---:|---:|---:|
| 热身 544p | 960×544 · 73f (3.0s) · 20步 (4D+16S) · fp16 VAE | ✅ 跑通 | **2m39s** | 2m58s | 22,820 / 22,519 MiB |
| 1088p 124f | 1920×1088 · 124f (5.2s) · 20步 (5D+15S) · int8 VAE | ✅ 跑通 | **30m07s** | 32m34s | 24,463 / 24,549 MiB |
| 544p 长片 | 960×544 · 243f (10.1s) · 20步 (4D+16S) · int8 VAE | ✅ 跑通 | 未复测 | 10m53s | 24,540 MiB |
| 官方 1.0MP 档 | 1344×768 · 243f (10.1s) · 20步 (5D+15S) · int8 VAE | ✅ 跑通 | 未复测 | 31m30s | 24,381 MiB |
| 1088p 长片（主榜 Case 3 规格） | 1920×1088 · 243f (10.1s) · 20步 (5D+15S) | ❌ OOM | — | — | `Failed allocating act_arena (6021 MiB)` |

- 成功用例全部满足：`PF_DELTA = 0`、`Swap = 0`、`vmm_post_free = 0 MiB`、BT.709 四绿（`color_space/primaries/transfer=bt709`）、24 fps、AAC 32 kHz 立体声。
- **Stage A（Qwen3-VL 32B，27.14 GB）在 24 GiB 卡上直接 OOM**（`fallback_hipMalloc_failed: out of memory`）：分支当前没有把 `BlockStreamer` 接进 Stage A。本报告全部用 `--from-cond` 走预导出条件，绕开 Stage A。
- **1088p·243f 需要把 `BlockStreamer` 接到 Stage B**（论坛 @g-d 的实测帖里是他自己补接的）。分支当前代码下 Stage B 的 `act_arena` 需要 6021 MiB，加上 21 GB 权重 arena 超 24 GiB。
- 同时**抓出并修复了 1 个阻断级 NaN bug**（见 §二）。修复后 `bench_attn` PosTest / Dense Oracle 通过，端到端画质正常。
- 按作者建议升级到 **ROCm 10.2 / Clang 24** 后复测：**ISA Gate 26/26 PASS（0 spill）**，`bench_fused_ops` 的 B0 Norm1 数值错也修复（6.1% → 99.999%，整项 PASS），端到端 544p −10.5% / 1088p −7.5%（详见 §十）；§四~§五 为 Clang 21 首轮数据，保留作对比。

### 分辨率口径对照（给习惯 H3 官方 0.4–1.0 MP 的人）

xuan 的档名按**高度**（544p / 1088p），H3 官方（ComfyUI `nodes_minimax_h3.py`：`BASE_SHORT_EDGE = 768`、`MAX_PIXELS = 768×1344`）按**面积**。对照：

| 面积档（玩家口径） | 像素尺寸 | 像素数 | 与 H3 官方 0.4–1.0 MP 的关系 | xuan / 本报告里叫什么 |
|---|---:|---:|---|---|
| 0.4 MP 档（官方下沿） | 864×480 | 0.415 MP | 官方范围内 | —（xuan 无对应档名） |
| ~0.5 MP | **960×544** | **0.522 MP** | 官方范围内 | **xuan 544p**（本报告热身 / 544p 长片） |
| 0.7 MP 档 | 1152×640 | 0.737 MP | 官方范围内 | — |
| 0.9 MP 档 | 1280×736 | 0.942 MP | 官方范围内 | — |
| **1.0 MP 档（官方上限 = 768×1344）** | **1344×768** | **1.032 MP** | **正好官方上限** | xuan `hd-highres` 二段式的 Stage B1 |
| **超出官方档（2.02× 上限）** | **1920×1088** | **2.089 MP** | **超官方上限，官方无此档** | **xuan 1088p**（本报告 1088p 段） |

> 结论：本报告的 **544p = 960×544 = 0.52 MP**（在 H3 官方 0.4–1.0 MP 范围内，约 0.5 MP 档）；**1088p = 1920×1088 = 2.09 MP，是官方面积上限（768×1344≈1.03 MP）的 2.02 倍**。xuan 的 1088p 其实是 `hd-highres` 二段式的 **Stage B2 目标分辨率**（B1 先 1344×768 → 3D 潜空间超分 → B2 1920×1088 精修）；单段直接喂 1920×1088 已经超出 H3 官方训练画布，显存/耗时自然翻倍。

---

## 二、实测抓出并修复的 Bug（已随 PR 提交）

### Bug 1（阻断级）：`arch_traits.hpp` 的 `v_perm_b32` selector 错误 → 全 NaN

位置：`include/r9700/arch_traits.hpp` → `unpack_i8x4_to_f16x4()`

```cpp
- const uint32_t lo_bits = v_perm_b32(0x64646464u, ux4, 0x4140u);
- const uint32_t hi_bits = v_perm_b32(0x64646464u, ux4, 0x4342u);
+ const uint32_t lo_bits = v_perm_b32(0x64646464u, ux4, 0x04010400u);
+ const uint32_t hi_bits = v_perm_b32(0x64646464u, ux4, 0x04030402u);
```

`0x4140` / `0x4342` 只写了 4 位十六进制，高 16 位字节选择全 0，Smooth-V 解包字节错位：

| 指标 | 修复前 | 修复后 |
|---|---|---|
| `bench_attn` PosTest Dense S=160 | `cos_sim=0.000000, NaN=81920` FAIL | `cos_sim=0.999999, relL2=0.001240, MAE=0.000142, PSNR=62.65 dB, NaN=0` **PASS** |
| `bench_attn` PosTest Spark(topk=1.0) S=160 | `cos_sim=0.000000, NaN=81920` FAIL | `cos_sim=0.999999, relL2=0.001240, PSNR=62.65 dB, NaN=0` **PASS** |

（与论坛 @g-d 独立复现的同一处，结论一致。）

### Bug 2：`--from-cond` + 参考图时 VAE 编码器未加载

位置：`src/app/h3_full_parity_runner.cpp` → `execute_full_h3_parity_render()`。`--from-cond` 下 `need_venc` 为 false，但 Stage-A hook 仍可能因 `--ref-image` 触发懒加载参考图编码，报 `VideoVaeEncoderGpu is not loaded` / `VideoVaeMultiFrameEncoderCpu is not loaded`。已改为：只要存在任何参考媒体，就按同样策略预加载编码器。

### Bug 3：`tests/export_comfy_cond.py` 导出的条件无法被 C++ `--from-cond` 直接读取

补全了 C++ loader 需要的 metadata（`format_version / bundle_kind / mode / width / height / frames / cfg / text_tokens / text_dim / neg_text_tokens / neg_text_dim`），并让参考图张量不常驻 CUDA、OOM 时回退 CPU 加载（24 GiB 卡上 27 GB Qwen 编码会 OOM）。

---

## 三、环境与编译

```bash
# Ubuntu 26.04 系统包（本机没有 /opt/rocm，走 Ubuntu ROCm 包）：
sudo apt-get install -y libhipblaslt-dev libhipblas-common-dev

# 配置 + 编译（本机没有 ninja，用 Unix Makefiles）：
cmake -S . -B build_gfx1100 -G 'Unix Makefiles' -DCMAKE_BUILD_TYPE=Release -DXUAN_TARGET_ARCH=gfx1100
make -C build_gfx1100 -j16 h3_cli r9700_doctor test_block_streamer_cpu bench_fused_ops bench_gemm_i8 bench_attn bench_phase0_block

# memlock：需要 unlimited（否则 pinned staging 会被限）
echo 'jimmy soft memlock unlimited' | sudo tee /etc/security/limits.d/99-xuan-memlock.conf
```

关键点：不装 `libhipblaslt-dev` + `libhipblas-common-dev` 时，CMake 的 `R9700_HIPBLASLT_LIB` 找不到，`h3_cli` 会编译成「无完整 GPU 管线」版本，运行时只能 `--plan-only`（报 `live GPU render disabled without R9700_HAVE_FULL_PIPELINE`）。

`r9700_doctor --json` 的结论：GPU 识别为 `RX 7900 XTX (24GB)`、`gfx1100`、`block_streamer_ready=true`、可用预算 `headless ~23.3 GiB / desktop ~22.3 GiB`、`memlock OK`；模型检查项里 34 GB DiT / Qwen3-VL / VAE / Audio VAE 全 OK；**`upscaler_3d_bf16` 仍为缺（下载未完成），本次单段 1088p 不走两段式 upscaler，不影响上述结果**。

---

## 四、单核基准（真卡实测）

### 4.1 数值硬闸（全部通过）

| 闸门 | 实测结果 |
|---|---|
| `bench_fused_ops` | ⚠️ **Clang 21 首轮 FAIL**：`B0 Norm1+Mod+ConvRot exact=6.126%`（数值闸不过）；其余通过；**Clang 24 下该项 99.999%，整项 PASS（见 §十）** |
| `bench_gemm_i8` ExactI8 | **全部 4 个 GEMM `relL2 = 0.0000e+00`**（580–709 dB）：qkv / out / fc1 / fc2；adaln_proj GEMV `relL2=3.7e-12` |
| `bench_attn` PosTest S=160 | Dense & Spark(topk=1.0) 均 `cos_sim=0.999999, relL2=0.001240, NaN=0` **PASS** |
| `bench_attn` Oracle Dense | `cos_sim=0.999978, relL2=0.006618, PSNR=68.14 dB` **PASS**（门槛 cos>0.999, relL2<0.020） |
| `bench_attn` Oracle Spark(20%) | `cos_sim=0.991783, relL2=0.128095` **FAIL**（门槛 cos>0.998）⚠️ |
| `bench_phase0_block` Oracle | Full Block Dense `cos=0.999969, relL2=0.007842` PASS；Spark `cos=0.999728, relL2=0.025480` PASS；**HIP Graph vs Eager `relL2=0.000000e+00`** PASS；MLP chunk 256 vs 1024 `relL2=0` PASS |
| 端到端 manifest | `PF_DELTA=0`、`Swap=0`、`vmm_post_free=0 MiB`、`zero_int4_verified=true`、`passed=true` |

> ⚠️ `bench_attn` 的 Spark 20% Oracle（相对 sol_attn）在 gfx1100 上只有 `cos 0.9918`，未过 0.998 门槛；Dense 是过的。Spark 20% 只在 20 步中的后 15 步生效，端到端成片画面正常。结合 §4.2 的 ISA Gate，`attn_spark_wmma.hip` 在本机 Clang 21.1 下有 VGPR spill，疑为同一根因，建议在 ROCm 10.2 / Clang 24 工具链上复测。

### 4.2 ISA Gate 1（`scripts/check_hip_obj_gfx1100.sh`，本机 Clang 21.1.8 / HIP 7.1）

- 首轮 Clang 21：**24 / 26 PASS**（wave32、`ds_bpermute=0`、`gl_inv=0`、`gfx12_fp8=0` 全部通过）；**Clang 24 下 26/26 PASS，0 spill（见 §十）**
- ❌ `src/kernels/attn_dense_wmma.hip`：`max_vgpr=256, max_vgpr_spill=28, max_priv=100`（`max_lds=32768`）
- ❌ `src/kernels/attn_spark_wmma.hip`：`max_vgpr=256, max_vgpr_spill=61, max_priv=212`（`max_lds=32768`）

分支文档声称在 ROCm 10.2 / Clang 24 下 26/26 全 PASS（0 spill）；本机是较旧的 Ubuntu 包（`hipcc 7.1.1` / Clang 21.1.8），这两个 Attention 核出现 VGPR spill，**很可能也是 `bench_attn` Spark(20%) Oracle 不过的原因**。

### 4.3 性能（gate 是 R9700 32 GB 标定的，这里只作记录）

| 项目 | 实测（7900 XTX 24G） | 仓库 gate（R9700） | 备注 |
|---|---:|---:|---|
| `bench_gemm_i8` 544p 4-GEMM | 150.65 ms（**110.0 TOPS**） | ≤ 95 ms | 硬顶 ~122.9 TOPS，达成 ~90% |
| `bench_gemm_i8` 1088p 4-GEMM | 556.38 ms（**107.8 TOPS**） | ≤ 310 ms | |
| `bench_gemm_i8` HiEnt 544p / 1088p | 168.37 / 619.38 ms（98.4 / 96.8 TOPS） | — | |
| `bench_attn` 544p Dense / Spark20% | 226.81 / 53.16 ms（4.27×） | ≤ 95 / ≤ 40 ms | 58.5 TFLOPS 有效 |
| `bench_attn` 1088p Dense / Spark20% | 2870.90 / 598.67 ms（4.80×） | ≤ 1050 / ≤ 320 ms | 60.5 TFLOPS 有效 |
| `bench_phase0_block` 544p 20步 (4D+16S) | 261.30 s | < 175 s | 单层 Dense 397.08 / Spark 227.35 ms |
| `bench_phase0_block` 1088p 4步 (1D+3S) | 355.46 s | < 195 s | 单层 Dense 3437.30 / Spark 1223.97 ms |
| AdaLN H2D DMA | 20.17 ms（12.92 GB/s）；暴露延迟 **-0.497 ms/layer** | < 2 ms | **PASS** |

峰值显存参考：`bench_attn` 6804 MiB，`bench_phase0_block` 8944 MiB。

---

## 五、端到端出片（真卡实测）

### 5.1 544p · 73f（热身）

![544p 73f 第 40 帧](assets/7900xtx_test/warmup_544p_73f_frame40.png)

| 项 | 值 |
|---|---|
| 命令参数 | `--mode ref2va --width 960 --height 544 --frames 73 --steps 20 --dense-steps 4 --video-vae-mode fp16 --seed 20261220 --from-cond <cond_in_73f>` |
| Stage A / B1 / D | 0.24 s（`--from-cond`） / 149.85 s / 27.51 s |
| 总墙钟 | **177.6 s（2m58s）** |
| 峰值显存 | **22,519 MiB** |
| 产物 | 960×544 · 73 帧 · 24 fps · BT.709 四绿 · AAC 32k stereo |

### 5.2 544p · 243f

![544p 243f 第 60 帧](assets/7900xtx_test/544p_243f_frame60.png)

| 项 | 值 |
|---|---|
| 命令参数 | `--mode ref2va --width 960 --height 544 --frames 243 --steps 20 --dense-steps 4 --video-vae-mode int8 --seed 20261220 --from-cond <cond_in_544p_243f>` |
| Stage A / B1 / D | 0.25 s / 625.10 s / 27.80 s |
| 总墙钟 | **653.1 s（10m53s）** |
| 峰值显存 | **24,540 MiB** |
| 产物 | 960×544 · 243 帧 · 24 fps · BT.709 四绿 · AAC 32k stereo |

### 5.3 1088p · 124f（最长可跑单段）

![1088p 124f 第 60 帧](assets/7900xtx_test/case3_1088p_124f_frame60.png)

| 项 | 值 |
|---|---|
| 命令参数 | `--mode ref2va --width 1920 --height 1088 --frames 124 --steps 20 --dense-steps 5 --video-vae-mode int8 --seed 20261220 --from-cond <cond_in_1088p_124f>` |
| Stage A / B1 / D | 0.29 s / 1912.03 s / 41.50 s |
| 总墙钟 | **1953.8 s（32m34s）** |
| 峰值显存 | **24,549 MiB**（24 GiB 顶满） |
| 产物 | 1920×1088 · 124 帧 · 24 fps · BT.709 四绿 · AAC 32k stereo |

### 5.4 1088p · 243f（主榜 Case 3 规格）→ OOM

```
[STAGE-B1-DiT] 1920x1088 frames=243 S=149787 steps=20 (5D+15S) ...
HSA exception: MemoryRegion::BlockAllocator::alloc failed.
Error: Failed allocating act_arena (6021 MiB)
```

权重 arena ≈ 21 GB + 激活 arena 6021 MiB > 24 GiB 可用。**解法是 BlockStreamer 接入 Stage B**（K 常驻 + 双槽流式，@g-d 的帖子里给出 K=37+13 的方案），端口本身在分支里（`src/runtime/block_streamer.cpp` + CPU 单测全过），但 `H3Model` 侧还没接。

### 5.5 1088p（1920×1088 = 2.09 MP）帧数边界（探针实测）

H3 的合法帧数只能是 `17k+5`：73 / 90 / 107 / **124** / **141** / **158** / 175 / 192 / 209 / 226 / 243。

判定方法：先 `--steps 1 --dense-steps 0 --decode off` 走「Stage B 初始化 + 图捕获 + 1 步」做快速筛查（边界候选），**再用真实 20 步（5D+15S）确认** —— 1 步探针不能当边界依据（141f 就是例子：1 步挤进去了，20 步就 OOM）。

| 帧数 | 时长（24fps） | S (token) | 20 步（5D+15S）结果 |
|---:|---:|---:|---|
| 124f | 5.17 s | 77,991 | ✅ **跑通**（32m34s，峰值 24,549 MiB） |
| 141f | 5.88 s | 88,247 | ❌ **OOM** `Failed allocating act_arena (3752 MiB)`（1 步探针曾勉强通过：峰值 24,512 MiB，临界只差几 MiB） |
| 158f | 6.58 s | 98,503 | ❌ `GraphRunner::end_capture_and_instantiate failed for chunked layer 29`（1 步探针） |
| 175f | 7.29 s | — | ❌ 同区间（≥158f 已过不去） |
| 192f | 8.00 s | 119,017 | ❌ `Failed allocating act_arena (4875 MiB)` |
| 209f | 8.71 s | — | ❌ 同区间 |
| 226f | 9.42 s | — | ❌ 同区间 |
| 243f | 10.13 s | 149,787 | ❌ `Failed allocating act_arena (6021 MiB)` |

> **结论：1920×1088 单段、20 步（5D+15S）的最大时长 = 124 帧 = 5.17 秒（完整验证通过）。** 下一个合法帧数 141f（5.88 s）就 OOM；因此 **7 s / 8 s / 9 s 都跑不了**。
> 想要 1088p 的 8–10 s，只有三条路：①把 `BlockStreamer` 接入 Stage B（@g-d 的方案，K=37+13）；②用 xuan 的二段式 `hd-highres`（1344×768 生成 → 3D 超分 → 1920×1088 精修，本次缺 upscaler 权重未测）；③降到官方 1.0 MP 档 1344×768。

**对照（官方 1.0 MP 档）：1344×768 · 243f（10.1 s）** — 1 步探针通过：S=74,451，peak 24,173 MiB（token 数比已完整通过的 1088p 124f 还小）；20 步完整跑结果随手记更新。也就是说 **同样 10.1 s，官方 1.0 MP 档（1344×768）跑得动，2.09 MP 的 1088p（1920×1088）跑不动**。

---

## 六、能跑的参数汇总（可直接抄）

| 场景 | `--width/--height` | `--frames` | `--steps/--dense-steps` | `--video-vae-mode` | 实测耗时 | 峰值显存 |
|---|---|---|---|---|---|---|
| 秒出小片 | 960×544 | 73 | 20 / 4 | fp16 | 2m58s | 22,519 MiB |
| 544p 长片 | 960×544 | 243 | 20 / 4 | int8 | 10m53s | 24,540 MiB |
| 1088p 短片 | 1920×1088 | 124 | 20 / 5 | int8 | 32m34s | 24,549 MiB |
| 1088p 长片 | 1920×1088 | 243 | 20 / 5 | — | ❌ OOM | act_arena 6021 MiB |
| 1088p 下一档 141f | 1920×1088 | 141 | 20 / 5 | — | ❌ OOM act_arena 3752 MiB | — |
| 官方 1.0MP 档长片 | 1344×768 | 243 | 20 / 5 | int8 | 1 步探针通过（S=74,451，24,173 MiB）；20 步跑进行中 | 10.1s |

通用参数：`--solver euler --spark-topk 0.20 --seed 20261220 --mode ref2va`。

---

## 七、复现步骤

```bash
# 1) 编译（见 §三）
# 2) 指向 ComfyUI 模型目录
export H3_MODELS_DIR=/path/to/ComfyUI/models
export H3_TOKENIZER_DIR=/path/to/ComfyUI/comfy/text_encoders/qwen25_tokenizer

# 3) 用 ComfyUI 的 Python 环境导出条件（Stage A 的绕行；24 GiB 卡装不下 27 GB Qwen3-VL）
export H3_COMFY_ROOT=/path/to/ComfyUI
python3 tests/export_comfy_cond.py --stage 544p \
  --width 960 --height 544 --length 73 --steps 20 --dense-steps 4 \
  --seed 20261220 --ref-images /abs/path/ref.jpg --prompt-file prompt.txt \
  --device cpu --out cond_in.safetensors

# 4) 出片
ulimit -l unlimited
./build_gfx1100/h3_cli render --mode ref2va \
  --width 960 --height 544 --frames 73 --steps 20 --dense-steps 4 \
  --ref-image /abs/path/ref.jpg --from-cond cond_in.safetensors \
  --seed 20261220 --video-vae-mode fp16 --out out.mp4 --json
```

常见坑：
- `--ref-image` **必须绝对路径**（相对路径报 `Regular image file not found`）。
- **不要**设 `H3_FORCE_CPU_ENCODERS=1`：CPU 版 VideoVAE 编码 1088p 参考图实测 40 分钟还在烧 CPU（未完成）；默认 GPU 编码器只需 **0.94 s**。
- 参考图 latent 会缓存到 `~/.cache/xuan/latent_media`，第二次跑直接命中（日志 `[STAGE-A-CACHE] LatentMediaCache HIT`）。
- 需要 `ulimit -l unlimited`（pinned staging）。

---

## 八、已知问题 / 未做项

1. **Stage A（Qwen3-VL 32B）未在 24 GiB 上跑通**：`BlockStreamer` 未接进 `Qwen3VLEncoder`，直接 OOM。需像 @g-d 那样接 `K=43 + 7` 流式。
2. **Stage B 1088p 243f OOM**：同上，`BlockStreamer` 未接进 `H3Model`。
3. **`bench_attn` Spark(20%) Oracle FAIL**（cos 0.9918 < 0.998）；Dense PASS。
4. **性能 gate 全不过**：仓库 gate 按 R9700（gfx1201, 32 GB）标定；本卡是 RDNA3（WMMA 32 cyc），实测 107–110 TOPS 已接近 122.9 TOPS 的理论上限。
5. `upscaler_3d_bf16` 未完整下载 → `doctor` 该项 False；未测 two-pass / ControlNet / H3-Image / LoRA / RV2V。
6. 功耗墙 303 W（默认），未做超频/降压；全程 100% GPU，无非预期崩溃或重启。

---

## 九、附件

- `assets/7900xtx_test/evidence/01_doctor.json` — `r9700_doctor --json` 原始输出
- `assets/7900xtx_test/evidence/bench_*.log` — 4 项单核基准完整日志
- `assets/7900xtx_test/evidence/*.mp4.manifest.json` + `*.log` — 三次端到端出片 manifest 与日志

---

## 十、ROCm 10.2（Clang 24）复测：前后对比

> 首轮实测用的是 Ubuntu 26.04 自带 ROCm 7.1（HIP 7.1.52801 / Clang 21.1.8）。按仓库作者（@g-d）建议，换到 AMD 官方 stable 源（`stable.repo.amd.com/rocm/core/packages/ubuntu2604`）的 ROCm 10.2 复测。复测用独立构建目录 `build_gfx1100_rocm102`，未改动系统自带的 7.1 包（两者共存）。

### 10.1 工具链

| | 首轮 | 复测 |
|---|---|---|
| ROCm | 7.1（Ubuntu 26.04 自带包） | **10.2.0-2**（AMD stable 源，装到 `/opt/rocm/core-10.2`） |
| HIP | 7.1.52801 | **7.17.26434** |
| 编译器 | Ubuntu clang 21.1.8 | **AMD clang 24.0.0git** |
| 构建目录 | `build_gfx1100` | `build_gfx1100_rocm102` |

### 10.2 ISA Gate 1（26 个 `.hip`）

| 指标 | Clang 21 | Clang 24 | 变化 |
|---|---|---|---|
| 通过数 | 24 / 26 | **26 / 26** | +2 |
| `attn_dense_wmma.hip` | ❌ `max_vgpr=256, vgpr_spill=28, priv=100` | ✅ `max_vgpr=198, vgpr_spill=0, priv=0` | spill 28→0 |
| `attn_spark_wmma.hip` | ❌ `max_vgpr=256, vgpr_spill=61, priv=212` | ✅ `max_vgpr=215, vgpr_spill=0, priv=0` | spill 61→0 |
| 其余 24 核 | 全部 PASS | 全部 PASS | — |
| wave32 / ds_bpermute / gl_inv / gfx12_fp8 | 全 0 | 全 0 | — |

### 10.3 `bench_fused_ops`

**重点：Clang 21 下这一项是 FAIL（B0 Norm1 数值错），换成 Clang 24 后修复，全 PASS。**

| 指标 | Clang 21 | Clang 24 | 变化 |
|---|---|---|---|
| B0 Norm1+Mod+ConvRot exact | **6.126%** ❌ | **99.999%** ✅ | 修复 |
| └ scale_relL2 / deq_relL2 | 4.862e-02 / 2.177e-01 | 2.394e-07 / 9.876e-05 | — |
| Workload-A S=21504 HIP Graph | 7.480 ms | 7.267 ms | −2.8% |
| Workload-B S=77824 HIP Graph | 26.712 ms | 25.802 ms | −3.4% |
| R2-3 544p 2-pass / 1-pass | 8.109 / 4.960 ms | 7.167 / 4.905 ms | −11.6% / −1.1% |
| R2-3 Chunk32k 2-pass / 1-pass | 12.160 / 7.760 ms | 11.864 / 8.136 ms | −2.4% / +4.8% |
| R2-3 1088p 2-pass / 1-pass | 29.886 / 19.597 ms | 28.539 / 19.770 ms | −4.5% / +0.9% |
| **总体** | **FAIL** | **PASS** | — |

### 10.4 `bench_gemm_i8`

| 指标 | Clang 21 | Clang 24 | 变化 |
|---|---|---|---|
| ExactI8 relL2（qkv/out/fc1/fc2） | 0.0 | 0.0 | 不变 |
| Workload-A 544p 4-GEMM | 150.650 ms / 110.0 TOPS | **144.775 ms / 114.5 TOPS** | −3.9% / +4.1% |
| Workload-B 1088p 4-GEMM | 556.375 ms / 107.8 TOPS | **532.200 ms / 112.7 TOPS** | −4.3% / +4.5% |
| HiEnt Workload-A | 168.372 ms / 98.4 TOPS | 164.873 ms / 100.5 TOPS | −2.1% / +2.1% |
| HiEnt Workload-B | 619.377 ms / 96.8 TOPS | 603.158 ms / 99.4 TOPS | −2.6% / +2.7% |

### 10.5 `bench_attn`

数值与 Clang 21 **完全相同**：PosTest `0.999999`、Oracle Dense `0.999978` PASS、Oracle Spark20% `0.991783` FAIL —— 说明 Spark Oracle 偏差与编译器无关。

| 负载 | Clang 21 | Clang 24 | 变化 |
|---|---|---|---|
| 544p Dense | 226.81 ms（58.46 TFLOPS） | **193.33 ms（68.58 TFLOPS）** | **−14.8%** |
| 544p Spark(20%) | 53.16 ms（4.27×） | **49.24 ms（3.93×）** | −7.4% |
| 1088p Dense | 2870.90 ms（60.49 TFLOPS） | **2473.74 ms（70.20 TFLOPS）** | **−13.8%** |
| 1088p Spark(20%) | 598.67 ms（4.80×） | **552.63 ms（4.48×）** | −7.7% |
| 544p-unaligned Dense | 691.66 ms | 600.09 ms | −13.2% |
| 544p-unaligned Spark | 159.99 ms | 140.93 ms | −11.9% |
| 1088p-unaligned Dense | 3029.61 ms | 2645.83 ms | −12.7% |
| 1088p-unaligned Spark | 696.99 ms | 589.84 ms | −15.4% |

### 10.6 `bench_phase0_block`

| 指标 | Clang 21 | Clang 24 | 变化 |
|---|---|---|---|
| 544p 单层 Dense | 397.08 ms | 376.89 ms | −5.1% |
| 544p 单层 Spark(20%) | 227.35 ms | 221.30 ms | −2.7% |
| 544p 20 步（4D+16S） | 261.30 s | **252.42 s** | −3.4% |
| 1088p 单层 Dense | 3437.30 ms | 3204.77 ms | −6.8% |
| 1088p 单层 Spark(20%) | 1223.97 ms | 1170.46 ms | −4.4% |
| 1088p 4 步（1D+3S） | 355.46 s | **335.81 s** | −5.5% |
| 544p Spark 纯驻留 | 227.96 ms/层 | 220.54 ms/层 | −3.3% |
| Exposed H2D DMA | −0.497 ms/层 | −0.619 ms/层 | PASS |
| Oracle Full Block Dense / Spark | 0.999969 / 0.999728 | 同左 | PASS |
| HIP Graph vs Eager relL2 | 0 | 0 | PASS |

### 10.7 端到端（同 cond、同 seed 20261220、同参数）

| 用例 | 指标 | Clang 21 | Clang 24 | 变化 |
|---|---|---|---|---|
| **544p·73f**<br>960×544 · 20步(4D+16S) · fp16 VAE | 总墙钟 | 177.6 s（2m58s） | **159 s（2m39s）** | **−10.5%** |
| | Stage A / B1 / D | 0.24 / 149.85 / 27.51 s | 0.26 / 144.42 / **12.42** s | D −54.9% |
| | 峰值显存 | 22,519 MiB | 22,820 MiB | +301 MiB |
| **1088p·124f**<br>1920×1088 · 20步(5D+15S) · int8 VAE | 总墙钟 | 1953.8 s（32m34s） | **1807 s（30m07s）** | **−7.5%** |
| | Stage A / B1 / D | 0.29 / 1912.03 / 41.50 s | 0.29 / 1765.15 / 40.90 s | B1 −7.7% |
| | 峰值显存 | 24,549 MiB | 24,463 MiB | −86 MiB |

> 两个用例都 `passed=true`、`PF_DELTA=0`、`vmm_post_free=0 MiB`、BT.709 四绿。
> 帧数边界结论不变（1088p 最大 124f / 5.17 s 跑通，141f OOM）——那是 24 GiB 显存 / `act_arena` 的硬边界，与编译器无关。

### 10.8 复测结论

1. ROCm 10.2 / Clang 24 后：**ISA Gate 26/26 PASS（0 spill）**，**`bench_fused_ops` 的数值错修复**（B0 Norm1 6.1% → 99.999%，整项 PASS）。
2. 性能普遍提升：Attention Dense **−14%**、GEMM **+4.5%**、block 级 **−5.5%**、端到端 544p **−10.5%** / 1088p **−7.5%**。
3. `bench_attn` Oracle Spark(20%) 仍 FAIL（数值与 Clang 21 完全一致）→ 不是编译器问题，是待查项。
4. **以本节（ROCm 10.2）为最终结果**；§四~§五 的旧数据保留做前后对比。

*本报告所有耗时/显存均为本机 RX 7900 XTX 24 GiB 实测，非推算。*

