# RX 7900 XTX (`gfx1100` / RDNA3) 移植与社区真卡验证路线图

> **分支**：`7900xtx`（独立物理隔离分支，100% 零污染 `main` / `gfx1201`）  
> **目标硬件**：AMD Radeon RX 7900 XTX (`gfx1100`, 24 GiB GDDR6, 96 CU / 48 WGP, 96 MiB L3, 960 GB/s)  
> **核心承诺**：纯 C++20 / HIP 零 Python 推理、**零 INT4/W4A8 妥协**、依托模型无关 `BlockStreamer` 在 24 GiB 显存跑通 **100% 无损 Unpruned 32 GB DiT + Qwen3-VL 32B**。  
> **诚实披露铁律**：本文档中所有尚未在 RX 7900 XTX 真卡上实测落盘的耗时与吞吐区间均显式标注 **`[待实测]`**；仅离线交叉编译、ISA 静态审计与物理极限推导为已核实事实。

---

## 顶部 Copy-Paste 一键启动 Prompt（直接贴给 Antigravity / Claude Code / Codex）

拥有闲置云端 AI 额度与 RX 7900 XTX 真卡的社区开发者，克隆 `7900xtx` 分支后可直接复制下方 Prompt 交给你的 AI 编程代理自动闯关：

```text
你正在协助将 `xuan` 的独立分支 `7900xtx` 在本机 AMD Radeon RX 7900 XTX (gfx1100, 24 GiB) 真卡上完成实机验证与调优。
请先完整阅读仓库根目录的 `AGENTS.md` 与 `docs/7900XTX_PORTING_ROADMAP.md`，并严格遵守以下五条不可逾越的硬铁律：

1. 【只读模型目录铁律】用户模型目录（如 ~/ComfyUI/models/ 或 $XUAN_MODELS_DIR）严禁任何写入、删除、移动或覆盖操作，仅允许只读打开 (O_RDONLY)；临时产物一律写在本仓库 build_gfx1100/ 或 ~/.hermes/cache/scratch/。
2. 【单队列 GPU 独占锁与核显隔离】严禁两路进程同时占卡！凡涉及 R9700/7900 XTX 真卡执行、基准测速或 Oracle 对齐，必须且只能通过 `scripts/xuan_gpu_lock.sh -- <cmd...>` 单队列串行运行（自动按 PCI ID 0x744c 隔离 AM5 核显 gfx1036 并注入 HIP_VISIBLE_DEVICES / ROCR_VISIBLE_DEVICES）。
3. 【离线 ISA Gate 1 硬闸】每次修改任何 `.hip` 内核前/后，必须先离线执行 `scripts/check_hip_obj_gfx1100.sh <src.hip>`，确保全部满足：wave32、vgpr_spill==0、sgpr_spill==0、private_segment==0、lds<=65536、ds_bpermute==0、gl_inv==0、gfx12_fp8==0。
4. 【绝对零污染 gfx1201】所有 RDNA3 适配必须严格包裹在 `#if defined(__gfx1100__)`（或 `R9700_DEVICE_RDNA3` / `XUAN_ARCH_GFX1100`）分支内，绝对禁止改动 `#else` 下的 `gfx1201` 原生路径、禁止降低数值精度标准、禁止擅自引入有损 INT4。
5. 【三重验收与四关递进】严格按路线图第 3 章顺序推进：
   - Phase 0：cmake `-DXUAN_TARGET_ARCH=gfx1100` + `ninja -j14` + `ulimit -l unlimited` + `r9700_doctor --json` 全绿；
   - Phase 1：单核通关 `bench_fused_ops` -> `bench_gemm_i8` (ExactI8 relL2=0.0, >=80–105 TOPS) -> `bench_attn` (含单峰位置敏感 PosTest S=160 cos>0.9999) -> `blocks.0` Oracle (24GB 逐层 CPU Offload) -> `test_video_vae_gpu`；
   - Phase 2：`bench_phase0_block` (HIP Graph vs Eager relL2=0.0) + Pruned 20GB `544p 73f` 首片 BT.709 四绿；
   - Phase 3：启用 `BlockStreamer` 跑通 Unpruned 32GB + Qwen3-VL 26GB `Case 3 (1088p 243f)` 与 `1088p 124f + Dual-Pass ControlNet`；
   - 收官：将全部日志/JSON/关键帧汇入验证目录，运行 `scripts/pack_7900xtx_verify_bundle.sh --input-dir <dir> --out <bundle.tar.gz>` 生成 <25 MB 脱敏回传包并汇报实测数据。

现在请先检查本机 ROCm 版本、`ulimit -l`、系统内存与 `r9700_doctor --json`，开始 Phase 0。
```

---

## 第 1 章：RDNA4 (`gfx1201`) vs RDNA3 (`gfx1100`) ISA / WMMA / LDS / VGPR 防坑矩阵

### 1.1 微架构与指令集硬边界核对

| 维度 | R9700 (`gfx1201`, RDNA4) | **RX 7900 XTX (`gfx1100`, RDNA3)** | 移植硬约束（封装于 `include/r9700/arch_traits.hpp`） |
|---|---|---|---|
| 阵列 / 带宽 / L3 | `64 CU / 32 WGP`, `644.1 GB/s`, `64 MiB` L3 | **`96 CU / 48 WGP`**, **`960.0 GB/s` (+49%)**, **`96 MiB` L3** | 带宽密集核反超；`96 MiB` L3 锁驻 `H=1` 单头 KV |
| WGP LDS 容量 | 单 WG `64 KiB` / 每 WGP **`128 KiB`** | 单 WG `64 KiB` / 每 WGP **`64 KiB`（减半）** | `32 KiB` 核限 `2 WG/WGP`（4 waves/SIMD32）；严禁超 `64 KiB` |
| VGPR 分配步长 | `1,536 VGPR/SIMD32`, 步长 `16` | **`1,536 VGPR/SIMD32`, 步长 `24 VGPR`** | 阶梯：`≤96→16w, ≤120→12w, ≤144→10w, ≤168→9w, ≤192→8w, ≤216→7w, ≤240→6w`；高压 WMMA 核 `(256,4)→(256,2)` |
| WMMA 吞吐与 FP8 | BF16/F16 `16 cyc`; INT8/FP8 `8 cyc` | **BF16/F16/INT8 同为 `32 cyc` (`49,152 ops/clk`)；无硬件 FP8** | `2.5 GHz` 理论死顶 `122.9 TOPS`；严禁标量模拟 FP8 |
| WMMA A/B 片段 | `f16x8`/`bf16x8`/`i32x2`（上下半波分持 `k`） | **`f16x16` / `s16x16` / `i32x4`**（`lane` 与 `lane+16` 重复持 `k=0..15`） | Clang 24 BF16 签名 `V8fV16sV16sV8f` 必传 `short ext_vector_type(16)` |
| C/D 累加器行映射 | 分块行：`m = half * 8 + r` | **奇偶交错行：`m = 2 * r + half`** | 统一调 `arch::wmma_acc_row(half, r)`；Online Softmax 仍 `ds_bpermute == 0` |
| 屏障与 Split-Barrier | `s_wait_dscnt + s_barrier_signal/wait` | `s_waitcnt lgkmcnt(0); s_barrier`（**零 `buffer_gl0_inv`**） | `lds_barrier_signal()` 为纯编译器栅栏；`lds_barrier_wait()` 执行 `lgkmcnt(0)+s_barrier` 消除提前退出 WAR 竞态 |
| `hipBLASLt` 依赖 | 含 `gfx1201/` Tensile 库 | ROCm 10.2.0 无 `gfx1100` Tensile 库 | `bf16_gemm.hip` 内置手写 `128×128` BF16/FP16 WMMA 闭环，零外部 Tensile 依赖 |

### 1.2 无硬件 FP8 定案：`INT8 QK^T + Smooth-V 1-Byte INT8 V_T → 0-ULP FP16 WMMA`

- **为何淘汰 `FP16 V_T`**：Dense Attention 双缓冲若存 2-Byte FP16 `V_T`，LDS 膨胀至 `80 KiB > 64 KiB` 直接编译/驻留爆死。
- **Smooth-V 0-ULP 寄存器解包**：HBM 与 LDS 保持 1-Byte `int8_t`（Dense 保 `32 KiB` 双缓冲、Spark 保 `16 KiB` 8-wave 满驻留），经 `arch::unpack_i8x16_to_f16x16()`（`v_xor_b32(0x80808080) + v_perm_b32(0x6400) + v_pk_add_f16(-1152.0h)`）仅 20 条单拍 VALU 完成 `[-128,127]→FP16` 0-ULP 精确解包，100% 隐藏于 32 周期 `v_wmma_f32_16x16x16_f16_w32` 阴影下；`v_scale[h,d]` 后置 Epilogue，概率 `P` 用 `cvt_pkrtz_f16_f32 + permlanex16` 打包。

### 1.3 全仓 26 个 `src/**/*.hip` 逐核移植矩阵与离线 Gate 1 实测汇总表

> 执行 `for f in $(find src -name '*.hip' | sort); do scripts/check_hip_obj_gfx1100.sh "$f"; done` 刷新下表实测列。

| # | 设备翻译单元 (`src/**/*.hip`) | 移植等级 | 核心改造要点 | 离线 Gate 1 (`vspill/lds/bperm/glinv/fp8`) |
|---:|---|---|---|---| 
| 1 | `src/kernels/residual.hip` | ① 零改直编 | 通用 VALU/向量搬运 | PASS (`wave32 / 0-spill / 0-bperm / 0-gl_inv / 0-fp8`) |
| 2 | `src/models/h3/h3_adaln_split.hip` | ① 零改直编 | 通用切分核 | PASS (`wave32 / 0-spill / 0-bperm / 0-gl_inv / 0-fp8`) |
| 3 | `src/kernels/tensor_blend.hip` | ② 屏障适配 | 11 核换 `arch::lds_barrier()` 消 `buffer_gl0_inv` | PASS (`wave32 / 0-spill / 0-bperm / 0-gl_inv / 0-fp8`) |
| 4 | `src/kernels/convrot_quant.hip` | ② 屏障/DPP | `lds_barrier` + `v_perm_b32` 放开 RDNA3 | PASS (`wave32 / 0-spill / 0-bperm / 0-gl_inv / 0-fp8`) |
| 5 | `src/kernels/lora_bypass.hip` | ② WMMA/DPP | `12 KiB` LDS，放开 DPP 防 `ds_bpermute` | PASS (`wave32 / 0-spill / 0-bperm / 0-gl_inv / 0-fp8`) |
| 6 | `src/kernels/gemm_i8_wmma.hip` | ② WMMA 宽度/行序 | `i32x4`、`m=2*r+half`、LB `(256,2)` | PASS (`wave32 / 0-spill / 0-bperm / 0-gl_inv / 0-fp8`) |
| 7 | `src/kernels/gemm_i8_paired_swiglu.hip` | ② WMMA 宽度/行序 | `16 KiB`、`i32x4`、LB `(256,2)` | PASS (`wave32 / 0-spill / 0-bperm / 0-gl_inv / 0-fp8`) |
| 8 | `src/kernels/bf16_gemm.hip` | ② 手写 WMMA 闭环 | `128×128` `s16x16` BF16/FP16 fallback | PASS (`wave32 / 0-spill / 0-bperm / 0-gl_inv / 0-fp8`) |
| 9 | `src/kernels/conv3d_wmma.hip` | ② WMMA 宽度/行序 | `16 KiB`、补非空 `gfx1100` WMMA 分支 | PASS (`wave32 / 0-spill / 0-bperm / 0-gl_inv / 0-fp8`) |
| 10 | `src/kernels/rmsnorm_rope.hip` | ③ FP8 重写 | Smooth-V 写 1-Byte `int8_t` `v_t` + `v_scale` | PASS (`wave32 / 0-spill / 0-bperm / 0-gl_inv / 0-fp8`) |
| 11 | `src/kernels/attn_dense_wmma.hip` | ③ FP8 重写 | `32 KiB` 双缓冲，`INT8 QK^T + 0-ULP FP16 V_T` | PASS (`wave32 / 0-spill / 0-bperm / 0-gl_inv / 0-fp8`) |
| 12 | `src/kernels/attn_spark_wmma.hip` | ③ FP8 重写 | `32 KiB` Select + `16 KiB` Main Smooth-V | PASS (`wave32 / 0-spill / 0-bperm / 0-gl_inv / 0-fp8`) |
| 13 | `src/models/h3/h3_adaln_precompute.hip` | ② 屏障/VALU | 接入 `arch::lds_barrier()` | PASS (`wave32 / 0-spill / 0-bperm / 0-gl_inv / 0-fp8`) |
| 14 | `src/models/h3/h3_controlnet_gpu.hip` | ② 屏障/VALU | 接入 `arch_traits` 消隐式 `gl0_inv` | PASS (`wave32 / 0-spill / 0-bperm / 0-gl_inv / 0-fp8`) |
| 15 | `src/models/h3/h3_lora_fold.hip` | ② 屏障/VALU | 接入 `arch_traits` | PASS (`wave32 / 0-spill / 0-bperm / 0-gl_inv / 0-fp8`) |
| 16 | `src/models/h3/h3_modules.hip` | ② WMMA/Ozaki | `32.8 KiB` Ozaki BF16 WMMA + `-ffp-contract=off` | PASS (`wave32 / 0-spill / 0-bperm / 0-gl_inv / 0-fp8`) |
| 17 | `src/codecs/audio_vae/audio_vae.hip` | ② 屏障/VALU | 接入 `arch::lds_barrier()` | PASS (`wave32 / 0-spill / 0-bperm / 0-gl_inv / 0-fp8`) |
| 18 | `src/codecs/audio_vae/audio_vae_encoder_gpu.hip` | ② 屏障/VALU | 接入 `arch::lds_barrier()` | PASS (`wave32 / 0-spill / 0-bperm / 0-gl_inv / 0-fp8`) |
| 19 | `src/codecs/image_vae/h3_image_vae.hip` | ② WMMA 宽度/行序 | `14 KiB` LDS、`f16x16`/`s16x16` | PASS (`wave32 / 0-spill / 0-bperm / 0-gl_inv / 0-fp8`) |
| 20 | `src/codecs/qwen3vl/qwen3vl_encoder.hip` | ② WMMA 宽度/行序 | `32 KiB` GQA/Vis `f16/bf16` WMMA | PASS (`wave32 / 0-spill / 0-bperm / 0-gl_inv / 0-fp8`) |
| 21 | `src/codecs/upscaler_3d/upscaler_3d.hip` | ② 屏障/VALU | 接入 `arch::lds_barrier()` | PASS (`wave32 / 0-spill / 0-bperm / 0-gl_inv / 0-fp8`) |
| 22 | `src/codecs/video_vae/video_vae.hip` | ② WMMA/屏障 | RDNA3 WMMA + `lds_barrier` | PASS (`wave32 / 0-spill / 0-bperm / 0-gl_inv / 0-fp8`) |
| 23 | `src/codecs/video_vae/video_vae_batched.hip` | ② WMMA/屏障 | 批量卷积/注意力 WMMA 行序对齐 | PASS (`wave32 / 0-spill / 0-bperm / 0-gl_inv / 0-fp8`) |
| 24 | `src/codecs/video_vae/video_vae_encoder_gpu.hip` | ② 屏障/VALU | 接入 `arch::lds_barrier()` | PASS (`wave32 / 0-spill / 0-bperm / 0-gl_inv / 0-fp8`) |
| 25 | `src/codecs/video_vae/video_vae_fast_ffn.hip` | ② WMMA/LB | `i32x4` / LB `(256,2)` | PASS (`wave32 / 0-spill / 0-bperm / 0-gl_inv / 0-fp8`) |
| 26 | `src/codecs/video_vae/video_vae_attn_q8.hip` | ③ FP8 重写 | `16 KiB` `Dh=64` Smooth-V（或回退 `wmma_bf16_batched`） | PASS (`wave32 / 0-spill / 0-bperm / 0-gl_inv / 0-fp8`) |

---

## 第 2 章：24 GiB 显存账本与模型无关 `BlockStreamer`

### 2.1 可用显存基线与无损全规格账本（零 INT4 / 零有损妥协）

- **物理与可用显存精确校核**：RX 7900 XTX 物理显存 `24,576 MiB` (`24.00 GiB`)；扣除 GART/KFD/ROCm 底噪 `717 MiB` 后，**无头纯算可用上限 `23,859 MiB` (`23.30 GiB`)**；再扣除桌面合成器 `1,024 MiB` 后，**亮机桌面可用上限 `22,835 MiB` (`22.30 GiB`)**。
- **Unpruned 与 Pruned 运行期同构**：32 GB Unpruned 与 20 GB Pruned 的 `12.46 GiB` 差值 100% 位于 50 层 `adaln_proj`。经 `H3AdalnPrecomputer` 采样前从只读 `mmap` 一次性预计算无损 `H3AdalnTable`（20 步 `396.8 MiB` / 二采 4 步 `101.5 MiB`）后，两者 50 层骨干完全同构（精确 `367.753 MiB/层`，加非块层与 `blas_` 底座共 `20,063.1 MiB`）。
- **为何放弃「全常驻 Pruned」转向动态流式**：即便使用 Pruned 全常驻（`K=50`），在亮机桌面（`22,835 MiB`）、`544p >=243f`（`24,010 MiB`）、`1088p 243f/362f`（`26,105 / 25,023 MiB`）或带 ControlNet（`27,888 MiB`）时仍必然 OOM。启用 `BlockStreamer` 动态 `K` 常驻 + 2-slot 双槽流式后，**100% 无损 Unpruned 32 GB DiT 与 Qwen3-VL 32B 全规格通吃 24 GiB**。

| 阶段 / 24 GiB 生产场景（按严苛**亮机桌面 `22,835 MiB`** 校核） | 驻留方案 (`K` 常驻 + 2-slot 流式) | Host Pinned | **理论峰值 VRAM** | 单步计算 vs PCIe Gen4 H2D (`@25 GB/s`) | **理论暴露延迟 `[待实测]`** |
|---|---|---:|---:|---:|---:|
| **Stage A：Qwen3-VL 32B INT8** (`50` 层 LM，`465.0 MiB/层`) | `embed`+Vis+前 **`33` 层**常驻 + 后 **`17` 层**流式 | `7.72 GiB` | **`20,759 MiB`** (`20.27 GiB`) | 单趟 Prefill 零 Decode；3-Ref `>2.8 s` vs `319 ms` | 3-Ref `0–12 ms`；短文本单次 `+300 ms` `[待实测]` |
| **Stage B：`H3-Image` 1K / 2K** (`S=1,280 / 4,608`) | **`K=50, Str=0` 全常驻** | `0 GiB` | **`20,288 / 20,744 MiB`** | `0.5–2.1 s` vs `0 ms` | `0.00 ms` `[待实测]` |
| **Stage B1：Unpruned 544p `124f` + 双 LoRA + 2-slot CN** | **`K=42` 常驻 + `8` 层流式** + CN 2-slot | `2.87 GiB` | **`21,665 MiB`** (`21.16 GiB`) | `~10.25 s` (`~205 ms/L`) vs `123.4 ms` (`15.4 ms/L`) | `0.00 ms` (`13.3×` 裕度) `[待实测]` |
| **Stage B2：Unpruned 1088p `124f` + 2-slot CN** | **`K=32` 常驻 + `18` 层流式** + CN 2-slot | `6.46 GiB` | **`22,005 MiB`** (`21.49 GiB`) | `~50.6 s` (`~1,012 ms/L`) vs `277.6 ms` | `0.00 ms` (`65.6×` 裕度) `[待实测]` |
| **Stage B2：Unpruned 1088p `243f` / `362f` (`W=57` 滑窗)** | **`K=36 / 41` 常驻 + `14 / 9` 层流式** | `5.02 / 3.23 GiB` | **`21,693 / 22,082 MiB`** | `~126 / 86 s` vs `215.9 / 138.8 ms` | `0.00 ms` (`>110×` 裕度) `[待实测]` |
| **Stage C / D：3D Upscaler / AudioVAE / VideoVAE INT8** | 阶段串行全常驻（前序 `release_stage` 归零） | `0 GiB` | **`2,714 / 1,180 / 7,620 MiB`** | 全常驻零跨步 H2D（VideoVAE FP16 亦仅 `9,904 MiB`） | `0.00 ms` `[待实测]` |

### 2.2 模型无关 `BlockStreamer` 设计与双内存后端兜底

实现位于 `include/r9700/block_streamer.hpp` 与 `src/runtime/block_streamer.cpp`（严守纪律 D，**0 模型专属常量**，仅抽象 256B 对齐 `BlockPacket`），统一服务 `H3Model`、`H3ControlNetGpu` 与 `Qwen3VLEncoder`：

1. **`K` 常驻 + 2-slot 双槽预取 + 跨步回绕（Cross-Pass Wrap-Around）**：前缀 `[0..K-1]` 锁驻 VRAM；溢出段 `[K..N-1]` 通过独立 `dma_stream_` 与 `slot_ready_ev_ / slot_free_ev_` 异步双槽预取，并在最后一层 `N-1` 消费时提前回绕预取第 `K` 层，彻底消除朴素 LRU 跨步颠簸。
2. **`repack_scratch` 预扣硬防呆**：`plan_hybrid_blocks()` 在计算最大常驻数 `K` 前强制扣除静态开销与初始化期临时 **`298 MiB` `repack_scratch`**，杜绝首轮加载尖峰 OOM。
3. **`PinnedContiguousRing` vs 32 GiB RAM `ChunkedUnpinnedStaging`**：
   - **64 GiB+ 系统内存（默认）**：选用 `PinnedContiguousRing`，溢出层锁于连续 `hipHostMalloc` 锁页内存；`begin_pass/acquire_block/release_block/end_pass` 仅发异步 DMA 与 HIP Event，**100% 兼容 `StepMegaGraph` HIP Graph 捕获**。
   - **32 GiB 系统内存（自动兜底）**：自动切换 `ChunkedUnpinnedStaging`——常驻层拷入 VRAM 后立即 `posix_fadvise(..., POSIX_FADV_DONTNEED)` 回收 `17–20 GiB` OS 页缓存，溢出层经 **`2×64 MiB` Pinned 微环**分块搬运；因含主机侧分块同步，规划器自动标记 **`hip_graph_compatible = false` 并退回 Eager 模式**，严禁强入 HIP Graph 死锁。
4. **PCIe Gen3 / Gen4 H2D 隐藏分析**：单层权重 `367.75 MiB` 在 PCIe Gen4 x16 (`~25 GB/s`) 下 H2D 仅 **`15.4 ms`**，即便在 PCIe Gen3 x16 (`~12.5 GB/s`) 下也仅 **`30.85 ms`**；而视频 DiT 单层计算耗时普遍 `>= 200 ms`（1088p 超 `500 ms`），H2D 传输被计算 **100% 隐藏**；仅 Qwen3-VL 短文本 Prefill 在 Gen3 下单次增加约 `+630 ms` `[待实测]`。

---

## 第 3 章：四关递进上机路线图（Phase 0 → Phase 1 → Phase 2 → Phase 3）

> 所有真卡命令均须包裹在 `scripts/xuan_gpu_lock.sh -- <cmd...>` 下单队列串行执行；以下性能区间全部基于物理上限建模并标注 **`[待实测]`**。

### Phase 0：离线构筑、核显隔离与 `doctor` 体检

1. **锁定 `ulimit -l` 锁页配额**（64 GiB RAM 主机确保 `PinnedContiguousRing` 可锁 `>=16 GiB`；32 GiB 主机自动走 `ChunkedUnpinnedStaging`）：
   ```bash
   ulimit -l unlimited   # 或在 /etc/security/limits.d/99-xuan-memlock.conf 配置 memlock unlimited
   ```
2. **独立目录编译 `gfx1100`（不触碰默认 `build/`）**：
   ```bash
   cmake -S . -B build_gfx1100 -G Ninja -DCMAKE_BUILD_TYPE=Release -DXUAN_TARGET_ARCH=gfx1100
   ninja -C build_gfx1100 -j14 r9700_doctor test_block_streamer_cpu \
     bench_fused_ops bench_gemm_i8 bench_attn bench_phase0_block test_video_vae_gpu h3_cli
   ./build_gfx1100/test_block_streamer_cpu
   ```
3. **AM5 核显隔离与系统体检**：`scripts/xuan_gpu_lock.sh` 通过 PCI Vendor/Device ID (`0x1002:0x744c`) 自动过滤 Ryzen 7000/9000 内置 `gfx1036` 核显，显式注入 `HIP_VISIBLE_DEVICES` / `ROCR_VISIBLE_DEVICES` 并获取 OS 级 `flock`：
   ```bash
   scripts/xuan_gpu_lock.sh -- ./build_gfx1100/r9700_doctor --json | tee verify_7900xtx/01_doctor.json
   ```
   - **过关标准**：识别 `gfx1100`（24 GiB XTX），`RLIMIT_MEMLOCK` 与 `/proc/meminfo` 检查通过，推荐功耗墙提示（`270–300 W` 静音甜点 / `355 W` 原厂）正常输出。

### Phase 1：单核通关与逐层 Oracle 数值对齐（Gate 1 + Gate 2）

按依赖由浅入深逐一跑通（每步日志保存至 `verify_7900xtx/03_oracle_gate2/`）：

1. **`bench_fused_ops`**：验证 RMSNorm / RoPE / Smooth-V 预处理与 `arch::lds_barrier()` 正确性，借助 `960 GB/s` 带宽预期反超 R9700 **`1.35×–1.49×`** `[待实测]`。
2. **`bench_gemm_i8`**：`ExactI8` 数值硬闸 **`relL2 == 0.0`**；无 `gfx1100` Tensile 时自动跳过 `hipBLASLt` 对照；诚实性能门槛 **`>= 80–105 TOPS`**（`2.5 GHz` 物理死顶 `122.9 TOPS`；建模预期 300W `83–96 TOPS` / 355W `96–110 TOPS`，严禁沿用不切实际的 `>190 TOPS` 误标）`[待实测]`。
3. **`bench_attn`（防行序错位核心闸）**：先跑 **单峰位置敏感测试 `PosTest (S=160)`，硬闸 `cos > 0.9999`**——一旦 `m = 2*r + half` 奇偶交错行或 `P` 矩阵打包错位，单峰测试会立刻崩塌暴露；再验 Dense 与 Spark(20%) 注意力（建模预期 Spark 544p `33.5–44.0 ms/L`、1088p `124f` `410–541 ms/L` `[待实测]`）。
4. **`blocks.0` 与 50 层 PyTorch Oracle（24 GiB 逐层 CPU Offload 技巧）**：运行 `tests/oracle_block0.py` / `tests/oracle_50layer_step.py` 时，因 24 GiB 显存无法像 32 GiB 卡那样在 PyTorch 内全量驻留完整 FP16/BF16 参考模型，必须开启**逐层 CPU Offload**：在 Python Oracle 侧仅保留权重在 CPU/`mmap`，循环至第 `i` 层时再将 `block[i]` 临时 `.to('cuda')` 计算并立即 `.to('cpu')` + `torch.cuda.empty_cache()`，确保对照过程零 OOM 且与 C++ 引擎同层逐张量比对 `relL2 / MAE / PSNR`。
5. **`test_video_vae_gpu`**：验证 ViT3D VideoVAE（INT8 / FP16）与 `video_vae_attn_q8` Smooth-V 路径数值与显存峰值（`7,620 MiB` INT8 / `9,904 MiB` FP16）。

### Phase 2：单层 DiT Block 与首片端到端闭环

1. **`bench_phase0_block`**：实测单层 50-block DiT 前向，硬闸 **HIP Graph vs Eager `relL2 == 0.0`**（建模预期 544p 4-GEMM `151–200 ms/L`、1088p `545–723 ms/L` `[待实测]`）。
2. **Pruned 20 GB `544p 73f` 首片端到端**：先以零换页全常驻形态验证全链路（建模热启动 **`125–158 s`** `[待实测]`），用 `ffprobe` 校验 **BT.709 色彩四绿**（`color_space=bt709` / `color_primaries=bt709` / `color_transfer=bt709` / 正常帧率与音画流），截取关键帧存入 `05_media_proof/`。

### Phase 3：开启 `BlockStreamer` 跑通 100% 无损 Unpruned 32 GB 全满贯

启用 `BlockStreamer`（`K` 常驻 + 2-slot 双槽流式），使用 **100% 无损 Unpruned 32 GB DiT + Qwen3-VL 32B INT8 (`25.88 GiB`)** 攻克全规格：`Case 3 (1088p · 243f)` 与 `1088p · 124f + Dual-Pass ControlNet`。

| 基准项（100% 无损 Unpruned 权重） | R9700 (`210W` 实测参照) | RX 7900 XTX `355W` 建模 **`[待实测]`** | RX 7900 XTX `300W` 建模 **`[待实测]`** | 对比说明 |
|---|---|---|---|---|
| 4-GEMM 有效吞吐 (`bench_gemm_i8`) | `~210+ TOPS` | **`96–110 TOPS`** `[待实测]` | **`83–96 TOPS`** `[待实测]` | Gate 3 门槛 `>=80–105 TOPS` |
| 3D Upscaler `243f` / VideoVAE INT8 `243f` | `4.76 s` / `~50 s` | **`3.9–5.2 s`** / **`78–101 s`** `[待实测]` | — | 带宽核反超，WMMA 核受 32 cyc 约束 |
| **Case 3 (`1088p 243f`) Track A (`20+4`)** | `642.8 s` | **`1,050–1,206 s`** `[待实测]` | **`1,205–1,389 s`** `[待实测]` | 仍反杀 32 GB R9700 ComfyUI `1,447.3 s` 基线 |
| **Case 3 (`1088p 243f`) Track A+ (`UniPC 14+3`)** | `462.1 s` | **`794–912 s` (13.2–15.2m)** `[待实测]` | **`911–1,048 s`** `[待实测]` | 反杀 ComfyUI 0.49.0 基线 **`1.20×–1.82×`** |
| **1088p `124f` + 2-slot CN** | 实测通过 | 峰值 VRAM `22,005 MiB` `[待实测]` | 换页暴露 `0.00 ms` `[待实测]` | `K=32 + 18` 层流式，亮机桌面零 OOM |

---

## 第 4 章：零污染 PR 隔离规范与一键脱敏回传包

### 4.1 `gfx1201` 绝对零污染红线与 PR 合入校验

1. **物理与分支隔离**：所有 RX 7900 XTX 适配代码仅提交至独立 **`7900xtx`** 分支；`7900xtx` 可单向 `merge main` 同步上游修复，**严禁将整支 `7900xtx` 直接反向合并回 `main`**。
2. **严禁触碰 `#else` 下 `gfx1201` 原生路径**：设备代码必须以 `#if defined(__gfx1100__)` / `#if R9700_DEVICE_RDNA3` 隔离，宿主侧 `gfx1100` 专属探测以 `#if defined(XUAN_ARCH_GFX1100)` 隔离；默认 `XUAN_TARGET_ARCH=gfx1201` 时零新增宏、零更改编译参数。
3. **PR 合入强制 `26/26 .co` 零行 Diff 铁闸**：任何触及共享文件（如 `include/`、`src/kernels/`、`src/runtime/` 或未来 cherry-pick 纯 Host 补丁回 `main`）的 PR，合入前必须在维护者环境验证全部 **26 个 `src/**/*.hip` 在 `--offload-arch=gfx1201` 下的 `.co` 反汇编（`llvm-objdump -d --mcpu=gfx1201`）逐指令 `0` 行差异**；只要出现 `>=1` 行非预期指令漂移即自动打回。

### 4.2 一键生成 `<25 MB` 脱敏验证回传包

完成 Phase 0–3 任意阶段实测后，将日志与证据按如下结构归集至目录（例如 `verify_7900xtx/`）：

```text
verify_7900xtx/
├── 01_doctor.json              # r9700_doctor --json 硬件与 memlock 体检输出
├── 02_isa_gate1.txt            # 26/26 check_hip_obj_gfx1100.sh 汇总输出
├── 03_oracle_gate2/            # bench_fused_ops / bench_gemm_i8 / bench_attn / Oracle / VAE 日志
├── 04_e2e_manifests/           # Phase 2/3 端到端 manifest.json 与命令行耗时记录
├── 05_media_proof/             # 关键帧 PNG/JPG 与 ffprobe BT.709 校验文本（严禁放整段大视频）
└── 06_bench_log_7900xtx.md     # 真卡实测台账（含显卡型号、功耗墙、驱动/ROCm 版本、中位数/P90 耗时）
```

执行一键脱敏打包脚本（先可用 `--self-test` 离线自检，再打包真卡目录）：

```bash
# 1. 纯 CPU 离线自检（验证脱敏规则、<25 MB 闸门与权重排除）
scripts/pack_7900xtx_verify_bundle.sh --self-test

# 2. 打包真实 7900 XTX 验证目录（输出 <25 MB 脱敏 tar.gz）
scripts/pack_7900xtx_verify_bundle.sh \
  --input-dir verify_7900xtx \
  --out xuan_7900xtx_verify_bundle.tar.gz
```

- **隐私与安全自动兜底**：脚本自动对所有 `.json`/`.txt`/`.md`/`.log`/`.csv`/`.yaml` 明文替换 `$HOME`、`/home/<user>`、本机主机名、用户名及 JSON/文本中的 `prompt` / `negative_prompt` 字段（替换为 `<REDACTED_PROMPT>`），并**硬排除 `.safetensors` / `.ckpt` / `.pt` / `.bin` / `.gguf` 等所有权重与嵌套归档**；若压缩后体积 `>= 25 MiB` 将直接失败并拒绝写出。

### 4.3 社区共建与 Apache-2.0 `Co-authored-by` 致谢

本项目遵循 **Apache-2.0** 开源许可。提交有效脱敏回传包或通过三闸审核（Gate 1 汇编 + Gate 2 数值 + Gate 3 性能）的 RX 7900 XTX PR 贡献者，将在 `7900xtx` 与上游合入提交中永久署名：

```text
Co-authored-by: <Your Name or Handle> <your-email-or-noreply@users.noreply.github.com>
```

并在项目 `docs/` 真卡实测功勋台账中记录你的实测基线与硬件配置，让 24 GiB RDNA3 旗舰彻底告别云端限额与有损 INT4。

---

## 附录：无卡离线硬闸实测记录（`7900xtx` 分支收口）

以下 5 项离线硬闸已在无卡隔离环境（ROCm 10.2.0 / Clang 24.0.0，`HIP_VISIBLE_DEVICES=`）全部实测通过：

| 离线闸门 | 实测结果 |
|---|---|
| **闸 ① `gfx1201` 零变化** | 全量 `26/26` `src_*.co`（`llvm-objdump -d --mcpu=gfx1201`）对照 `main @ v0.5.2` **0 行差异** |
| **闸 ② `gfx1100` ISA 硬闸** | 全量 `26/26` `src/**/*.hip` PASS（`514` kernels、`4,956` `v_wmma`、`wave32`、`max_vgpr=221`、`max_lds=32768`、`vspill=0`、`sspill=0`、`priv=0`、`ds_bpermute=0`、`gl_inv=0`、`gfx12_fp8=0`） |
| **闸 ③ `gfx1100` 全目标链接** | `-DXUAN_TARGET_ARCH=gfx1100` 311/311 目标 0 错链接；`h3_cli` / `h3_server` 均内嵌 `26` 份 `gfx1100` offload 目标（`0` 份 `gfx1201`） |
| **闸 ④ 纯 CPU 单测与打包演练** | `30/30` `test_*_cpu`（含 `test_block_streamer_cpu`、`test_doctor_7900xtx_cpu`）+ `h3_server --self-test` 全 PASS；`pack_7900xtx_verify_bundle.sh` 自检与演练打包 PASS（`0` 泄漏、`0` 权重） |
| **闸 ⑤ Git 追踪与合规** | 路线图、`arch_traits.hpp`、ISA/打包脚本全部入库；零 INT4；零 H3 模型常量泄漏进 `src/kernels/` 或 `src/runtime/` |

