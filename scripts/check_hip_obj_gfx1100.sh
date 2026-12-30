#!/usr/bin/env bash
# check_hip_obj_gfx1100.sh — Offline single-TU gfx1100 (RX 7900 XTX / RDNA3) HIP compile + ISA Gate 1 audit.
# Zero GPU (/dev/kfd) required. Enforces RDNA3 hard ISA gates:
#   wave32, vgpr_spill==0, sgpr_spill==0, private_segment==0, lds<=65536,
#   ds_bpermute==0, global_inv/buffer_gl0_inv/buffer_gl1_inv==0, gfx12_fp8==0.
# Usage: scripts/check_hip_obj_gfx1100.sh <src.hip> [--repo <worktree_dir>] [--tag <label>]
set -euo pipefail

ROCM_PATH="${ROCM_PATH:-/opt/rocm}"
HIPCC="${HIPCC:-${ROCM_PATH}/bin/hipcc}"
OBJDUMP="${LLVM_OBJDUMP:-${ROCM_PATH}/llvm/bin/llvm-objdump}"
READELF="${LLVM_READOBJ:-${ROCM_PATH}/llvm/bin/llvm-readobj}"
OUT_BASE="${XUAN_GFX1100_CHECK_DIR:-${HOME}/.hermes/cache/scratch/hip_check_gfx1100}"

SRC=""
REPO="$(git rev-parse --show-toplevel 2>/dev/null || pwd)"
TAG=""

while [[ $# -gt 0 ]]; do
    case "$1" in
        --repo) REPO="$2"; shift 2 ;;
        --tag)  TAG="$2"; shift 2 ;;
        -h|--help)
            echo "Usage: $0 <src.hip> [--repo <worktree_dir>] [--tag <label>]"
            exit 0 ;;
        *) SRC="$1"; shift ;;
    esac
done

[[ -n "$SRC" ]] || { echo "[check_hip_obj_gfx1100 ERROR] missing <src.hip>" >&2; exit 2; }
if [[ "$SRC" != /* ]]; then
    SRC="${REPO}/${SRC}"
fi
[[ -f "$SRC" ]] || { echo "[check_hip_obj_gfx1100 ERROR] file not found: $SRC" >&2; exit 2; }

mkdir -p "$OUT_BASE"
STEM="$(basename "$SRC" .hip)"
[[ -n "$TAG" ]] && STEM="${STEM}_${TAG}"
CO_OUT="${OUT_BASE}/${STEM}.gfx1100.co"
DIS_OUT="${OUT_BASE}/${STEM}.gfx1100.s"

EXTRA_FLAGS=(-DXUAN_ARCH_GFX1100=1)
if [[ "$(basename "$SRC")" == "h3_modules.hip" ]]; then
    EXTRA_FLAGS+=(-ffp-contract=off)
fi

echo "[check_hip_obj_gfx1100] compiling $SRC -> $CO_OUT (gfx1100, wave32)"
"$HIPCC" --offload-arch=gfx1100 -O3 -mno-wavefrontsize64 -std=c++20 \
    -Wall -Wextra -Wno-unused-parameter \
    "${EXTRA_FLAGS[@]}" \
    --cuda-device-only --no-gpu-bundle-output \
    "-I${REPO}/include" "-I${REPO}/src" "-I${ROCM_PATH}/include" \
    -c "$SRC" -o "$CO_OUT"

"$OBJDUMP" -d --mcpu=gfx1100 "$CO_OUT" > "$DIS_OUT"

python3 - "$CO_OUT" "$DIS_OUT" "$READELF" <<'PY'
import re, subprocess, sys
co_path, dis_path, readobj = sys.argv[1:4]

notes = subprocess.check_output([readobj, "--notes", co_path], text=True, stderr=subprocess.STDOUT)
dis = open(dis_path, encoding="utf-8", errors="replace").read()

v_spills = [int(x) for x in re.findall(r"\.vgpr_spill_count:\s*(\d+)", notes)]
s_spills = [int(x) for x in re.findall(r"\.sgpr_spill_count:\s*(\d+)", notes)]
vgprs    = [int(x) for x in re.findall(r"\.vgpr_count:\s*(\d+)", notes)]
privs    = [int(x) for x in re.findall(r"\.private_segment_fixed_size:\s*(\d+)", notes)]
ldss     = [int(x) for x in re.findall(r"\.group_segment_fixed_size:\s*(\d+)", notes)]
waves    = [int(x) for x in re.findall(r"\.wavefront_size:\s*(\d+)", notes)]
kernels  = re.findall(r"\.name:\s*(\S+)", notes)

bperm_cnt = len(re.findall(r"\bds_bpermute\b", dis))
ginv_cnt  = len(re.findall(r"\b(?:global_inv|buffer_gl0_inv|buffer_gl1_inv)\b", dis))
fp8_cnt   = len(re.findall(r"\b(?:v_wmma_\S*fp8\S*|v_cvt_pk_fp8\S*)\b", dis))
wmma_cnt  = len(re.findall(r"\bv_wmma_", dis))

max_vs   = max(v_spills) if v_spills else 0
max_ss   = max(s_spills) if s_spills else 0
max_vgpr = max(vgprs) if vgprs else 0
max_pr   = max(privs) if privs else 0
max_lds  = max(ldss) if ldss else 0
bad_w    = [w for w in waves if w != 32]

print(f"[check_hip_obj_gfx1100] kernels={len(kernels)} wave32_ok={len(bad_w)==0} "
      f"v_wmma={wmma_cnt} max_vgpr={max_vgpr} max_lds={max_lds} "
      f"max_vgpr_spill={max_vs} max_sgpr_spill={max_ss} max_priv={max_pr} "
      f"ds_bpermute={bperm_cnt} gl_inv={ginv_cnt} gfx12_fp8={fp8_cnt}")

violations = []
if bad_w:         violations.append(f"non-wave32={bad_w}")
if max_vs > 0:    violations.append(f"vgpr_spill={max_vs}")
if max_ss > 0:    violations.append(f"sgpr_spill={max_ss}")
if max_pr > 0:    violations.append(f"private_segment={max_pr}")
if max_lds > 65536: violations.append(f"lds={max_lds}>65536")
if bperm_cnt > 0: violations.append(f"ds_bpermute={bperm_cnt}")
if ginv_cnt > 0:  violations.append(f"gl_inv={ginv_cnt}")
if fp8_cnt > 0:   violations.append(f"gfx12_fp8={fp8_cnt}")

if violations:
    print(f"[check_hip_obj_gfx1100] FAIL: {', '.join(violations)}", file=sys.stderr)
    sys.exit(1)
print("[check_hip_obj_gfx1100] Gate 1 gfx1100 ISA PASS (0 violations)")
PY
