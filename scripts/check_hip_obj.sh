#!/usr/bin/env bash
# check_hip_obj.sh — Offline single-TU gfx1201 HIP compile + ISA Gate 1 audit.
# Workers MUST use this script instead of touching shared build/ or CMakeLists.txt.
# Shares single source of truth flags with CMakeLists.txt via cmake/hip_device_flags.txt.
# Usage: scripts/check_hip_obj.sh <src.hip> [--repo <worktree_dir>] [--tag <label>]
set -euo pipefail

HIPCC="${HIPCC:-/opt/rocm/bin/hipcc}"
OBJDUMP="${LLVM_OBJDUMP:-/opt/rocm/llvm/bin/llvm-objdump}"
READELF="${LLVM_READOBJ:-/opt/rocm/llvm/bin/llvm-readobj}"
OUT_BASE="${R9700_HIP_CHECK_DIR:-${HOME}/.hermes/cache/scratch/hip_check}"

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

[[ -n "$SRC" ]] || { echo "[check_hip_obj ERROR] missing <src.hip>" >&2; exit 2; }
if [[ "$SRC" != /* ]]; then
    SRC="${REPO}/${SRC}"
fi
[[ -f "$SRC" ]] || { echo "[check_hip_obj ERROR] file not found: $SRC" >&2; exit 2; }

FLAGS_FILE="${REPO}/cmake/hip_device_flags.txt"
[[ -f "$FLAGS_FILE" ]] || { echo "[check_hip_obj ERROR] missing single flag source: $FLAGS_FILE" >&2; exit 2; }

HIP_FLAGS=()
while IFS= read -r line; do
    line="${line%%#*}"
    line="$(echo "$line" | xargs)"
    [[ -n "$line" ]] && HIP_FLAGS+=("$line")
done < "$FLAGS_FILE"

mkdir -p "$OUT_BASE"
STEM="$(basename "$SRC" .hip)"
[[ -n "$TAG" ]] && STEM="${STEM}_${TAG}"
CO_OUT="${OUT_BASE}/${STEM}.co"
DIS_OUT="${OUT_BASE}/${STEM}.s"

echo "[check_hip_obj] compiling $SRC -> $CO_OUT (flags from cmake/hip_device_flags.txt)"
"$HIPCC" "${HIP_FLAGS[@]}" \
    --cuda-device-only --no-gpu-bundle-output \
    "-I${REPO}/include" "-I${REPO}/src" -I/opt/rocm/include \
    -c "$SRC" -o "$CO_OUT"

"$OBJDUMP" -d --mcpu=gfx1201 "$CO_OUT" > "$DIS_OUT"

python3 - "$CO_OUT" "$DIS_OUT" "$READELF" <<'PY'
import re, subprocess, sys
co_path, dis_path, readobj = sys.argv[1:4]

notes = subprocess.check_output([readobj, "--notes", co_path], text=True, stderr=subprocess.STDOUT)
dis = open(dis_path, encoding="utf-8", errors="replace").read()

v_spills = [int(x) for x in re.findall(r"\.vgpr_spill_count:\s*(\d+)", notes)]
s_spills = [int(x) for x in re.findall(r"\.sgpr_spill_count:\s*(\d+)", notes)]
privs    = [int(x) for x in re.findall(r"\.private_segment_fixed_size:\s*(\d+)", notes)]
waves    = [int(x) for x in re.findall(r"\.wavefront_size:\s*(\d+)", notes)]
vgprs    = [int(x) for x in re.findall(r"\.vgpr_count:\s*(\d+)", notes)]
kernels  = re.findall(r"\.name:\s*(\S+)", notes)

bperm_cnt    = len(re.findall(r"\bds_bpermute\b", dis))
ginv_cnt     = len(re.findall(r"\bglobal_inv\b", dis))
buf_inv_cnt  = len(re.findall(r"\bbuffer_gl[01]_inv\b", dis))
ds_tr_cnt    = len(re.findall(r"\bds_load_tr\w*", dis))
glob_tr_cnt  = len(re.findall(r"\bglobal_load_tr\w*", dis))
swmmac_cnt   = len(re.findall(r"\bv_swmmac_\w*", dis))
wmma_cnt     = len(re.findall(r"\bv_wmma_", dis))

max_vs = max(v_spills) if v_spills else 0
max_ss = max(s_spills) if s_spills else 0
max_pr = max(privs) if privs else 0
max_vg = max(vgprs) if vgprs else 0
bad_w  = [w for w in waves if w != 32]

print(f"[check_hip_obj] kernels={len(kernels)} wave32_ok={len(bad_w)==0} "
      f"v_wmma={wmma_cnt} max_vgpr={max_vg} max_vgpr_spill={max_vs} max_sgpr_spill={max_ss} "
      f"max_priv={max_pr} ds_bpermute={bperm_cnt} global_inv={ginv_cnt} "
      f"buf_gl_inv={buf_inv_cnt} ds_load_tr={ds_tr_cnt} global_load_tr={glob_tr_cnt} v_swmmac={swmmac_cnt}")

violations = []
if bad_w:           violations.append(f"non-wave32={bad_w}")
if max_vs > 0:      violations.append(f"vgpr_spill={max_vs}")
if max_ss > 0:      violations.append(f"sgpr_spill={max_ss}")
if max_pr > 0:      violations.append(f"private_segment={max_pr}")
if bperm_cnt > 0:   violations.append(f"ds_bpermute={bperm_cnt}")
if ginv_cnt > 0:    violations.append(f"global_inv={ginv_cnt}")
if buf_inv_cnt > 0: violations.append(f"buffer_gl_inv={buf_inv_cnt}")
if ds_tr_cnt > 0:   violations.append(f"ds_load_tr={ds_tr_cnt}")
if glob_tr_cnt > 0: violations.append(f"global_load_tr={glob_tr_cnt}")
if swmmac_cnt > 0:  violations.append(f"v_swmmac={swmmac_cnt}")

if violations:
    print(f"[check_hip_obj] FAIL: {', '.join(violations)}", file=sys.stderr)
    sys.exit(1)
print("[check_hip_obj] Gate 1 ISA PASS (0 violations)")
PY
