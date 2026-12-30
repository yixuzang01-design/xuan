#!/usr/bin/env bash
# xuan_gpu_lock.sh — Architecture-generic OS-level flock GPU exclusive lock & device selector.
# Supports gfx1201 (Radeon AI PRO R9700, PCI 0x7551) and gfx1100 (RX 7900 XTX/XT, PCI 0x744c).
# Automatically skips AM5 integrated GPUs (e.g. gfx1036 / 0x13c0) and exports exact:
#   HIP_VISIBLE_DEVICES=<idx> ROCR_VISIBLE_DEVICES=<idx> CUDA_VISIBLE_DEVICES=
# Strictly read-only on sysfs (power1_cap) and procfs (/dev/kfd occupancy check).
set -euo pipefail

ARCH_REQ="${XUAN_GPU_ARCH:-auto}"
USE_SYSTEMD=0
UNIT_PREFIX="xuan-gpu-job"
TIMEOUT_SEC=300
ALLOW_KFD=0
DRY_RUN=0
LOCK_FILE="${XUAN_GPU_LOCK_FILE:-/tmp/xuan_gpu_exclusive.lock}"

usage() {
    cat <<'EOF'
Usage: xuan_gpu_lock.sh [options] -- <command...>

Options:
  --arch auto|gfx1201|gfx1100   Target GPU architecture (default: auto)
  --systemd                     Run command via systemd-run --user --collect --wait --pipe
  --unit <prefix>               Systemd unit prefix when --systemd is used (default: xuan-gpu-job)
  --timeout <sec>               flock wait timeout in seconds; 0 = non-blocking (default: 300)
  --allow-kfd                   Warn instead of failing when other processes hold /dev/kfd
  --dry-run                     Probe GPU, power1_cap, and /dev/kfd read-only without locking or executing
  --lock-file <path>            Override flock file path (default: /tmp/xuan_gpu_exclusive.lock)
  -h, --help                    Show this help message
EOF
}

CMD=()
while [[ $# -gt 0 ]]; do
    case "$1" in
        --arch)
            [[ $# -ge 2 ]] || { echo "[xuan_gpu_lock ERROR] --arch requires a value" >&2; exit 2; }
            ARCH_REQ="$2"; shift 2 ;;
        --arch=*)
            ARCH_REQ="${1#*=}"; shift ;;
        --systemd)
            USE_SYSTEMD=1; shift ;;
        --unit)
            [[ $# -ge 2 ]] || { echo "[xuan_gpu_lock ERROR] --unit requires a value" >&2; exit 2; }
            UNIT_PREFIX="$2"; shift 2 ;;
        --unit=*)
            UNIT_PREFIX="${1#*=}"; shift ;;
        --timeout)
            [[ $# -ge 2 ]] || { echo "[xuan_gpu_lock ERROR] --timeout requires a value" >&2; exit 2; }
            TIMEOUT_SEC="$2"; shift 2 ;;
        --timeout=*)
            TIMEOUT_SEC="${1#*=}"; shift ;;
        --allow-kfd)
            ALLOW_KFD=1; shift ;;
        --dry-run)
            DRY_RUN=1; shift ;;
        --lock-file)
            [[ $# -ge 2 ]] || { echo "[xuan_gpu_lock ERROR] --lock-file requires a value" >&2; exit 2; }
            LOCK_FILE="$2"; shift 2 ;;
        --lock-file=*)
            LOCK_FILE="${1#*=}"; shift ;;
        -h|--help)
            usage; exit 0 ;;
        --)
            shift
            CMD=("$@")
            break ;;
        -*)
            echo "[xuan_gpu_lock ERROR] unknown option: $1" >&2
            usage >&2
            exit 2 ;;
        *)
            CMD=("$@")
            break ;;
    esac
done

case "$ARCH_REQ" in
    auto|gfx1201|gfx1100) ;;
    *)
        echo "[xuan_gpu_lock ERROR] invalid --arch '$ARCH_REQ' (expected auto|gfx1201|gfx1100)" >&2
        exit 2 ;;
esac

if ! [[ "$TIMEOUT_SEC" =~ ^[0-9]+$ ]]; then
    echo "[xuan_gpu_lock ERROR] --timeout must be a non-negative integer, got '$TIMEOUT_SEC'" >&2
    exit 2
fi

if [[ ${#CMD[@]} -eq 0 ]]; then
    echo "[xuan_gpu_lock ERROR] missing command to execute (pass after --)" >&2
    usage >&2
    exit 2
fi

# Read-only probe of DRM sysfs + KFD topology to select target discrete GPU and ROCR/HIP index.
PROBE_OUT="$(python3 - "$ARCH_REQ" <<'PY'
import glob, os, re, shlex, sys

arch_req = sys.argv[1]

def read_first(path):
    try:
        with open(path, "r", encoding="utf-8", errors="replace") as f:
            return f.readline().strip()
    except OSError:
        return ""

def read_int(path, default=0):
    s = read_first(path)
    if not s:
        return default
    try:
        return int(s, 0)
    except ValueError:
        return default

def format_gfx_arch(ver):
    if ver <= 0:
        return "unknown"
    major = ver // 10000
    minor = (ver // 100) % 100
    step = ver % 100
    return f"gfx{major}{minor:x}{step:x}"

# 1. Scan /sys/class/drm/card[0-9]+/device (strictly skip connector symlinks like card1-DP-1)
drm_by_bdf = {}
drm_cards = []
drm_root = "/sys/class/drm"
if os.path.isdir(drm_root):
    for name in sorted(os.listdir(drm_root)):
        if not re.fullmatch(r"card[0-9]+", name):
            continue
        dev_dir = os.path.join(drm_root, name, "device")
        if not os.path.isdir(dev_dir):
            continue
        vendor = read_first(os.path.join(dev_dir, "vendor")).lower()
        if vendor != "0x1002":
            continue
        device_id = read_first(os.path.join(dev_dir, "device")).lower()
        bdf = os.path.basename(os.path.realpath(dev_dir)).lower()
        vram_total = read_int(os.path.join(dev_dir, "mem_info_vram_total"), 0)
        vram_used = read_int(os.path.join(dev_dir, "mem_info_vram_used"), 0)
        busy = read_int(os.path.join(dev_dir, "gpu_busy_percent"), -1)
        power_cap_uw = 0
        power_def_uw = 0
        power_max_uw = 0
        hwmon_dir = os.path.join(dev_dir, "hwmon")
        if os.path.isdir(hwmon_dir):
            for hm in sorted(os.listdir(hwmon_dir)):
                hp = os.path.join(hwmon_dir, hm)
                if not os.path.isdir(hp):
                    continue
                c = read_int(os.path.join(hp, "power1_cap"), 0)
                if c > 0:
                    power_cap_uw = c
                    power_def_uw = read_int(os.path.join(hp, "power1_cap_default"), 0)
                    power_max_uw = read_int(os.path.join(hp, "power1_cap_max"), 0)
                    break
        rec = {
            "card": name,
            "bdf": bdf,
            "device_id": device_id,
            "vram_total": vram_total,
            "vram_used": vram_used,
            "busy": busy,
            "power_cap_w": power_cap_uw / 1e6 if power_cap_uw > 0 else 0.0,
            "power_def_w": power_def_uw / 1e6 if power_def_uw > 0 else 0.0,
            "power_max_w": power_max_uw / 1e6 if power_max_uw > 0 else 0.0,
        }
        drm_by_bdf[bdf] = rec
        drm_cards.append(rec)

# 2. Scan KFD topology nodes in numeric order; ROCR/HIP index increments for each node with simd_count > 0
kfd_root = "/sys/class/kfd/kfd/topology/nodes"
candidates = []
if os.path.isdir(kfd_root):
    node_dirs = []
    for name in os.listdir(kfd_root):
        if name.isdigit():
            node_dirs.append((int(name), os.path.join(kfd_root, name)))
    node_dirs.sort(key=lambda x: x[0])
    gpu_idx = 0
    for node_id, ndir in node_dirs:
        props_path = os.path.join(ndir, "properties")
        if not os.path.isfile(props_path):
            continue
        props = {}
        try:
            with open(props_path, "r", encoding="utf-8", errors="replace") as f:
                for line in f:
                    parts = line.split()
                    if len(parts) >= 2:
                        try:
                            props[parts[0]] = int(parts[1], 0)
                        except ValueError:
                            pass
        except OSError:
            continue
        simd = props.get("simd_count", 0)
        if simd <= 0:
            continue
        gfx_ver = props.get("gfx_target_version", 0)
        gfx_arch = format_gfx_arch(gfx_ver)
        dev_id_int = props.get("device_id", 0)
        dev_id_hex = f"0x{dev_id_int:04x}" if dev_id_int > 0 else "unknown"
        domain = props.get("domain", 0)
        loc = props.get("location_id", 0)
        bus = (loc >> 8) & 0xFF
        dev = (loc >> 3) & 0x1F
        fn = loc & 0x7
        bdf = f"{domain:04x}:{bus:02x}:{dev:02x}.{fn:x}"
        drm = drm_by_bdf.get(bdf, {})
        if not drm and dev_id_hex != "unknown":
            for r in drm_cards:
                if r["device_id"] == dev_id_hex:
                    drm = r
                    break
        candidates.append({
            "gpu_idx": gpu_idx,
            "kfd_node": node_id,
            "simd_count": simd,
            "gfx_ver": gfx_ver,
            "gfx_arch": gfx_arch,
            "device_id": drm.get("device_id", dev_id_hex),
            "bdf": drm.get("bdf", bdf),
            "card": drm.get("card", "unknown"),
            "vram_total": drm.get("vram_total", 0),
            "vram_used": drm.get("vram_used", 0),
            "busy": drm.get("busy", -1),
            "power_cap_w": drm.get("power_cap_w", 0.0),
            "power_def_w": drm.get("power_def_w", 0.0),
            "power_max_w": drm.get("power_max_w", 0.0),
        })
        gpu_idx += 1

# Fallback to DRM-only list if KFD topology is absent
if not candidates and drm_cards:
    for idx, drm in enumerate(drm_cards):
        did = drm["device_id"]
        gfx_arch = "gfx1201" if did == "0x7551" else ("gfx1100" if did == "0x744c" else "unknown")
        candidates.append({
            "gpu_idx": idx,
            "kfd_node": -1,
            "simd_count": 0,
            "gfx_ver": 0,
            "gfx_arch": gfx_arch,
            "device_id": did,
            "bdf": drm["bdf"],
            "card": drm["card"],
            "vram_total": drm["vram_total"],
            "vram_used": drm["vram_used"],
            "busy": drm["busy"],
            "power_cap_w": drm["power_cap_w"],
            "power_def_w": drm["power_def_w"],
            "power_max_w": drm["power_max_w"],
        })

KNOWN_IGPU_ARCHES = {"gfx1036", "gfx1103", "gfx1150", "gfx1151", "gfx90c"}
KNOWN_IGPU_PCI = {"0x13c0", "0x164e", "0x15bf", "0x15c8"}

def is_igpu(c):
    if c["gfx_arch"] in KNOWN_IGPU_ARCHES or c["device_id"] in KNOWN_IGPU_PCI:
        return True
    if c["simd_count"] > 0 and c["simd_count"] <= 16 and c["vram_total"] < (6 << 30):
        return True
    return False

matched = []
for c in candidates:
    if is_igpu(c):
        continue
    if arch_req == "gfx1201":
        if c["gfx_arch"] == "gfx1201" or c["device_id"] == "0x7551":
            matched.append(c)
    elif arch_req == "gfx1100":
        if c["gfx_arch"] == "gfx1100" or c["device_id"] == "0x744c":
            matched.append(c)
    else:
        matched.append(c)

def rank_auto(c):
    # Prefer known supported dGPUs (gfx1201 / gfx1100), then higher VRAM & SIMD count
    known_dgpu = 2 if (c["gfx_arch"] in ("gfx1201", "gfx1100") or c["device_id"] in ("0x7551", "0x744c")) else 1
    return (known_dgpu, c["vram_total"], c["simd_count"], -c["gpu_idx"])

matched.sort(key=rank_auto, reverse=True)

skipped = [f"{c['gfx_arch']}({c['device_id']},idx={c['gpu_idx']})" for c in candidates if is_igpu(c)]

if not matched:
    avail = ", ".join(f"idx={c['gpu_idx']}:{c['gfx_arch']}:{c['device_id']}" for c in candidates) or "none"
    print(f"FOUND=0")
    print(f"ERR_MSG={shlex.quote(f'no discrete GPU matching --arch {arch_req} (available KFD/DRM GPUs: {avail})')}")
    sys.exit(0)

sel = matched[0]
vram_tot_gib = sel["vram_total"] / (1024.0 ** 3) if sel["vram_total"] > 0 else 0.0
vram_free_gib = max(0, sel["vram_total"] - sel["vram_used"]) / (1024.0 ** 3) if sel["vram_total"] > 0 else 0.0
power_str = f"{sel['power_cap_w']:.1f}W" if sel["power_cap_w"] > 0 else "unknown"
if sel["power_def_w"] > 0:
    power_str += f" (default={sel['power_def_w']:.1f}W, max={sel['power_max_w']:.1f}W)"

print("FOUND=1")
print(f"GPU_IDX={sel['gpu_idx']}")
print(f"GPU_ARCH={shlex.quote(sel['gfx_arch'])}")
print(f"GPU_DEVICE_ID={shlex.quote(sel['device_id'])}")
print(f"GPU_CARD={shlex.quote(sel['card'])}")
print(f"GPU_BDF={shlex.quote(sel['bdf'])}")
print(f"GPU_KFD_NODE={sel['kfd_node']}")
print(f"GPU_VRAM_FREE_GIB={vram_free_gib:.2f}")
print(f"GPU_VRAM_TOTAL_GIB={vram_tot_gib:.2f}")
print(f"GPU_BUSY_PCT={sel['busy']}")
print(f"GPU_POWER_CAP={shlex.quote(power_str)}")
print(f"SKIPPED_IGPUS={shlex.quote(','.join(skipped) if skipped else 'none')}")
PY
)"

eval "$PROBE_OUT"

if [[ "${FOUND:-0}" != "1" ]]; then
    echo "[xuan_gpu_lock ERROR] ${ERR_MSG:-failed to detect target discrete GPU}" >&2
    exit 1
fi

check_kfd_occupants() {
    python3 - "$$" <<'PY'
import os, sys
self_pid = int(sys.argv[1])
ppid = os.getppid()
hits = []
for entry in os.listdir("/proc"):
    if not entry.isdigit():
        continue
    pid = int(entry)
    if pid in (self_pid, ppid, os.getpid()):
        continue
    fd_dir = f"/proc/{pid}/fd"
    try:
        fds = os.listdir(fd_dir)
    except OSError:
        continue
    uses_kfd = False
    for fd in fds:
        try:
            target = os.readlink(f"{fd_dir}/{fd}")
            if target == "/dev/kfd":
                uses_kfd = True
                break
        except OSError:
            continue
    if uses_kfd:
        comm = "unknown"
        try:
            with open(f"/proc/{pid}/comm", "r", encoding="utf-8", errors="replace") as f:
                comm = f.readline().strip()
        except OSError:
            pass
        hits.append(f"{pid}({comm})")
print(", ".join(hits))
PY
}

echo "[xuan_gpu_lock] selected arch=${GPU_ARCH} card=${GPU_CARD} pci=${GPU_DEVICE_ID} bdf=${GPU_BDF} kfd_node=${GPU_KFD_NODE} hip_idx=${GPU_IDX} skipped_igpus=${SKIPPED_IGPUS}"
echo "[xuan_gpu_lock] vram_free=${GPU_VRAM_FREE_GIB}/${GPU_VRAM_TOTAL_GIB}GiB busy=${GPU_BUSY_PCT}% power1_cap=${GPU_POWER_CAP} lock=${LOCK_FILE}"

if [[ "$DRY_RUN" -eq 1 ]]; then
    KFD_OCCUPANTS="$(check_kfd_occupants)"
    if [[ -n "$KFD_OCCUPANTS" ]]; then
        echo "[xuan_gpu_lock] /dev/kfd occupants: ${KFD_OCCUPANTS}"
    else
        echo "[xuan_gpu_lock] /dev/kfd occupants: none (clean)"
    fi
    echo "[xuan_gpu_lock] DRY-RUN export HIP_VISIBLE_DEVICES=${GPU_IDX} ROCR_VISIBLE_DEVICES=${GPU_IDX} CUDA_VISIBLE_DEVICES="
    if [[ "$USE_SYSTEMD" -eq 1 ]]; then
        echo "[xuan_gpu_lock] DRY-RUN mode=systemd unit=${UNIT_PREFIX}-<pid> cmd=${CMD[*]}"
    else
        echo "[xuan_gpu_lock] DRY-RUN mode=direct cmd=${CMD[*]}"
    fi
    exit 0
fi

command -v flock >/dev/null 2>&1 || { echo "[xuan_gpu_lock ERROR] flock not found in PATH" >&2; exit 127; }

mkdir -p "$(dirname "$LOCK_FILE")"
exec 9>"$LOCK_FILE"
if [[ "$TIMEOUT_SEC" -eq 0 ]]; then
    flock -n 9 || { echo "[xuan_gpu_lock ERROR] lock busy: $LOCK_FILE" >&2; exit 1; }
else
    flock -w "$TIMEOUT_SEC" 9 || { echo "[xuan_gpu_lock ERROR] timed out after ${TIMEOUT_SEC}s waiting for $LOCK_FILE" >&2; exit 1; }
fi

# Check /dev/kfd occupancy after acquiring exclusive flock so queued locked jobs wait cleanly
KFD_OCCUPANTS="$(check_kfd_occupants)"
if [[ -n "$KFD_OCCUPANTS" ]]; then
    echo "[xuan_gpu_lock] /dev/kfd occupants: ${KFD_OCCUPANTS}"
    if [[ "$ALLOW_KFD" -ne 1 ]]; then
        echo "[xuan_gpu_lock ERROR] /dev/kfd is currently held by: ${KFD_OCCUPANTS}. Stop occupants or pass --allow-kfd." >&2
        exit 1
    fi
    echo "[xuan_gpu_lock WARN] proceeding despite /dev/kfd occupants (--allow-kfd)" >&2
else
    echo "[xuan_gpu_lock] /dev/kfd occupants: none (clean)"
fi

export HIP_VISIBLE_DEVICES="${GPU_IDX}"
export ROCR_VISIBLE_DEVICES="${GPU_IDX}"
export CUDA_VISIBLE_DEVICES=""

RC=0
if [[ "$USE_SYSTEMD" -eq 1 ]]; then
    command -v systemd-run >/dev/null 2>&1 || { echo "[xuan_gpu_lock ERROR] systemd-run not found in PATH" >&2; exit 127; }
    UNIT_NAME="${UNIT_PREFIX}-$$-$(date +%s)"
    systemd-run --user --unit="$UNIT_NAME" --collect --wait --pipe --same-dir \
        -E "HIP_VISIBLE_DEVICES=${GPU_IDX}" \
        -E "ROCR_VISIBLE_DEVICES=${GPU_IDX}" \
        -E "CUDA_VISIBLE_DEVICES=" \
        -- "${CMD[@]}" || RC=$?
else
    "${CMD[@]}" || RC=$?
fi
exit "$RC"
