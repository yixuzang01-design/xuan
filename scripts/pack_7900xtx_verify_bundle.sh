#!/usr/bin/env bash
# pack_7900xtx_verify_bundle.sh — Collect, sanitize, verify (<25 MB), and pack
# RX 7900 XTX (gfx1100) hardware verification artifacts into a community return bundle.
#
# Expected archive layout (under root dir xuan_7900xtx_verify_bundle/):
#   01_doctor.json
#   02_isa_gate1.txt
#   03_oracle_gate2/
#   04_e2e_manifests/
#   05_media_proof/
#   06_bench_log_7900xtx.md
#
# Usage:
#   scripts/pack_7900xtx_verify_bundle.sh --input-dir <dir> [--out <bundle.tar.gz>] [--max-mb 25]
#   scripts/pack_7900xtx_verify_bundle.sh --self-test
set -euo pipefail

INPUT_DIR=""
OUT_FILE=""
MAX_MB=25
SELF_TEST=0

usage() {
    cat <<'EOF'
Usage:
  pack_7900xtx_verify_bundle.sh --input-dir <dir> [--out <bundle.tar.gz>] [--max-mb <25>]
  pack_7900xtx_verify_bundle.sh --self-test

Options:
  --input-dir <dir>   Directory holding verification artifacts (01..06)
  --out <tar.gz>      Output tarball path (default: ./xuan_7900xtx_verify_<UTC>.tar.gz)
  --max-mb <N>        Hard archive size ceiling in MiB (default: 25)
  --self-test         Pure CPU offline self-test with synthetic artifacts & leak checks
  -h, --help          Show this help
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --input-dir) INPUT_DIR="$2"; shift 2 ;;
        --out)       OUT_FILE="$2"; shift 2 ;;
        --max-mb)    MAX_MB="$2"; shift 2 ;;
        --self-test) SELF_TEST=1; shift ;;
        -h|--help)   usage; exit 0 ;;
        *) echo "[pack_7900xtx_verify_bundle ERROR] unknown argument: $1" >&2; usage; exit 2 ;;
    esac
done

run_pack() {
    local in_dir="$1"
    local out_tgz="$2"
    local max_mb="$3"

    [[ -d "$in_dir" ]] || { echo "[pack_7900xtx_verify_bundle ERROR] input dir not found: $in_dir" >&2; exit 2; }
    mkdir -p "$(dirname "$out_tgz")"

    python3 - "$in_dir" "$out_tgz" "$max_mb" <<'PY'
import json
import os
import re
import shutil
import socket
import sys
import tarfile
import tempfile
from pathlib import Path

in_dir = Path(sys.argv[1]).resolve()
out_tgz = Path(sys.argv[2]).resolve()
max_bytes = int(sys.argv[3]) * 1024 * 1024

TEXT_EXTS = {".json", ".txt", ".md", ".log", ".csv", ".tsv", ".yaml", ".yml"}
FORBIDDEN_EXTS = {
    ".safetensors", ".ckpt", ".pt", ".pth", ".bin", ".gguf", ".onnx",
    ".engine", ".h5", ".pb", ".pkl", ".pickle", ".tar", ".gz", ".tgz",
    ".zip", ".zst", ".xz", ".7z", ".iso",
}
PROMPT_KEYS = {
    "prompt", "negative_prompt", "positive_prompt", "user_prompt",
    "text_prompt", "caption", "raw_prompt", "system_prompt",
}

real_home = os.environ.get("HOME", "").rstrip("/")
real_user = os.environ.get("USER", "") or os.environ.get("LOGNAME", "")
real_host = socket.gethostname()
short_host = real_host.split(".")[0] if real_host else ""

def redact_json_obj(obj):
    if isinstance(obj, dict):
        out = {}
        for k, v in obj.items():
            if isinstance(k, str) and k.lower() in PROMPT_KEYS:
                out[k] = "<REDACTED_PROMPT>"
            else:
                out[k] = redact_json_obj(v)
        return out
    if isinstance(obj, list):
        return [redact_json_obj(x) for x in obj]
    if isinstance(obj, str):
        return redact_plain_text(obj)
    return obj

PROMPT_LINE_RE = re.compile(
    r'(["\']?(?:prompt|negative_prompt|positive_prompt|user_prompt|text_prompt|raw_prompt)["\']?\s*[:=]\s*)(["\'])(?:\\.|(?!\2).)*\2',
    re.IGNORECASE,
)
PROMPT_UNQUOTED_RE = re.compile(
    r'^(\s*(?:prompt|negative_prompt|positive_prompt|user_prompt)\s*[:=]\s*)(.+)$',
    re.IGNORECASE | re.MULTILINE,
)

def redact_plain_text(text: str) -> str:
    if real_home:
        text = text.replace(real_home, "<HOME>")
    text = re.sub(r"/home/[A-Za-z0-9._-]+", "/home/<USER>", text)
    text = re.sub(r"/Users/[A-Za-z0-9._-]+", "/Users/<USER>", text)
    for h in sorted({real_host, short_host}, key=len, reverse=True):
        if h and len(h) >= 3:
            text = re.sub(r"(?<![A-Za-z0-9_])" + re.escape(h) + r"(?![A-Za-z0-9_])", "<HOST>", text)
    if real_user and len(real_user) >= 3:
        text = re.sub(r"(?<![A-Za-z0-9_])" + re.escape(real_user) + r"(?![A-Za-z0-9_])", "<USER>", text)
    text = PROMPT_LINE_RE.sub(lambda m: f'{m.group(1)}"<REDACTED_PROMPT>"', text)
    text = PROMPT_UNQUOTED_RE.sub(lambda m: f'{m.group(1)}<REDACTED_PROMPT>', text)
    return text

def copy_and_sanitize(src: Path, dst: Path, stats: dict):
    ext = src.suffix.lower()
    if ext in FORBIDDEN_EXTS:
        stats["skipped_forbidden"].append(str(src.relative_to(in_dir)))
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    if ext in TEXT_EXTS:
        raw = src.read_text(encoding="utf-8", errors="replace")
        if ext == ".json":
            try:
                parsed = json.loads(raw)
                cleaned = json.dumps(redact_json_obj(parsed), ensure_ascii=False, indent=2) + "\n"
            except Exception:
                cleaned = redact_plain_text(raw)
        else:
            cleaned = redact_plain_text(raw)
        dst.write_text(cleaned, encoding="utf-8")
        stats["sanitized_text"] += 1
    else:
        shutil.copy2(src, dst)
        stats["copied_binary"] += 1

EXPECTED_FILES = ["01_doctor.json", "02_isa_gate1.txt", "06_bench_log_7900xtx.md"]
EXPECTED_DIRS  = ["03_oracle_gate2", "04_e2e_manifests", "05_media_proof"]

stats = {"sanitized_text": 0, "copied_binary": 0, "skipped_forbidden": [], "missing": []}

with tempfile.TemporaryDirectory(prefix="xuan_7900xtx_pack_") as tmp:
    stage = Path(tmp) / "xuan_7900xtx_verify_bundle"
    stage.mkdir(parents=True, exist_ok=True)

    for fname in EXPECTED_FILES:
        src = in_dir / fname
        if src.is_file():
            copy_and_sanitize(src, stage / fname, stats)
        else:
            stats["missing"].append(fname)

    for dname in EXPECTED_DIRS:
        src_d = in_dir / dname
        dst_d = stage / dname
        dst_d.mkdir(parents=True, exist_ok=True)
        if src_d.is_dir():
            for root, _dirs, files in os.walk(src_d):
                for f in sorted(files):
                    p = Path(root) / f
                    rel = p.relative_to(src_d)
                    copy_and_sanitize(p, dst_d / rel, stats)
        else:
            stats["missing"].append(dname + "/")

    # Ensure no forbidden files slipped in anywhere under stage
    for p in stage.rglob("*"):
        if p.is_file() and p.suffix.lower() in FORBIDDEN_EXTS:
            p.unlink()

    with tarfile.open(out_tgz, "w:gz") as tf:
        tf.add(stage, arcname="xuan_7900xtx_verify_bundle")

size_bytes = out_tgz.stat().st_size
size_mb = size_bytes / (1024.0 * 1024.0)
if size_bytes >= max_bytes:
    out_tgz.unlink(missing_ok=True)
    print(
        f"[pack_7900xtx_verify_bundle FAIL] archive {size_mb:.2f} MiB exceeds hard limit {sys.argv[3]} MiB",
        file=sys.stderr,
    )
    sys.exit(1)

print(
    f"[pack_7900xtx_verify_bundle] OK: {out_tgz} ({size_bytes} B / {size_mb:.3f} MiB < {sys.argv[3]} MiB) "
    f"text_sanitized={stats['sanitized_text']} binary={stats['copied_binary']} "
    f"skipped_forbidden={len(stats['skipped_forbidden'])} missing={len(stats['missing'])}"
)
if stats["skipped_forbidden"]:
    print(f"[pack_7900xtx_verify_bundle] excluded weights/archives: {', '.join(stats['skipped_forbidden'])}")
if stats["missing"]:
    print(f"[pack_7900xtx_verify_bundle] WARN missing expected slots: {', '.join(stats['missing'])}")
PY
}

run_self_test() {
    local tmp_root
    tmp_root="$(mktemp -d "${TMPDIR:-/tmp}/xuan_7900xtx_selftest.XXXXXX")"
    trap 'rm -rf "$tmp_root"' RETURN

    local mock_in="${tmp_root}/mock_in"
    local mock_out="${tmp_root}/mock_bundle.tar.gz"
    local secret_prompt="TOP_SECRET_COMMUNITY_PROMPT_998123"
    local cur_host
    cur_host="$(hostname)"

    mkdir -p "${mock_in}/03_oracle_gate2" "${mock_in}/04_e2e_manifests" "${mock_in}/05_media_proof"

    cat > "${mock_in}/01_doctor.json" <<EOF
{
  "arch": "gfx1100",
  "device": "AMD Radeon RX 7900 XTX",
  "hostname": "${cur_host}",
  "user": "${USER:-tester}",
  "models_dir": "${HOME}/ComfyUI/models",
  "prompt": "${secret_prompt}"
}
EOF

    cat > "${mock_in}/02_isa_gate1.txt" <<EOF
[check_hip_obj_gfx1100] repo=${HOME}/r9700-h3-engine host=${cur_host} user=${USER:-tester}
26/26 PASS (wave32, vspill=0, sspill=0, priv=0, lds<=65536, ds_bpermute=0, gl_inv=0, gfx12_fp8=0)
EOF

    cat > "${mock_in}/03_oracle_gate2/block0_oracle.log" <<EOF
Oracle path: ${HOME}/r9700-h3-engine/tests/oracle_block0.py by ${USER:-tester} on ${cur_host}
PosTest S=160 cos=0.99998 relL2=0.00012
EOF

    cat > "${mock_in}/04_e2e_manifests/case3_manifest.json" <<EOF
{
  "case": "Case3_1088p_243f",
  "prompt": "${secret_prompt}",
  "negative_prompt": "${secret_prompt}_neg",
  "output_path": "${HOME}/xuan_out/case3.mp4",
  "host": "${cur_host}"
}
EOF

    printf '\x89PNG\r\n\x1a\nMOCK_FRAME_DATA' > "${mock_in}/05_media_proof/frame_001.png"
    printf 'FAKE_WEIGHT_BYTES_MUST_NOT_PACK' > "${mock_in}/05_media_proof/forbidden_weights.safetensors"

    cat > "${mock_in}/06_bench_log_7900xtx.md" <<EOF
# RX 7900 XTX Bench Log
- Host: ${cur_host}
- User: ${USER:-tester}
- Repo: ${HOME}/r9700-h3-engine
- prompt: "${secret_prompt}"
EOF

    run_pack "$mock_in" "$mock_out" "$MAX_MB"

    python3 - "$mock_out" "$secret_prompt" "$MAX_MB" <<'PY'
import os, socket, sys, tarfile

tgz_path, secret_prompt, max_mb = sys.argv[1], sys.argv[2], int(sys.argv[3])
size = os.path.getsize(tgz_path)
assert size < max_mb * 1024 * 1024, f"Archive too large: {size}"

real_home = os.environ.get("HOME", "").rstrip("/")
real_user = os.environ.get("USER", "") or os.environ.get("LOGNAME", "")
real_host = socket.gethostname()

required = [
    "xuan_7900xtx_verify_bundle/01_doctor.json",
    "xuan_7900xtx_verify_bundle/02_isa_gate1.txt",
    "xuan_7900xtx_verify_bundle/03_oracle_gate2/block0_oracle.log",
    "xuan_7900xtx_verify_bundle/04_e2e_manifests/case3_manifest.json",
    "xuan_7900xtx_verify_bundle/05_media_proof/frame_001.png",
    "xuan_7900xtx_verify_bundle/06_bench_log_7900xtx.md",
]

with tarfile.open(tgz_path, "r:gz") as tf:
    names = tf.getnames()
    for req in required:
        assert req in names, f"Missing required archive entry: {req} (have: {names})"
    for n in names:
        assert not n.endswith(".safetensors"), f"Forbidden .safetensors leaked into bundle: {n}"
    for m in tf.getmembers():
        if not m.isfile():
            continue
        if os.path.splitext(m.name)[1].lower() in {".json", ".txt", ".md", ".log"}:
            txt = tf.extractfile(m).read().decode("utf-8", errors="replace")
            assert secret_prompt not in txt, f"Prompt leaked in {m.name}"
            if real_home:
                assert real_home not in txt, f"HOME leaked in {m.name}"
            if real_user and len(real_user) >= 3:
                assert real_user not in txt, f"USER leaked in {m.name}"
            if real_host and len(real_host) >= 3:
                assert real_host not in txt, f"HOST leaked in {m.name}"
            if m.name.endswith("01_doctor.json") or m.name.endswith("case3_manifest.json"):
                assert "<REDACTED_PROMPT>" in txt, f"Expected <REDACTED_PROMPT> marker in {m.name}"

print(f"[pack_7900xtx_verify_bundle] SELF-TEST PASS (entries={len(names)}, size={size} B, 0 leaks, 0 weights)")
PY
}

if [[ "$SELF_TEST" -eq 1 ]]; then
    run_self_test
    exit 0
fi

if [[ -z "$INPUT_DIR" ]]; then
    echo "[pack_7900xtx_verify_bundle ERROR] --input-dir <dir> or --self-test is required" >&2
    usage
    exit 2
fi

if [[ -z "$OUT_FILE" ]]; then
    OUT_FILE="./xuan_7900xtx_verify_$(date -u +%Y%m%d_%H%M%S).tar.gz"
fi

run_pack "$INPUT_DIR" "$OUT_FILE" "$MAX_MB"
