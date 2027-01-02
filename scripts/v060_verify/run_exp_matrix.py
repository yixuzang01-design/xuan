#!/usr/bin/env python3
"""Step 3: Discipline-D single-variable falsification experiments (EXP-01..08)."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from metrics_util import (
    H3_CLI,
    REPO,
    cos_sim_u8,
    decode_image_rgb,
    decode_video_rgb,
    laplacian_var,
    odd_even_osc_ratio,
    parse_manifest,
    psnr_u8,
    run_gpu_locked,
    saturated_pixel_ratio,
    seam_spike_ratio,
    sobel_corr,
)

WORK = REPO / "build" / "v060_exp_matrix"
RESULTS_PATH = WORK / "exp_results.json"

CASE3_PROMPT = (
    "A lone Ming dynasty general in ornate dark iron armor stands on a windswept "
    "coastal cliff overlooking a burning fleet at dusk, dramatic golden sunset "
    "lighting, billowing crimson war banners, crashing waves, cinematic 35mm film, "
    "ultra detailed."
)
S20R23_WORKFLOW = Path(
    "/home/xblerw/ComfyUI/projects/多人打斗方案研究_20261205/workflows/"
    "S20R23_CN_SNAPPY_E040_2P_s7788.json"
)
S20R23_REFS = [
    "/home/xblerw/ComfyUI/input/r2v_S20R12_2P_FIERCE_v2_s3266_0_明军水兵_正面.png",
    "/home/xblerw/ComfyUI/input/r2v_S20R12_2P_FIERCE_v2_s3266_1_日军足轻_正面.png",
    "/home/xblerw/ComfyUI/input/r2v_S20R12_2P_FIERCE_v2_s3266_2_日军_安宅船_右舷.png",
]
S20R23_DEPTH = "/home/xblerw/ComfyUI/input/s20_depth_humanoid_2p_snappy_orbit.mp4"
CN_FILE = "/home/xblerw/ComfyUI/models/model_patches/MiniMax-H3-Fun-Controlnet-Union-2.0-comfy.safetensors"
P2_TURBO = "minimax_h3_ref2v_turbo_8step_v1.1_768p_comfyui_bf16.safetensors:1.0"
IMG_REFS = [
    "/home/xblerw/ComfyUI/assets/人物/邓子龙_正面.png",
    "/home/xblerw/ComfyUI/assets/人物/邓子龙_侧面.png",
    "/home/xblerw/ComfyUI/assets/人物/岛津义弘_正面.png",
]


def load_s20_prompt() -> str:
    d = json.loads(S20R23_WORKFLOW.read_text(encoding="utf-8"))
    return d["r2v"]["inputs"]["prompt"]


def stage_sec(manifest: dict, code: str, log_text: str = "") -> float:
    # First check log for exact per-pass timing ([STAGE-B1-DiT] / [TWO-PASS] / [H3-IMAGE-METRICS])
    import re
    if not log_text:
        log_text = str(manifest.get("_log_text", ""))
    if log_text:
        m = re.search(rf"\b{re.escape(code)}=([0-9]+(?:\.[0-9]+)?)ms\b", log_text)
        if m:
            return float(m.group(1)) / 1000.0
        m2 = re.search(rf"\b{re.escape(code)}=([0-9]+(?:\.[0-9]+)?)s\b", log_text)
        if m2:
            return float(m2.group(1))
    want_prefix = {
        "A": "stage_a",
        "B1": "stage_b",
        "B2": "stage_b",
        "B": "stage_b",
        "C": "stage_c",
        "D": "stage_d",
    }.get(code, code.lower())
    for st in manifest.get("stages", []):
        sid = str(st.get("stage_id", st.get("stage", ""))).lower()
        if sid == code.lower() or sid.startswith(want_prefix):
            return float(st.get("elapsed_ms", 0.0)) / 1000.0
    return 0.0


def run_cli(name: str, args: list[str], timeout: int = 1800) -> tuple[int, float, dict]:
    log = WORK / "logs" / f"{name}.log"
    rc, dt, out = run_gpu_locked([str(H3_CLI)] + args, timeout=timeout, log_path=log)
    out_path = None
    for i, a in enumerate(args):
        if a == "--out" and i + 1 < len(args):
            out_path = Path(args[i + 1])
    man = parse_manifest(out_path) if out_path else {}
    man["_log_text"] = out
    peak = man.get("max_peak_vram_mib", man.get("card_peak_mib", "?"))
    print(f"[EXP] {name}: rc={rc} wall={dt:.2f}s peak={peak}MiB", flush=True)
    if rc != 0:
        tail = log.read_text(encoding="utf-8", errors="replace").splitlines()[-25:]
        print("  TAIL:\n" + "\n".join(tail), flush=True)
    return rc, dt, man


def exp01_b2_sparse_aud() -> dict:
    """EXP-01: Case3 243f B2 4-step single-variable --sink-decouple 1 (dense aud_seg) vs 0 (sparse aud_seg)."""
    lat = WORK / "case3_b1.latent.safetensors"
    if not lat.exists():
        rc, _, _ = run_cli("exp01_case3_b1", [
            "--mode", "t2va", "--prompt", CASE3_PROMPT,
            "--width", "960", "--height", "544", "--frames", "243",
            "--steps", "14", "--dense-steps", "2", "--solver", "unipc",
            "--cfg", "1.0", "--seed", "20261220", "--video-vae-mode", "int8",
            "--decode", "off", "--save-latent", str(lat),
            "--out", str(WORK / "exp01_b1_dummy.mp4"),
        ])
        if rc != 0:
            return {"pass": False, "error": "b1 failed"}
    out_on = WORK / "exp01_dense_aud.mp4"
    out_off = WORK / "exp01_sparse_aud.mp4"
    common = [
        "--mode", "t2va", "--prompt", CASE3_PROMPT,
        "--from-latent", str(lat), "--pass2-width", "1920", "--pass2-height", "1088",
        "--frames", "243", "--pass2-steps", "4", "--pass2-denoise", "0.50",
        "--pass2-cfg", "1.0", "--pass2-seed", "20261220", "--pass2-lora", P2_TURBO,
        "--spark-topk", "0.20", "--video-vae-mode", "int8",
    ]
    rc1, _, m1 = run_cli("exp01_dense_aud", common + ["--sink-decouple", "1", "--out", str(out_on)])
    rc2, _, m2 = run_cli("exp01_sparse_aud", common + ["--sink-decouple", "0", "--out", str(out_off)])
    if rc1 != 0 or rc2 != 0:
        return {"pass": False, "error": f"rc={rc1},{rc2}"}
    f_on = decode_video_rgb(out_on)
    f_off = decode_video_rgb(out_off)
    full_psnr = psnr_u8(f_on, f_off)
    # Center-upper face/mouth ROI proxy (y: 25%..65%, x: 30%..70%)
    h, w = f_on.shape[1], f_on.shape[2]
    roi_psnr = psnr_u8(f_on[:, h//4:2*h//3, w//3:2*w//3], f_off[:, h//4:2*h//3, w//3:2*w//3])
    b2_on = stage_sec(m1, "B2")
    b2_off = stage_sec(m2, "B2")
    saved_s = b2_on - b2_off
    kill_pass = (roi_psnr >= 42.0) and (saved_s >= 2.0)
    return {
        "b2_dense_s": round(b2_on, 2), "b2_sparse_s": round(b2_off, 2),
        "saved_s": round(saved_s, 2), "full_psnr_db": round(full_psnr, 2),
        "roi_psnr_db": round(roi_psnr, 2), "kill_gate_pass": kill_pass,
        "decision": "KEEP" if kill_pass else "KILL_KEEP_DENSE_AUD_SEG",
    }


def exp02_481f_overlap() -> dict:
    """EXP-02: 481f B2 window overlap O=15 (4W) vs O=12 (3W-Locked)."""
    lat = WORK / "long481_b1.latent.safetensors"
    prompt = (
        "A Ming naval swordsman swings a gleaming curved dao blade rapidly across a rolling "
        "warship deck in raging sea spray at twilight, dynamic camera orbit, flying embers, "
        "cinematic 35mm film."
    )
    if not lat.exists():
        rc, _, _ = run_cli("exp02_481f_b1", [
            "--mode", "t2va", "--prompt", prompt,
            "--width", "960", "--height", "544", "--frames", "481",
            "--steps", "12", "--dense-steps", "2", "--solver", "unipc",
            "--cfg", "1.0", "--seed", "20270102", "--video-vae-mode", "int8",
            "--decode", "off", "--save-latent", str(lat),
            "--out", str(WORK / "exp02_b1_dummy.mp4"),
        ])
        if rc != 0:
            return {"pass": False, "error": "481f b1 failed"}
    out15 = WORK / "exp02_o15.mp4"
    out12 = WORK / "exp02_o12.mp4"
    common = [
        "--mode", "t2va", "--prompt", prompt,
        "--from-latent", str(lat), "--pass2-width", "1920", "--pass2-height", "1088",
        "--frames", "481", "--pass2-steps", "3", "--pass2-denoise", "0.50",
        "--pass2-cfg", "1.0", "--pass2-seed", "20270102", "--pass2-lora", P2_TURBO,
        "--solver", "unipc", "--spark-topk", "0.15", "--video-vae-mode", "int8",
    ]
    rc1, _, m1 = run_cli("exp02_o15", common + ["--b2-window-overlap", "15", "--out", str(out15)])
    rc2, _, m2 = run_cli("exp02_o12", common + ["--b2-window-overlap", "12", "--out", str(out12)])
    if rc1 != 0 or rc2 != 0:
        return {"pass": False, "error": f"rc={rc1},{rc2}"}
    f15 = decode_video_rgb(out15)
    f12 = decode_video_rgb(out12)
    p = psnr_u8(f15, f12)
    # 3W-Locked seams at latent t=45..57 and t=90..102 -> frame ~160..200 and ~310..350
    r15 = seam_spike_ratio(f15, [155, 195, 310, 350], radius=8)
    r12 = seam_spike_ratio(f12, [155, 195, 310, 350], radius=8)
    rel_seam = r12 / max(r15, 1e-6)
    b2_15, b2_12 = stage_sec(m1, "B2"), stage_sec(m2, "B2")
    kill_pass = (rel_seam <= 1.05) and (p >= 36.5)
    return {
        "b2_o15_s": round(b2_15, 2), "b2_o12_s": round(b2_12, 2),
        "saved_s": round(b2_15 - b2_12, 2), "psnr_db": round(p, 2),
        "r_seam_o15": round(r15, 4), "r_seam_o12": round(r12, 4),
        "r_seam_ratio": round(rel_seam, 4), "kill_gate_pass": kill_pass,
        "decision": "KEEP_O12_TRACK_A_PLUS" if kill_pass else "REVERT_FAST_MASTER_TO_O15",
    }


def exp04_taylorseer() -> dict:
    """EXP-04: 544p 73f 14-step full vs --taylorseer 1."""
    prompt = (
        "Close-up of a warrior slashing a steel sabre through splashing ocean waves under "
        "dramatic storm light, crisp water droplets, high dynamic motion, cinematic 35mm film."
    )
    out_base = WORK / "exp04_full14.mp4"
    out_ts = WORK / "exp04_taylorseer.mp4"
    common = [
        "--mode", "t2va", "--prompt", prompt,
        "--width", "960", "--height", "544", "--frames", "73",
        "--steps", "14", "--dense-steps", "2", "--solver", "unipc",
        "--cfg", "1.0", "--seed", "20270104", "--video-vae-mode", "int8",
    ]
    rc1, _, m1 = run_cli("exp04_base", common + ["--out", str(out_base)])
    rc2, _, m2 = run_cli("exp04_ts", common + ["--taylorseer", "1", "--out", str(out_ts)])
    if rc1 != 0 or rc2 != 0:
        return {"pass": False, "error": f"rc={rc1},{rc2}"}
    fb, ft = decode_video_rgb(out_base), decode_video_rgb(out_ts)
    p = psnr_u8(fb, ft)
    osc_b, osc_t = odd_even_osc_ratio(fb), odd_even_osc_ratio(ft)
    b1_b, b1_t = stage_sec(m1, "B1"), stage_sec(m2, "B1")
    draft_ok = (p >= 28.5) and (osc_t <= 1.08)
    return {
        "b1_full_s": round(b1_b, 2), "b1_ts_s": round(b1_t, 2),
        "saved_s": round(b1_b - b1_t, 2), "psnr_db": round(p, 2),
        "osc_base": round(osc_b, 4), "osc_ts": round(osc_t, 4),
        "master_allowed": p >= 33.5, "draft_gate_pass": draft_ok,
        "decision": "DRAFT_ONLY_PASS" if draft_ok else "KILL_TAYLORSEER",
    }


def exp05_unipc3m_curvgrid() -> dict:
    """EXP-05: S20R23 544p 124f: Euler 25 vs UniPC-bh2+ 14 vs UniPC-3M+CurvGrid2 (12 & 11 steps)."""
    prompt = load_s20_prompt()
    base_args = [
        "--mode", "ref2va", "--prompt", prompt,
        "--width", "960", "--height", "544", "--frames", "124",
        "--cfg", "1.0", "--seed", "7788", "--shift-v", "12.0", "--shift-a", "3.0",
        "--video-vae-mode", "int8", "--ref-image-size", "match",
        "--lora", "H3_Combat_V2.safetensors:0.7", "--lora", "Motion_Repair_V2.safetensors:0.5",
        "--controlnet", CN_FILE, "--control-video", S20R23_DEPTH,
        "--control-mode", "depth", "--control-strength", "0.70",
        "--control-start", "0.0", "--control-end", "0.40",
    ]
    for r in S20R23_REFS:
        base_args.extend(["--ref-image", r])
    outs = {
        "euler25": WORK / "exp05_euler25.mp4",
        "bh2_14": WORK / "exp05_bh2_14.mp4",
        "m3_12": WORK / "exp05_m3_12.mp4",
        "m3_11": WORK / "exp05_m3_11.mp4",
    }
    runs = {
        "euler25": ["--solver", "euler", "--steps", "25", "--dense-steps", "5"],
        "bh2_14": ["--solver", "unipc", "--steps", "14", "--dense-steps", "2"],
        "m3_12": ["--solver", "unipc3m", "--curvature-grid-v2", "1", "--steps", "12", "--dense-steps", "2"],
        "m3_11": ["--solver", "unipc3m", "--curvature-grid-v2", "1", "--steps", "11", "--dense-steps", "2"],
    }
    mans = {}
    for k, extra in runs.items():
        extra2 = list(extra)
        if k == "bh2_14":
            extra2.extend(["--save-latent", str(WORK / "s20r23_b1_14.latent.safetensors")])
        rc, _, m = run_cli(f"exp05_{k}", base_args + extra2 + ["--out", str(outs[k])])
        if rc != 0:
            return {"pass": False, "error": f"{k} failed rc={rc}"}
        mans[k] = m
    f_e = decode_video_rgb(outs["euler25"])
    f_14 = decode_video_rgb(outs["bh2_14"])
    f_12 = decode_video_rgb(outs["m3_12"])
    f_11 = decode_video_rgb(outs["m3_11"])
    sat_e = saturated_pixel_ratio(f_e)
    sat_14 = saturated_pixel_ratio(f_14)
    sat_12 = saturated_pixel_ratio(f_12)
    sat_11 = saturated_pixel_ratio(f_11)
    p_14_e = psnr_u8(f_14, f_e)
    p_12_e = psnr_u8(f_12, f_e)
    p_11_e = psnr_u8(f_11, f_e)
    p_12_14 = psnr_u8(f_12, f_14)
    p_11_12 = psnr_u8(f_11, f_12)
    sat_inc_12 = (sat_12 - sat_e) * 100.0
    sat_inc_11 = (sat_11 - sat_e) * 100.0
    pass_12 = (sat_inc_12 <= 0.05) and (p_12_e >= p_14_e - 1.2)
    pass_11 = (sat_inc_11 <= 0.05) and (p_11_e >= p_12_e - 1.2)
    return {
        "b1_s": {k: round(stage_sec(mans[k], "B1"), 2) for k in runs},
        "psnr_vs_euler25": {"bh2_14": round(p_14_e, 2), "m3_12": round(p_12_e, 2), "m3_11": round(p_11_e, 2)},
        "psnr_12_vs_14": round(p_12_14, 2), "psnr_11_vs_12": round(p_11_12, 2),
        "cos_12_vs_euler25": round(cos_sim_u8(f_12, f_e), 5),
        "sat_pct": {"euler25": round(sat_e*100, 4), "bh2_14": round(sat_14*100, 4),
                    "m3_12": round(sat_12*100, 4), "m3_11": round(sat_11*100, 4)},
        "sat_inc_12_pct": round(sat_inc_12, 4), "sat_inc_11_pct": round(sat_inc_11, 4),
        "m3_12_gate_pass": pass_12, "m3_11_gate_pass": pass_11,
        "decision": "KEEP_M3_12_LOCK_11_DRAFT" if pass_12 else "REVERT_FAST_MASTER_TO_BH2",
    }


def exp06_layer_adaptive_topk() -> dict:
    """EXP-06: S20R23 1088p B2 3-step uniform 0.15 vs U-shaped --layer-adaptive-topk 1."""
    lat = WORK / "s20r23_b1_14.latent.safetensors"
    prompt = load_s20_prompt()
    common = [
        "--mode", "ref2va", "--prompt", prompt,
        "--from-latent", str(lat), "--pass2-width", "1920", "--pass2-height", "1088",
        "--frames", "124", "--pass2-steps", "3", "--pass2-denoise", "0.65",
        "--pass2-cfg", "1.0", "--pass2-seed", "7789", "--pass2-lora", P2_TURBO,
        "--solver", "unipc", "--cube-sparse", "1", "--cube-sparse-v2", "1",
        "--spark-topk", "0.15", "--video-vae-mode", "int8",
    ]
    out_u = WORK / "exp06_uniform015.mp4"
    out_a = WORK / "exp06_adaptive_u.mp4"
    rc1, _, m1 = run_cli("exp06_uniform", common + ["--layer-adaptive-topk", "0", "--out", str(out_u)])
    rc2, _, m2 = run_cli("exp06_adaptive", common + ["--layer-adaptive-topk", "1", "--out", str(out_a)])
    if rc1 != 0 or rc2 != 0:
        return {"pass": False, "error": f"rc={rc1},{rc2}"}
    fu, fa = decode_video_rgb(out_u), decode_video_rgb(out_a)
    p = psnr_u8(fu, fa)
    lvu, lva = laplacian_var(fu), laplacian_var(fa)
    lv_ratio = lva / max(lvu, 1e-6)
    kill_pass = (lv_ratio >= 0.97) and (p >= 38.5)
    return {
        "b2_uniform_s": round(stage_sec(m1, "B2"), 2), "b2_adaptive_s": round(stage_sec(m2, "B2"), 2),
        "psnr_db": round(p, 2), "lapvar_uniform": round(lvu, 2), "lapvar_adaptive": round(lva, 2),
        "lapvar_ratio": round(lv_ratio, 4), "kill_gate_pass": kill_pass,
        "decision": "KEEP_U_ADAPTIVE" if kill_pass else "DISABLE_LAYER_ADAPTIVE_IN_FAST_MASTER",
    }


def exp07_p2cn_mask_share() -> dict:
    """EXP-07: S20R23 124f P2-CN B2: independent vs --cn-share-spark-mask 1 & --cn-cache-stride 2."""
    lat = WORK / "s20r23_b1_14.latent.safetensors"
    prompt = load_s20_prompt()
    common = [
        "--mode", "ref2va", "--prompt", prompt,
        "--from-latent", str(lat), "--pass2-width", "1920", "--pass2-height", "1088",
        "--frames", "124", "--pass2-steps", "3", "--pass2-denoise", "0.65",
        "--pass2-cfg", "1.0", "--pass2-seed", "7789", "--pass2-lora", P2_TURBO,
        "--solver", "unipc", "--spark-topk", "0.20", "--video-vae-mode", "int8",
        "--pass2-controlnet", "1", "--controlnet", CN_FILE, "--control-video", S20R23_DEPTH,
        "--control-mode", "depth", "--pass2-control-strength", "0.60",
        "--pass2-control-start", "0.0", "--pass2-control-end", "0.85",
    ]
    out_b = WORK / "exp07_cn_base.mp4"
    out_s = WORK / "exp07_cn_share.mp4"
    out_c = WORK / "exp07_cn_stride2.mp4"
    rc1, _, m1 = run_cli("exp07_base", common + ["--cn-share-spark-mask", "0", "--cn-cache-stride", "1", "--out", str(out_b)])
    rc2, _, m2 = run_cli("exp07_share", common + ["--cn-share-spark-mask", "1", "--cn-cache-stride", "1", "--out", str(out_s)])
    rc3, _, m3 = run_cli("exp07_stride2", common + ["--cn-share-spark-mask", "1", "--cn-cache-stride", "2", "--out", str(out_c)])
    if rc1 != 0 or rc2 != 0 or rc3 != 0:
        return {"pass": False, "error": f"rc={rc1},{rc2},{rc3}"}
    fb, fs, fc = decode_video_rgb(out_b), decode_video_rgb(out_s), decode_video_rgb(out_c)
    p_s, sc_s = psnr_u8(fb, fs), sobel_corr(fb, fs)
    p_c, sc_c = psnr_u8(fb, fc), sobel_corr(fb, fc)
    share_pass = (p_s >= 39.0) and (sc_s >= 0.990)
    stride2_pass = (p_c >= 38.5) and (sc_c >= 0.990)
    return {
        "b2_base_s": round(stage_sec(m1, "B2"), 2), "b2_share_s": round(stage_sec(m2, "B2"), 2),
        "b2_stride2_s": round(stage_sec(m3, "B2"), 2),
        "share_psnr_db": round(p_s, 2), "share_sobel_corr": round(sc_s, 5), "share_gate_pass": share_pass,
        "stride2_psnr_db": round(p_c, 2), "stride2_sobel_corr": round(sc_c, 5), "stride2_gate_pass": stride2_pass,
        "decision": "KEEP_SHARE" if share_pass else "KEEP_INDEPENDENT_OPT_IN_ONLY",
    }


def exp08_part2_image_prefix_kv() -> dict:
    """EXP-08 Part 2: 3-Ref 2K H3-Image NoCache vs --image-fast PrefixKV."""
    out_no = WORK / "exp08_img_nocache.png"
    out_kv = WORK / "exp08_img_prefixkv.png"
    common = [
        "--mode", "h3_image",
        "--prompt", "Ming dynasty navy admiral in bronze armor on ship bow at dusk, sharp portrait, 35mm",
        "--width", "2048", "--height", "1152", "--steps", "6", "--cfg", "1.0", "--seed", "20270108",
    ]
    for r in IMG_REFS:
        common.extend(["--ref-image", r])
    rc1, dt1, m1 = run_cli("exp08_nocache", common + ["--no-image-fast", "--out", str(out_no)])
    rc2, dt2, m2 = run_cli("exp08_prefixkv", common + ["--image-fast", "1", "--out", str(out_kv)])
    if rc1 != 0 or rc2 != 0:
        return {"pass": False, "error": f"rc={rc1},{rc2}"}
    im1, im2 = decode_image_rgb(out_no), decode_image_rgb(out_kv)
    p = psnr_u8(im1, im2)
    c = cos_sim_u8(im1, im2)
    kill_pass = (p >= 35.0) and (c >= 0.997)
    return {
        "b1_nocache_s": round(stage_sec(m1, "B1"), 2), "b1_prefixkv_s": round(stage_sec(m2, "B1"), 2),
        "wall_nocache_s": round(dt1, 2), "wall_prefixkv_s": round(dt2, 2),
        "psnr_db": round(p, 2), "cos_sim": round(c, 5),
        "peak_prefixkv_mib": m2.get("card_peak_mib"), "kill_gate_pass": kill_pass,
        "decision": "KEEP_PREFIX_KV" if kill_pass else "REMOVE_PREFIX_KV_FROM_TRACK_A_PLUS",
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="all", help="Comma list: exp01,exp02,exp04,exp05,exp06,exp07,exp08")
    args = ap.parse_args()
    WORK.mkdir(parents=True, exist_ok=True)
    results = json.loads(RESULTS_PATH.read_text()) if RESULTS_PATH.exists() else {}
    runners = [
        ("exp08", exp08_part2_image_prefix_kv),
        ("exp04", exp04_taylorseer),
        ("exp05", exp05_unipc3m_curvgrid),
        ("exp06", exp06_layer_adaptive_topk),
        ("exp07", exp07_p2cn_mask_share),
        ("exp01", exp01_b2_sparse_aud),
        ("exp02", exp02_481f_overlap),
    ]
    wanted = None if args.only == "all" else {x.strip().lower() for x in args.only.split(",")}
    for key, fn in runners:
        if wanted is not None and key not in wanted:
            continue
        print(f"\n================ RUNNING {key.upper()} ================", flush=True)
        res = fn()
        results[key] = res
        RESULTS_PATH.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"[RESULT {key.upper()}] {json.dumps(res, ensure_ascii=False)}", flush=True)
    print("\n[DONE] Saved to", RESULTS_PATH, flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
