#!/usr/bin/env python3
"""E3a RoboJEPA 300M & 1B Hardware Survey Helper (998,400D latent, clean fp32, B=1 & B=50).

Runs in RoboJEPA's Python env ($E001/env/bin/python) with the Turing fp32 GQA SDPA patch.
Measures exact peak CUDA VRAM (total + planner-delta) and latency/OOM thresholds for:
  - PALM (primal/dual/Adam latent optimizer state + 1-step parallel AD, unckpt + ckpt)
  - SS-Grad (BPTT through H=5 steps, unckpt + ckpt)
  - Ray-GN (forward-only no_grad FD probes + ray trials + J^T J normal eqs)
  - CEM-128 (forward-only no_grad batched rollouts)
at BOTH B=1 (online MPC) AND B=50 (PALM's App. A.2.8 offline batch).
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict

import torch


def _bootstrap():
    root = os.environ.get("ROOT", ".")
    repo = os.environ.get(
        "REPO",
        "./upstream/robo_jepa",
    )
    models = os.environ.get("MODELS", os.path.join(root, "models"))
    for p in (os.path.join(root, "code_final", "planners"), repo, os.path.join(repo, "scripts", "deployment")):
        if p not in sys.path:
            sys.path.insert(0, p)
    return root, repo, models


def _forward_transition_step(wm, feat_btvhwc, state_bt, act_bt7, cam_ids, emb_ids):
    """Differentiable 1-step transition_model forward in clean fp32 (no_grad=False)."""
    from app.robo_jepa.embodiment_preprocessing import (
        get_action_preprocessor,
        get_state_preprocessor,
        resolve_embodiment_name,
    )

    emb_list = getattr(wm.transition_model, "embodiment_list", None)
    emb_name = resolve_embodiment_name(emb_ids, emb_list)
    a_pre = get_action_preprocessor(emb_name)(act_bt7, wm.transition_model.action_dim)
    s_pre = (
        get_state_preprocessor(emb_name)(state_bt, wm.transition_model.state_dim)
        if state_bt is not None
        else None
    )
    out, _, next_states, _ = wm.forward(
        feat_btvhwc,
        a_pre,
        states=s_pre,
        view_map=cam_ids,
        embodiment_ids=emb_ids,
        use_cache=False,
    )
    return out[:, -1:], next_states[:, -1:] if next_states is not None else None


def bench_robojepa_size(models_dir: str, size: str, step: str, device: str = "cuda") -> Dict[str, Any]:
    from app.robo_jepa.world_model import WorldModel, WorldModelState
    from core import rollout_features, to_actions
    from probe_geometry import _resolve_weights_filename

    ckpt_dir, wfile = _resolve_weights_filename(models_dir, size, step=step)
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    wm = WorldModel.load_pretrained(
        ckpt_dir, load_encoder=False, load_decoder=False, load_compiled=False, device=device, weights_filename=wfile
    )
    wm.to(device)
    wm.transition_model.eval()
    for p in wm.transition_model.parameters():
        p.requires_grad_(False)
    model_mem_mib = torch.cuda.memory_allocated(device) / (1024.0 ** 2)

    # Exact RoboJEPA 240x320 dual-view latent shape: V=2, H_p=15, W_p=20, C=1664 -> 2*15*20*1664 = 998,400!
    V, Hp, Wp, C = 2, 15, 20, 1664
    D_z = V * Hp * Wp * C
    H = 5
    D_u = H * 3  # 15D
    state_dim = int(getattr(wm.transition_model, "state_dim", 14)) if getattr(wm.transition_model, "state_tokens", 0) > 0 else 0
    cam_ids_1 = torch.tensor([[0, 2]], device=device) if wm.transition_model.view_map is not None else None
    emb_ids_1 = torch.tensor([[3]], device=device) if wm.transition_model.is_multiembodiment else None

    z0_1 = torch.randn((1, 1, V, Hp, Wp, C), device=device, dtype=torch.float32)
    zg_1 = torch.randn((1, 1, V, Hp, Wp, C), device=device, dtype=torch.float32)
    s0_1 = torch.zeros((1, 1, state_dim), device=device, dtype=torch.float32) if state_dim > 0 else None

    wm_state = WorldModelState.from_features(
        features=z0_1, states=s0_1, view_map=cam_ids_1, embodiment_ids=emb_ids_1
    ).to(device)

    res: Dict[str, Any] = {
        "size": size,
        "checkpoint": wfile,
        "latent_dim": D_z,
        "horizon": H,
        "D_u": D_u,
        "precision": "fp32",
        "model_weights_vram_mib": round(model_mem_mib, 1),
        "batches": {},
    }

    for B in (1, 50):
        b_res: Dict[str, Any] = {}

        # 1. Ray-GN forward-only (15 forward FD probes + 6 ray probes = 21 rollouts/iter, chunked, 1 untimed warmup!)
        try:
            chunk = 8 if size == "300m" else 4
            os.environ["PLAN_CHUNK"] = str(chunk)
            n_probes = 21
            with torch.no_grad(), torch.autocast("cuda", enabled=False):
                _w = rollout_features(wm_state, to_actions(torch.zeros((2, H, 3), device=device)), wm.step, device, use_cache=True, repeat=2, count=False)
                del _w
            gc.collect()
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(device)
            mem_before = torch.cuda.memory_allocated(device)
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            with torch.no_grad(), torch.autocast("cuda", enabled=False):
                X_t = torch.randn((n_probes, H, 3), device=device, dtype=torch.float32) * 0.05
                F_out = rollout_features(wm_state, to_actions(X_t), wm.step, device, use_cache=True, repeat=2, count=False)
                J = (F_out[:D_u] - F_out[0:1]).reshape(D_u, -1)
                _ = J @ J.T
            torch.cuda.synchronize()
            dt_1 = (time.perf_counter() - t0) * 1000.0
            peak_mib = torch.cuda.max_memory_allocated(device) / (1024.0 ** 2)
            delta_mib = (torch.cuda.max_memory_allocated(device) - mem_before) / (1024.0 ** 2)
            b_res["ray_gn_fp32"] = {
                "oom": False,
                "chunk": chunk,
                "action_repeat": 2,
                "probes_per_iter": n_probes,
                "peak_vram_mib": round(peak_mib, 1),
                "planner_vram_delta_mib": round(delta_mib, 1),
                "ms_per_iter_per_ep": round(dt_1, 1),
                "ms_per_iter_total_est": round(dt_1 * B, 1),
                "note": "serialized across episodes (constant VRAM in B)" if B > 1 else "online B=1",
            }
        except torch.cuda.OutOfMemoryError as e:
            torch.cuda.empty_cache()
            b_res["ray_gn_fp32"] = {"oom": True, "error": str(e)[:180]}

        # 2. CEM-128 forward-only (128 rollouts/iter, chunked, repeat=2, warmed up)
        try:
            chunk = 8 if size == "300m" else 4
            os.environ["PLAN_CHUNK"] = str(chunk)
            gc.collect()
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(device)
            mem_before = torch.cuda.memory_allocated(device)
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            with torch.no_grad(), torch.autocast("cuda", enabled=False):
                X_t = torch.randn((128, H, 3), device=device, dtype=torch.float32) * 0.1
                F_out = rollout_features(wm_state, to_actions(X_t), wm.step, device, use_cache=True, repeat=2, count=False)
                _ = (F_out - zg_1.flatten(3, 5)[:, 0]).abs().mean(dim=(-1, -2))
            torch.cuda.synchronize()
            dt_1 = (time.perf_counter() - t0) * 1000.0
            peak_mib = torch.cuda.max_memory_allocated(device) / (1024.0 ** 2)
            delta_mib = (torch.cuda.max_memory_allocated(device) - mem_before) / (1024.0 ** 2)
            b_res["cem128_fp32"] = {
                "oom": False,
                "chunk": chunk,
                "action_repeat": 2,
                "pop_size": 128,
                "peak_vram_mib": round(peak_mib, 1),
                "planner_vram_delta_mib": round(delta_mib, 1),
                "ms_per_iter_per_ep": round(dt_1, 1),
                "ms_per_iter_total_est": round(dt_1 * B, 1),
            }
        except torch.cuda.OutOfMemoryError as e:
            torch.cuda.empty_cache()
            b_res["cem128_fp32"] = {"oom": True, "error": str(e)[:180]}

        # 3. PALM state + 1-step AD in fp32 (parallel vs genuine T-serialized gradient accumulation! Fixes E3A-ROBOJEPA-BUG-4!)
        for ser_flag, pname in ((False, "palm_fp32"), (True, "palm_fp32_t_serialized")):
            try:
                gc.collect()
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats(device)
                mem_before = torch.cuda.memory_allocated(device)

                zmid = torch.randn((B, H - 1, V, Hp, Wp, C), device=device, dtype=torch.float32, requires_grad=True)
                lam = torch.zeros((B, H - 1, V, Hp, Wp, C), device=device, dtype=torch.float32)
                u = torch.zeros((B, H, 3), device=device, dtype=torch.float32, requires_grad=True)
                opt_z = torch.optim.Adam([zmid], lr=1.0)
                opt_u = torch.optim.Adam([u], lr=1e-2)

                z0_b = z0_1.expand(B, 1, V, Hp, Wp, C)
                s0_1h = s0_1.expand(B, 1, state_dim) if s0_1 is not None else None
                cam_1h = cam_ids_1.expand(B, -1) if cam_ids_1 is not None else None
                emb_1h = emb_ids_1.expand(B, -1) if emb_ids_1 is not None else None
                s0_bh = s0_1.expand(B * H, 1, state_dim) if s0_1 is not None else None
                cam_bh = cam_ids_1.expand(B * H, -1) if cam_ids_1 is not None else None
                emb_bh = emb_ids_1.expand(B * H, -1) if emb_ids_1 is not None else None

                def _palm_step():
                    opt_u.zero_grad(set_to_none=True)
                    opt_z.zero_grad(set_to_none=True)
                    with torch.autocast("cuda", enabled=False):
                        if ser_flag:
                            # Genuine T-serialized gradient accumulation: frees each step's activation graph immediately!
                            for h in range(H):
                                zi = z0_b if h == 0 else zmid[:, h - 1 : h]
                                a7_h = torch.cat([u[:, h : h + 1], torch.zeros((B, 1, 4), device=device)], dim=-1)
                                pred_h, _ = _forward_transition_step(wm, zi, s0_1h, a7_h, cam_1h, emb_1h)
                                if h < H - 1:
                                    diff_h = pred_h[:, 0] - zmid[:, h]
                                    loss_h = (diff_h * lam[:, h]).sum() + 0.5 * diff_h.square().mean()
                                else:
                                    loss_h = (pred_h[:, 0] - zg_1[:, 0]).square().mean()
                                loss_h.backward()
                                del pred_h, loss_h
                        else:
                            z_in = torch.cat([z0_b, zmid], dim=1).reshape(B * H, 1, V, Hp, Wp, C)
                            a7 = torch.cat([u, torch.zeros((B, H, 4), device=device)], dim=-1).reshape(B * H, 1, 7)
                            pred, _ = _forward_transition_step(wm, z_in, s0_bh, a7, cam_bh, emb_bh)
                            pred = pred.reshape(B, H, V, Hp, Wp, C)
                            loss = ((pred[:, :-1] - zmid) * lam).sum() + 0.5 * (pred[:, :-1] - zmid).square().mean() + (pred[:, -1] - zg_1[:, 0]).square().mean()
                            loss.backward()
                            del pred, loss
                        opt_u.step()
                        opt_z.step()

                # 1 untimed warmup, then 1 timed grad step
                _palm_step()
                torch.cuda.reset_peak_memory_stats(device)
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                _palm_step()
                torch.cuda.synchronize()
                dt_ms = (time.perf_counter() - t0) * 1000.0
                peak_mib = torch.cuda.max_memory_allocated(device) / (1024.0 ** 2)
                delta_mib = (torch.cuda.max_memory_allocated(device) - mem_before) / (1024.0 ** 2)
                b_res[pname] = {
                    "oom": False,
                    "action_repeat": 1,
                    "peak_vram_mib": round(peak_mib, 1),
                    "planner_vram_delta_mib": round(delta_mib, 1),
                    "ms_per_grad_step_total": round(dt_ms, 1),
                    "ms_per_grad_step_per_ep": round(dt_ms / B, 1),
                    "palm_opt_state_theoretical_mib": round(4.0 * B * (H - 1) * D_z * 4.0 / (1024.0 ** 2), 1),
                    "note": "repeat=1 conservative lower bound (actual repeat=2 doubles step count); T-serialized frees step activations" if ser_flag else "repeat=1 conservative lower bound (parallel in H)",
                }
                del zmid, lam, u, opt_z, opt_u
            except torch.cuda.OutOfMemoryError as e:
                torch.cuda.empty_cache()
                b_res[pname] = {
                    "oom": True,
                    "action_repeat": 1,
                    "palm_opt_state_theoretical_mib": round(4.0 * B * (H - 1) * D_z * 4.0 / (1024.0 ** 2), 1),
                    "error": str(e)[:200],
                }

        # 4. SS-Grad (BPTT through H=5 steps, repeat=1 lower bound, unckpt + ckpt, 1 untimed warmup!)
        for ck_flag, pname in ((False, "ss_grad_fp32"), (True, "ss_grad_fp32_ckpt")):
            try:
                gc.collect()
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats(device)
                mem_before = torch.cuda.memory_allocated(device)
                u = torch.zeros((B, H, 3), device=device, dtype=torch.float32, requires_grad=True)
                opt_u = torch.optim.Adam([u], lr=0.1)
                s_cur = s0_1.expand(B, 1, state_dim) if s0_1 is not None else None
                cam_b = cam_ids_1.expand(B, -1) if cam_ids_1 is not None else None
                emb_b = emb_ids_1.expand(B, -1) if emb_ids_1 is not None else None

                def _ss_step():
                    opt_u.zero_grad(set_to_none=True)
                    z_cur = z0_1.expand(B, 1, V, Hp, Wp, C)
                    with torch.autocast("cuda", enabled=False):
                        for h in range(H):
                            a7 = torch.cat([u[:, h : h + 1], torch.zeros((B, 1, 4), device=device)], dim=-1)
                            if ck_flag:
                                from torch.utils.checkpoint import checkpoint as t_ckpt

                                def _step(zi, ai):
                                    out, _ = _forward_transition_step(wm, zi, s_cur, ai, cam_b, emb_b)
                                    return out

                                z_cur = t_ckpt(_step, z_cur, a7, use_reentrant=False)
                            else:
                                z_cur, _ = _forward_transition_step(wm, z_cur, s_cur, a7, cam_b, emb_b)
                        loss = (z_cur - zg_1).square().mean()
                        loss.backward()
                        opt_u.step()

                _ss_step()
                torch.cuda.reset_peak_memory_stats(device)
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                _ss_step()
                torch.cuda.synchronize()
                dt_ms = (time.perf_counter() - t0) * 1000.0
                peak_mib = torch.cuda.max_memory_allocated(device) / (1024.0 ** 2)
                delta_mib = (torch.cuda.max_memory_allocated(device) - mem_before) / (1024.0 ** 2)
                b_res[pname] = {
                    "oom": False,
                    "action_repeat": 1,
                    "peak_vram_mib": round(peak_mib, 1),
                    "planner_vram_delta_mib": round(delta_mib, 1),
                    "ms_per_grad_step_total": round(dt_ms, 1),
                    "ms_per_grad_step_per_ep": round(dt_ms / B, 1),
                    "note": "repeat=1 conservative lower bound (actual repeat=2 doubles BPTT depth to 10 steps!)",
                }
                del u, opt_u
            except torch.cuda.OutOfMemoryError as e:
                torch.cuda.empty_cache()
                b_res[pname] = {"oom": True, "action_repeat": 1, "error": str(e)[:200]}

        res["batches"][f"B{B}"] = b_res
        print(f"  [RoboJEPA {size} B={B}] {json.dumps(b_res)}", flush=True)

    del wm
    gc.collect()
    torch.cuda.empty_cache()
    return res


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--sizes", nargs="+", default=["300m", "1b"])
    p.add_argument("--out", default="results/robojepa_hardware_profile.json")
    args = p.parse_args()

    _, _, models = _bootstrap()
    from run_client import install_turing_gqa_patch

    install_turing_gqa_patch()

    out = {
        "gpu": torch.cuda.get_device_name(0),
        "precision": "fp32",
        "models": {},
    }
    for sz in args.sizes:
        print(f"\n=== E3a RoboJEPA {sz} (fp32) ===", flush=True)
        out["models"][f"robojepa_{sz}"] = bench_robojepa_size(models, sz, step="300k")
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(out, indent=2))
    print(f"\n[E3a RoboJEPA] COMPLETE -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
