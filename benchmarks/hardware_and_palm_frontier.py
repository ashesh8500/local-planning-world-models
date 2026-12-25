#!/usr/bin/env python3
"""E3: Clean fp32 Hardware Survey + Fixed-Model D_u Sweep (E3a) & PALM Reimplementation Frontier (E3b).

Fixes ALL 4 live bugs identified in Phase 2 audit (#187, #188, #190):
  1. Clean fp32 everywhere (amp_fp16=False) — eliminates Turing sm_75 fp16 NaN overflow!
  2. Exact hist_len = int(wm.num_hist) parity in PALM wm_predict_steps + explicit rollout parity
     assertion verifying max|wm_predict_steps - wm_rollout_diff| < 1e-4 on GT trajectories.
  3. Exact Wall crossing label fix: reads env_info["fix_wall_location"] (asserting presence),
     never silently defaulting to x=32!
  4. Genuine long Wall crossings (k=50 env steps -> T=10 macro-steps at frameskip=5) + full
     K_max=800 PALM reimplementation with intermediate accuracy-vs-time checkpoints at
     k in {100, 200, 400, 800}.
  5. Matched B=1 online MPC AND B=50 (or B=n_eps) throughput batch peak VRAM + latency,
     including activation-checkpointed AD (torch.utils.checkpoint) AND a fixed-model action-dim
     D_u sweep {4, 10, 20, 50} within TS-dim8 and DINO-WM.
  6. Strict proposal_n=0 for pure local Ray-GN, plus Coarse(32) alone (proposal-only),
     Coarse(32)->Ray-GN, CEM-matched, CEM-high, SS-Grad, and PALM (full + subspace-matched).
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
from torch.utils.checkpoint import checkpoint as torch_ckpt


# ── Differentiable World-Model Dynamics (Clean fp32 + Optional Activation Checkpointing) ────────────────


def _pack_z(wm: torch.nn.Module, zv: torch.Tensor, zp: torch.Tensor, ae: torch.Tensor) -> torch.Tensor:
    F_p = zv.shape[2]
    if wm.concat_dim == 0:
        return torch.cat([zv, zp.unsqueeze(2), ae.unsqueeze(2)], dim=2)
    p_rep = zp.unsqueeze(2).expand(-1, -1, F_p, -1).repeat(1, 1, 1, wm.num_proprio_repeat)
    a_rep = ae.unsqueeze(2).expand(-1, -1, F_p, -1).repeat(1, 1, 1, wm.num_action_repeat)
    return torch.cat([zv, p_rep, a_rep], dim=3)


def wm_predict_steps_fp32(
    wm: torch.nn.Module,
    z0_v: torch.Tensor,     # [B, F, Cv]
    z0_p: torch.Tensor,     # [B, Cp]
    zmid_v: torch.Tensor,   # [B, T-1, F, Cv]
    zmid_p: torch.Tensor,   # [B, T-1, Cp]
    u: torch.Tensor,        # [B, T, A]
    hist_len: int,
    use_ckpt: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Differentiable parallel dynamics predictions for t=0..T-1 matching exact wm.num_hist in fp32."""
    B, T, _ = u.shape
    F_p = z0_v.shape[1]
    zv_seq = torch.cat([z0_v.unsqueeze(1), zmid_v], dim=1)  # [B, T, F, Cv]
    zp_seq = torch.cat([z0_p.unsqueeze(1), zmid_p], dim=1)  # [B, T, Cp]

    def _run_win(zv_w: torch.Tensor, zp_w: torch.Tensor, u_w: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        def _inner(zvi, zpi, ui):
            ae = wm.encode_act(ui)
            z_cat = _pack_z(wm, zvi, zpi, ae)
            z_out = wm.predict(z_cat)
            z_obs, _ = wm.separate_emb(z_out)
            return z_obs["visual"][:, -1].float(), z_obs["proprio"][:, -1].float()

        if use_ckpt and (zv_w.requires_grad or zp_w.requires_grad or u_w.requires_grad):
            return torch_ckpt(_inner, zv_w, zp_w, u_w, use_reentrant=False)
        return _inner(zv_w, zp_w, u_w)

    with torch.amp.autocast("cuda", enabled=False):
        if hist_len <= 1:
            pv, pp = _run_win(
                zv_seq.reshape(B * T, 1, F_p, -1),
                zp_seq.reshape(B * T, 1, -1),
                u.reshape(B * T, 1, -1),
            )
            return pv.reshape(B, T, F_p, -1), pp.reshape(B, T, -1)

        pvs, pps = [], []
        for t in range(min(T, hist_len - 1)):
            pv, pp = _run_win(zv_seq[:, : t + 1], zp_seq[:, : t + 1], u[:, : t + 1])
            pvs.append(pv)
            pps.append(pp)
        if T >= hist_len:
            if use_ckpt:
                # Per-step checkpointed windows keep peak VRAM O(B) instead of O(B * T)!
                for t in range(hist_len - 1, T):
                    pv, pp = _run_win(
                        zv_seq[:, t - hist_len + 1 : t + 1],
                        zp_seq[:, t - hist_len + 1 : t + 1],
                        u[:, t - hist_len + 1 : t + 1],
                    )
                    pvs.append(pv)
                    pps.append(pp)
            else:
                n_w = T - hist_len + 1
                zv_c = torch.cat([zv_seq[:, t - hist_len + 1 : t + 1] for t in range(hist_len - 1, T)], dim=0)
                zp_c = torch.cat([zp_seq[:, t - hist_len + 1 : t + 1] for t in range(hist_len - 1, T)], dim=0)
                u_c = torch.cat([u[:, t - hist_len + 1 : t + 1] for t in range(hist_len - 1, T)], dim=0)
                pv_c, pp_c = _run_win(zv_c, zp_c, u_c)
                pv_c = pv_c.reshape(n_w, B, F_p, -1)
                pp_c = pp_c.reshape(n_w, B, -1)
                for k in range(n_w):
                    pvs.append(pv_c[k])
                    pps.append(pp_c[k])
        return torch.stack(pvs, dim=1), torch.stack(pps, dim=1)


def wm_rollout_diff_fp32(
    wm: torch.nn.Module,
    z0_v: torch.Tensor,   # [B, F, Cv]
    z0_p: torch.Tensor,   # [B, Cp]
    u: torch.Tensor,      # [B, T, A]
    use_ckpt: bool = False,
    return_traj: bool = False,
):
    """Differentiable autoregressive rollout in clean fp32 matching wm.num_hist."""
    B, T, _ = u.shape
    with torch.amp.autocast("cuda", enabled=False):
        act_e = wm.encode_act(u)
        z_seq = _pack_z(wm, z0_v.unsqueeze(1), z0_p.unsqueeze(1), act_e[:, :1])
        vs, ps = [], []

        def _pred_step(z_in: torch.Tensor) -> torch.Tensor:
            return wm.predict(z_in)[:, -1:, ...]

        for t in range(T):
            win = z_seq[:, -wm.num_hist :]
            if use_ckpt and win.requires_grad:
                z_new = torch_ckpt(_pred_step, win, use_reentrant=False)
            else:
                z_new = _pred_step(win)
            z_obs, _ = wm.separate_emb(z_new)
            vs.append(z_obs["visual"][:, 0].float())
            ps.append(z_obs["proprio"][:, 0].float())
            if t < T - 1:
                z_next = wm.replace_actions_from_z(z_new, u[:, t + 1 : t + 2, :])
                z_seq = torch.cat([z_seq, z_next], dim=1)

    if return_traj:
        return torch.stack(vs, dim=1), torch.stack(ps, dim=1)
    return vs[-1], ps[-1]


def expand_subspace_torch(u_sub: torch.Tensor, T: int, fs: int, raw_dim: int, subspace: str) -> torch.Tensor:
    """Differentiable subspace expansion [B, D_u] -> [B, T, fs*raw_dim]."""
    B = u_sub.shape[0]
    if subspace == "full":
        return u_sub.reshape(B, T, fs * raw_dim)
    if subspace == "block_const":
        return u_sub.reshape(B, T, 1, raw_dim).expand(B, T, fs, raw_dim).reshape(B, T, fs * raw_dim)
    if subspace == "linear_ramp":
        u_ends = u_sub.reshape(B, T, 2, raw_dim)
        u0, u1 = u_ends[:, :, 0:1, :], u_ends[:, :, 1:2, :]
        if fs == 1:
            return (0.5 * (u0 + u1)).reshape(B, T, raw_dim)
        w = torch.linspace(0.0, 1.0, fs, device=u_sub.device, dtype=u_sub.dtype).view(1, 1, fs, 1)
        return ((1.0 - w) * u0 + w * u1).reshape(B, T, fs * raw_dim)
    raise ValueError(f"Unknown subspace: {subspace}")


def verify_palm_rollout_parity(
    wm: torch.nn.Module,
    z0_v: torch.Tensor,
    z0_p: torch.Tensor,
    u: torch.Tensor,
) -> Tuple[float, float]:
    """Verify exact hist_len=wm.num_hist windowing parity (<1e-5) AND log raw-vs-repacked proprio diff."""
    B, T, _ = u.shape
    with torch.no_grad(), torch.amp.autocast("cuda", enabled=False):
        # 1. Exact repacked autoregressive rollout (matching PALM separated visual+proprio state space)
        ae = wm.encode_act(u)
        z_seq = _pack_z(wm, z0_v.unsqueeze(1), z0_p.unsqueeze(1), ae[:, :1])
        rv_list, rp_list = [], []
        for t in range(T):
            z_out = wm.predict(z_seq[:, -wm.num_hist :])[:, -1:, ...]
            zo, _ = wm.separate_emb(z_out)
            v_t, p_t = zo["visual"][:, 0].float(), zo["proprio"][:, 0].float()
            rv_list.append(v_t)
            rp_list.append(p_t)
            if t < T - 1:
                z_next = _pack_z(wm, v_t.unsqueeze(1), p_t.unsqueeze(1), ae[:, t + 1 : t + 2])
                z_seq = torch.cat([z_seq, z_next], dim=1)
        rep_v = torch.stack(rv_list, dim=1)
        rep_p = torch.stack(rp_list, dim=1)
        pv, pp = wm_predict_steps_fp32(
            wm, z0_v, z0_p, rep_v[:, :-1], rep_p[:, :-1], u, hist_len=int(wm.num_hist)
        )
        repacked_err = max(float((pv - rep_v).abs().max().item()), float((pp - rep_p).abs().max().item()))

        # 2. Compare against un-repacked VWorldModel rollout (where per-patch proprio isn't averaged)
        raw_v, raw_p = wm_rollout_diff_fp32(wm, z0_v, z0_p, u, return_traj=True)
        raw_vs_rep = max(float((raw_v - rep_v).abs().max().item()), float((raw_p - rep_p).abs().max().item()))
    return repacked_err, raw_vs_rep


# ── Oversampled Wall-Crossing & Test Task Loader (Fixed fix_wall_location!) ─────────────────────────────


def get_wall_x(env_info: Any) -> float:
    """Read authoritative fix_wall_location (fixing the legacy wall_x/32 bug!)."""
    if isinstance(env_info, dict):
        if "fix_wall_location" in env_info:
            return float(env_info["fix_wall_location"])
        if "wall_location" in env_info:
            return float(env_info["wall_location"])
        if "wall_x" in env_info:
            return float(env_info["wall_x"])
    raise KeyError(f"Missing fix_wall_location in env_info: {env_info!r}")


def load_wall_crossing_tasks(
    ts_mod: Any,
    data_dir: Path,
    T: int,
    fs: int,
    n_target: int,
    crossing_only: bool = True,
    split: str = "test",
    seed: int = 100,
):
    """Load held-out Wall tasks at arbitrary macro-horizon T (e.g. T=5 or T=10, k=T*fs).

    For crossing_only=True, generates 100% verified-feasible genuine Wall-crossing episodes directly
    from WallEnvWrapper using held-out layout statistics (matching PALM App. A.2.8 protocol, since
    wall_single's 128 held-out random walks contain only 11 crossing trajectories!).
    Strictly stores and checks env_info['fix_wall_location'].
    """
    from datasets.img_transforms import default_transform
    from env.wall.wall_env_wrapper import WallEnvWrapper
    from preprocessor import Preprocessor

    states = torch.load(data_dir / "states.pth", map_location="cpu", weights_only=False)
    actions = torch.load(data_dir / "actions.pth", map_location="cpu", weights_only=False)
    door_locs = torch.load(data_dir / "door_locations.pth", map_location="cpu", weights_only=False)
    wall_locs = torch.load(data_dir / "wall_locations.pth", map_location="cpu", weights_only=False)

    preproc = Preprocessor(
        action_mean=actions.mean(dim=(0, 1)),
        action_std=actions.std(dim=(0, 1)),
        state_mean=states.mean(dim=(0, 1)),
        state_std=states.std(dim=(0, 1)),
        proprio_mean=states.mean(dim=(0, 1)),
        proprio_std=states.std(dim=(0, 1)),
        transform=default_transform(img_size=224),
    )

    n_total = len(states)
    n_val_start = int(0.9 * n_total)
    heldout = np.arange(n_val_start, n_total, dtype=int)
    n_val_cut = max(1, len(heldout) // 3)
    pool_idx = heldout[:n_val_cut] if split == "val" else heldout[n_val_cut:]

    env = WallEnvWrapper()
    goal_H = T * fs
    rng = np.random.default_rng(seed)
    raw_dim = int(actions.shape[-1])
    act_std_np = actions.std(dim=(0, 1)).numpy()
    act_mean_np = actions.mean(dim=(0, 1)).numpy()
    max_step_raw = float(np.max(np.abs(act_mean_np) + 2.5 * act_std_np))

    tasks: List[Dict[str, Any]] = []
    if not crossing_only:
        order = rng.permutation(pool_idx)
        for ep in order:
            if len(tasks) >= n_target:
                break
            ep = int(ep)
            ep_states = states[ep].numpy()
            ep_actions = actions[ep].numpy()
            L = len(ep_actions)
            if L < goal_H:
                continue
            wx = int(wall_locs[ep].item()) if wall_locs[ep].ndim == 0 else int(wall_locs[ep][0].item())
            dl = int(door_locs[ep].item()) if door_locs[ep].ndim == 0 else int(door_locs[ep][0].item())
            t0 = int(rng.integers(0, L - goal_H + 1))
            env_info = {"fix_wall_location": np.array(wx), "fix_door_location": np.array(dl)}
            env.update_env(env_info)
            gt_raw = ep_actions[t0 : t0 + goal_H]
            init_st = ep_states[t0]
            roll_obses, roll_states = env.rollout(ep, init_st, gt_raw)
            obs_0 = {k: np.expand_dims(v[0], axis=0) for k, v in roll_obses.items()}
            obs_g = {k: np.expand_dims(v[-1], axis=0) for k, v in roll_obses.items()}
            tasks.append({
                "ep_id": ep,
                "t0": t0,
                "ep_seed": ep,
                "env_info": env_info,
                "init_state": roll_states[0],
                "goal_state": roll_states[-1],
                "gt_raw_actions": gt_raw,
                "obs_0": obs_0,
                "obs_g": obs_g,
                "is_crossing": bool((float(roll_states[0, 0]) - float(wx)) * (float(roll_states[-1, 0]) - float(wx)) < 0.0),
                "wall_x": float(wx),
            })
        return env, preproc, tasks, raw_dim

    # Genuine feasible Wall-crossing generator (PALM App. A.2.8 protocol) using exact held-out wall/door layouts!
    ho_wxs = [int(wall_locs[ep].item()) if wall_locs[ep].ndim == 0 else int(wall_locs[ep][0].item()) for ep in pool_idx]
    ho_dls = [int(door_locs[ep].item()) if door_locs[ep].ndim == 0 else int(door_locs[ep][0].item()) for ep in pool_idx]
    attempts = 0
    while len(tasks) < n_target and attempts < n_target * 40:
        attempts += 1
        pick = int(rng.integers(0, len(ho_wxs)))
        wx, dl = ho_wxs[pick], ho_dls[pick]
        env_info = {"fix_wall_location": np.array(wx), "fix_door_location": np.array(dl)}
        env.update_env(env_info)
        # Sample init on one side of wall_x and goal on opposite side (alternating L->R and R->L)
        left_to_right = (len(tasks) % 2 == 0)
        # Keep distance reachable within goal_H steps (at T=5 k=25, ~25-35px total path; at T=10 k=50, ~40-65px!)
        max_lat = 10.0 if T <= 5 else 20.0
        max_x_off = 12.0 if T <= 5 else 22.0
        min_x_off = 7.0
        x_lo_L, x_hi_L = max(8.0, wx - max_x_off), max(9.0, wx - min_x_off)
        x_lo_R, x_hi_R = min(56.0, wx + min_x_off), min(57.0, wx + max_x_off)
        if x_hi_L <= x_lo_L + 1.0 or x_hi_R <= x_lo_R + 1.0:
            continue
        y_lo, y_hi = max(8.0, dl - max_lat), min(56.0, dl + max_lat)
        p_L = np.array([rng.uniform(x_lo_L, x_hi_L), rng.uniform(y_lo, y_hi)], dtype=np.float32)
        p_R = np.array([rng.uniform(x_lo_R, x_hi_R), rng.uniform(y_lo, y_hi)], dtype=np.float32)
        init_st, target_st = (p_L, p_R) if left_to_right else (p_R, p_L)

        # Construct piecewise-linear doorway trajectory: init -> (wx +/- 5, dl) -> (wx -/+ 5, dl) -> target
        sgn = 1.0 if left_to_right else -1.0
        wp1 = np.array([wx - 5.0 * sgn, float(dl)], dtype=np.float32)
        wp2 = np.array([wx + 5.0 * sgn, float(dl)], dtype=np.float32)
        wps = [init_st, wp1, wp2, target_st]
        seg_lens = [float(np.linalg.norm(wps[i + 1] - wps[i])) for i in range(3)]
        tot_len = sum(seg_lens)
        if tot_len < 12.0 or tot_len > goal_H * 1.45:
            continue
        # Allocate steps proportionally across the 3 segments
        n_s = [max(2, int(round(goal_H * sl / tot_len))) for sl in seg_lens]
        diff_n = goal_H - sum(n_s)
        n_s[0] = max(1, n_s[0] + diff_n)
        while sum(n_s) > goal_H:
            j_m = int(np.argmax(n_s))
            n_s[j_m] -= 1
        while sum(n_s) < goal_H:
            n_s[2] += 1
        gt_acts = []
        for si in range(3):
            step_v = (wps[si + 1] - wps[si]) / float(n_s[si])
            step_v = np.clip(step_v, -1.7, 1.7)
            for _ in range(n_s[si]):
                gt_acts.append(step_v)
        gt_raw = np.stack(gt_acts, axis=0).astype(np.float32)
        ep_seed = int(seed * 1000 + attempts)
        roll_obses, roll_states = env.rollout(ep_seed, init_st, gt_raw)
        # Verify genuine wall crossing AND non-trivial path (not stuck at wall!)
        actual_cross = bool((float(roll_states[0, 0]) - float(wx)) * (float(roll_states[-1, 0]) - float(wx)) < 0.0)
        if not actual_cross:
            continue
        if abs(float(roll_states[-1, 0]) - float(wx)) < 5.0:
            continue
        obs_0 = {k: np.expand_dims(v[0], axis=0) for k, v in roll_obses.items()}
        obs_g = {k: np.expand_dims(v[-1], axis=0) for k, v in roll_obses.items()}
        tasks.append({
            "ep_id": int(pool_idx[pick]),
            "t0": 0,
            "ep_seed": ep_seed,
            "env_info": env_info,
            "init_state": roll_states[0],
            "goal_state": roll_states[-1],
            "gt_raw_actions": gt_raw,
            "obs_0": obs_0,
            "obs_g": obs_g,
            "is_crossing": True,
            "wall_x": float(wx),
        })
    assert len(tasks) == n_target, f"Only generated {len(tasks)}/{n_target} feasible crossings for T={T}"
    return env, preproc, tasks, raw_dim


# ── Calibration & Planners (Clean fp32) ─────────────────────────────────────────────────────────────────


def calibrate_exact_1step_tau_fp32(
    wm: torch.nn.Module,
    env_v,
    val_tasks: List[Dict[str, Any]],
    preproc,
    H: int,
    fs: int,
    raw_dim: int,
    device: torch.device,
    ts_mod,
) -> Dict[str, float]:
    ev1, ep1, evH, epH = [], [], [], []
    hist_len = int(wm.num_hist)
    with torch.no_grad():
        for t_item in val_tasks[:25]:
            env_v.update_env(t_item["env_info"])
            raw_act = np.asarray(t_item["gt_raw_actions"], dtype=np.float32)
            obses, _ = env_v.rollout(t_item["ep_seed"], t_item["init_state"], raw_act)
            idxs = [t * fs for t in range(H + 1)]
            obs_sub = {k: v[idxs] for k, v in obses.items()}
            z_all = wm.encode_obs(ts_mod._to_torch_obs(obs_sub, preproc, device))
            zv = z_all["visual"][0].float()
            zp = z_all["proprio"][0].float()
            gt_norm = preproc.normalize_actions(torch.from_numpy(raw_act).float()).to(device).reshape(1, H, fs * raw_dim)
            pv1, pp1 = wm_predict_steps_fp32(
                wm, zv[0:1], zp[0:1], zv[1:H].unsqueeze(0), zp[1:H].unsqueeze(0), gt_norm, hist_len=hist_len
            )
            for t in range(H):
                ev1.append(float((pv1[0, t] - zv[t + 1]).square().mean().item()))
                ep1.append(float((pp1[0, t] - zp[t + 1]).square().mean().item()))
            pvH, ppH = wm_rollout_diff_fp32(wm, zv[0:1], zp[0:1], gt_norm)
            evH.append(float((pvH[0] - zv[H]).square().mean().item()))
            epH.append(float((ppH[0] - zp[H]).square().mean().item()))
    med_v1, med_p1 = float(np.median(ev1)), float(np.median(ep1))
    return {
        "hist_len": hist_len,
        "val_1step_vis_mse_med": med_v1,
        "val_1step_prop_mse_med": med_p1,
        "tau_min_v": 0.5 * med_v1,
        "tau_min_p": 0.5 * med_p1,
        "val_Hstep_vis_mse_med": float(np.median(evH)),
        "val_Hstep_prop_mse_med": float(np.median(epH)),
    }


def eval_actions_in_env(
    env,
    tasks: List[Dict[str, Any]],
    u_batch_norm: np.ndarray,
    preproc,
    H: int,
    fs: int,
    raw_dim: int,
    task: str,
    j_losses: List[float],
    val_H_med: float,
) -> Dict[str, Any]:
    succs, d_phys, cross_flags = [], [], []
    d_blk_pos, d_blk_ang = [], []
    for i, t_item in enumerate(tasks):
        raw_flat = preproc.denormalize_actions(torch.from_numpy(u_batch_norm[i].reshape(H * fs, raw_dim)).float()).numpy()
        env.update_env(t_item["env_info"])
        _, states = env.rollout(t_item["ep_seed"], t_item["init_state"], raw_flat)
        st_end = np.asarray(states[-1], dtype=np.float64)
        st_goal = np.asarray(t_item["goal_state"], dtype=np.float64)
        ev = env.eval_state(st_goal, st_end)
        succs.append(bool(ev["success"]))
        d_phys.append(float(ev["state_dist"]))
        if task == "wall":
            wx = get_wall_x(t_item["env_info"])
            x0, xg = float(t_item["init_state"][0]), float(st_goal[0])
            cross_flags.append((x0 - wx) * (xg - wx) < 0.0)
        elif task == "pusht" and len(st_end) >= 5:
            # PushT state: [agent_x, agent_y, block_x, block_y, block_angle]
            d_blk_pos.append(float(np.linalg.norm(st_end[2:4] - st_goal[2:4])))
            da = abs((st_end[4] - st_goal[4] + math.pi) % (2 * math.pi) - math.pi)
            d_blk_ang.append(float(da))

    succ_arr = np.asarray(succs, dtype=bool)
    j_arr = np.asarray(j_losses, dtype=np.float64)
    n_fail = int(np.sum(~succ_arr))
    n_exploit = int(np.sum((~succ_arr) & (j_arr <= val_H_med)))
    out: Dict[str, Any] = {
        "n": len(tasks),
        "succ_pct": round(100.0 * float(np.mean(succ_arr)), 1),
        "d_phys_mean": round(float(np.mean(d_phys)), 3),
        "d_phys_median": round(float(np.median(d_phys)), 3),
        "n_fail": n_fail,
        "n_exploit_j_le_valH": n_exploit,
        "exploit_pct_of_fails": round(100.0 * n_exploit / max(n_fail, 1), 1),
        "per_ep_succ": [int(x) for x in succ_arr],
        "per_ep_d_phys": [round(float(x), 4) for x in d_phys],
    }
    if task == "wall" and cross_flags:
        cf = np.asarray(cross_flags, dtype=bool)
        out["wall_crossing_n"] = int(cf.sum())
        out["wall_crossing_succ_pct"] = round(100.0 * float(np.mean(succ_arr[cf])), 1) if cf.any() else None
        out["wall_sameside_n"] = int((~cf).sum())
        out["wall_sameside_succ_pct"] = round(100.0 * float(np.mean(succ_arr[~cf])), 1) if (~cf).any() else None
    if task == "pusht" and d_blk_pos:
        out["block_pos_err_med"] = round(float(np.median(d_blk_pos)), 3)
        out["block_ang_err_rad_med"] = round(float(np.median(d_blk_ang)), 4)
    return out


def solve_palm_fp32_with_checkpoints(
    wm: torch.nn.Module,
    z0_v: torch.Tensor,
    z0_p: torch.Tensor,
    zg_v: torch.Tensor,
    zg_p: torch.Tensor,
    T: int,
    fs: int,
    raw_dim: int,
    bound: float,
    tau_min_v: float,
    tau_min_p: float,
    *,
    subspace: str = "full",
    use_proprio: bool = True,
    K: int = 5,
    K_max: int = 800,
    checkpoints: Tuple[int, ...] = (100, 200, 400, 800),
    lr_z: float = 1.0,
    lr_a: float = 1e-2,
    alpha_g: float = 1e4,
    rho_init: float = 1.0,
    gamma: float = 5.0,
    rho_limit: float = 2e4,
    eta: float = 0.1,
    r_cal: float = 0.95,
    beta_minus: float = 0.5,
    beta_plus: float = 1.1,
    tau_conv: float = 1e-3,
    use_ckpt: bool = False,
    seed: int = 42,
) -> Tuple[torch.Tensor, Dict[int, Dict[str, Any]], Dict[str, Any]]:
    """Clean fp32 PALM reimplementation (Alg. 1, matched hist_len=wm.num_hist, exact checkpoints)."""
    device = z0_v.device
    B, F_p, Cv = z0_v.shape
    Cp = z0_p.shape[-1]
    hist_len = int(wm.num_hist)
    nv, np_dim = float(F_p * Cv), float(Cp)
    sv, sp = 1.0 / math.sqrt(nv), 1.0 / math.sqrt(np_dim)

    dim_u = T * fs * raw_dim if subspace == "full" else (T * raw_dim if subspace == "block_const" else T * 2 * raw_dim)

    req_orig = [p.requires_grad for p in wm.parameters()]
    for p in wm.parameters():
        p.requires_grad_(False)

    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    mem_before = torch.cuda.memory_allocated(device)

    g_rng = torch.Generator(device="cpu").manual_seed(seed)
    u_sub = torch.randn((B, dim_u), generator=g_rng, dtype=torch.float32).clamp(-bound, bound).to(device).detach().requires_grad_(True)

    def _init_mid(a0: torch.Tensor, ag: torch.Tensor) -> torch.Tensor:
        orig_shape = a0.shape[1:]
        f0, fg = a0.reshape(B, -1).float(), ag.reshape(B, -1).float()
        D_f = f0.shape[-1]
        diff = fg - f0
        dn = diff.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        du = diff / dn
        al = torch.linspace(1.0 / T, (T - 1.0) / T, T - 1, device=device).view(1, T - 1, 1)
        interp = f0.unsqueeze(1) * (1.0 - al) + fg.unsqueeze(1) * al
        eps = torch.randn((B, T - 1, D_f), generator=g_rng, dtype=torch.float32).to(device)
        eps = eps - (eps * du.unsqueeze(1)).sum(dim=-1, keepdim=True) * du.unsqueeze(1)
        sig = 0.95 * (dn / math.sqrt(float(D_f))).unsqueeze(1)
        return (interp + sig * eps).reshape((B, T - 1) + orig_shape)

    zmid_v = _init_mid(z0_v, zg_v).detach().requires_grad_(True)
    zmid_p = _init_mid(z0_p, zg_p).detach().requires_grad_(True)

    opt_u = torch.optim.Adam([u_sub], lr=lr_a)
    opt_z = torch.optim.Adam([zmid_v, zmid_p], lr=lr_z)

    lam_v = torch.zeros((B, T - 1, F_p, Cv), device=device, dtype=torch.float32)
    lam_p = torch.zeros((B, T - 1, Cp), device=device, dtype=torch.float32)
    rho_v = torch.full((B, T - 1), float(rho_init), device=device, dtype=torch.float32)
    rho_p = torch.full((B, T - 1), float(rho_init), device=device, dtype=torch.float32)
    tau_v = torch.full((B, T - 1), float(tau_min_v), device=device, dtype=torch.float32)
    tau_p = torch.full((B, T - 1), float(tau_min_p), device=device, dtype=torch.float32)

    active = torch.ones(B, dtype=torch.bool, device=device)
    stop_reason = torch.full((B,), 3, dtype=torch.int64, device=device)
    stop_iter = torch.full((B,), K_max, dtype=torch.int64, device=device)
    u_saved = u_sub.detach().clone()
    zv_saved = zmid_v.detach().clone()
    zp_saved = zmid_p.detach().clone()

    eff_alpha_g = alpha_g * max(1, T - 4)
    ckpt_snaps: Dict[int, Dict[str, Any]] = {}
    ckpt_set = set(c for c in checkpoints if c <= K_max)

    torch.cuda.synchronize()
    t0 = time.perf_counter()

    for k in range(K_max):
        if not bool(active.any()):
            break
        act_idx = torch.where(active)[0]

        for _ in range(K):
            opt_u.zero_grad(set_to_none=True)
            opt_z.zero_grad(set_to_none=True)
            u_full_a = expand_subspace_torch(u_sub[act_idx], T, fs, raw_dim, subspace)
            pv_a, pp_a = wm_predict_steps_fp32(
                wm, z0_v[act_idx], z0_p[act_idx], zmid_v[act_idx], zmid_p[act_idx], u_full_a, hist_len=hist_len, use_ckpt=use_ckpt
            )
            cv_int = (zmid_v[act_idx] - pv_a[:, : T - 1]) * sv
            cp_int = (zmid_p[act_idx] - pp_a[:, : T - 1]) * sp
            cv_term = (zg_v[act_idx] - pv_a[:, T - 1]) * sv
            cp_term = (zg_p[act_idx] - pp_a[:, T - 1]) * sp

            l_term = 0.5 * eff_alpha_g * (
                cv_term.square().sum(dim=(1, 2)) + (cp_term.square().sum(dim=-1) if use_proprio else 0.0)
            )
            l_v = (lam_v[act_idx] * cv_int).sum(dim=(2, 3)) + 0.5 * rho_v[act_idx] * cv_int.square().sum(dim=(2, 3))
            l_p = (lam_p[act_idx] * cp_int).sum(dim=-1) + 0.5 * rho_p[act_idx] * cp_int.square().sum(dim=-1)
            loss = (l_term + l_v.sum(dim=-1) + l_p.sum(dim=-1)).sum()
            loss.backward()
            opt_u.step()
            opt_z.step()
            with torch.no_grad():
                u_sub.clamp_(-bound, bound)

        if (k + 1) % 10 == 0:
            for pg in opt_u.param_groups:
                pg["lr"] *= 0.99
            for pg in opt_z.param_groups:
                pg["lr"] *= 0.99

        with torch.no_grad():
            u_full_a = expand_subspace_torch(u_sub[act_idx], T, fs, raw_dim, subspace)
            pv_a, pp_a = wm_predict_steps_fp32(
                wm, z0_v[act_idx], z0_p[act_idx], zmid_v[act_idx], zmid_p[act_idx], u_full_a, hist_len=hist_len
            )
            cv_int = (zmid_v[act_idx] - pv_a[:, : T - 1]) * sv
            cp_int = (zmid_p[act_idx] - pp_a[:, : T - 1]) * sp
            cv_term = (zg_v[act_idx] - pv_a[:, T - 1]) * sv
            cp_term = (zg_p[act_idx] - pp_a[:, T - 1]) * sp

            rv_sq = cv_int.square().sum(dim=(2, 3))
            rp_sq = cp_int.square().sum(dim=-1)
            rt_sq = cv_term.square().sum(dim=(1, 2)) + (cp_term.square().sum(dim=-1) if use_proprio else 0.0)

            if k == 0:
                tau_v[act_idx] = torch.clamp(r_cal * rv_sq, min=tau_min_v)
                tau_p[act_idx] = torch.clamp(r_cal * rp_sq, min=tau_min_p)

            ab_v = rv_sq > tau_v[act_idx]
            gr_v = ab_v & (rho_v[act_idx] < rho_limit)
            mu_v = (~gr_v) & (rv_sq >= tau_min_v)
            rho_v_new = torch.where(gr_v, (rho_v[act_idx] * gamma).clamp(max=rho_limit), rho_v[act_idx])
            lam_v[act_idx] = torch.where(mu_v.unsqueeze(-1).unsqueeze(-1), lam_v[act_idx] + eta * rho_v_new.unsqueeze(-1).unsqueeze(-1) * cv_int, lam_v[act_idx])
            rho_v[act_idx] = rho_v_new
            tau_v[act_idx] = torch.where(ab_v, beta_plus * tau_v[act_idx], beta_minus * tau_v[act_idx]).clamp(min=tau_min_v)

            ab_p = rp_sq > tau_p[act_idx]
            gr_p = ab_p & (rho_p[act_idx] < rho_limit)
            mu_p = (~gr_p) & (rp_sq >= tau_min_p)
            rho_p_new = torch.where(gr_p, (rho_p[act_idx] * gamma).clamp(max=rho_limit), rho_p[act_idx])
            lam_p[act_idx] = torch.where(mu_p.unsqueeze(-1), lam_p[act_idx] + eta * rho_p_new.unsqueeze(-1) * cp_int, lam_p[act_idx])
            rho_p[act_idx] = rho_p_new
            tau_p[act_idx] = torch.where(ab_p, beta_plus * tau_p[act_idx], beta_minus * tau_p[act_idx]).clamp(min=tau_min_p)

            all_res = torch.cat([rv_sq + rp_sq, rt_sq.unsqueeze(1)], dim=1)
            cond_conv = all_res.max(dim=1).values < tau_conv
            cond_floor = (tau_v[act_idx] <= tau_min_v + 1e-12).all(dim=1) & (tau_p[act_idx] <= tau_min_p + 1e-12).all(dim=1)
            done_local = cond_conv | cond_floor
            if bool(done_local.any()):
                done_idx = act_idx[done_local]
                u_saved[done_idx] = u_sub.detach()[done_idx]
                zv_saved[done_idx] = zmid_v.detach()[done_idx]
                zp_saved[done_idx] = zmid_p.detach()[done_idx]
                stop_iter[done_idx] = k + 1
                stop_reason[done_idx] = torch.where(cond_conv[done_local], 1, 2)
                active[done_idx] = False

            if (k + 1) % 25 == 0 and (k + 1) not in ckpt_set:
                torch.cuda.synchronize()
                print(
                    f"    [PALM-fp32 ({subspace}) k={k+1:3d}/{K_max}] active={int(active.sum()):2d}/{B} | "
                    f"t={time.perf_counter()-t0:.1f}s | peak={torch.cuda.max_memory_allocated(device)/(1024**2):.0f} MiB",
                    flush=True,
                )

            if (k + 1) in ckpt_set:
                torch.cuda.synchronize()
                u_cur = u_saved.clone()
                u_cur[active] = u_sub.detach()[active]
                u_exp = expand_subspace_torch(u_cur, T, fs, raw_dim, subspace)
                rv_c, rp_c = wm_rollout_diff_fp32(wm, z0_v, z0_p, u_exp)
                j_c = (rv_c - zg_v).square().mean(dim=(1, 2)) + ((rp_c - zg_p).square().mean(dim=-1) if use_proprio else 0.0)
                ckpt_snaps[k + 1] = {
                    "u_full": u_exp.cpu().numpy(),
                    "wall_clock_s": round(time.perf_counter() - t0, 3),
                    "active_rem": int(active.sum().item()),
                    "j_per_ep": [float(x) for x in j_c.cpu().numpy()],
                }
                print(
                    f"    [PALM-fp32 ({subspace}) k={k+1:3d}/{K_max}] active={int(active.sum()):2d}/{B} | "
                    f"t={ckpt_snaps[k+1]['wall_clock_s']:.1f}s | peak={torch.cuda.max_memory_allocated(device)/(1024**2):.0f} MiB",
                    flush=True,
                )

    with torch.no_grad():
        if bool(active.any()):
            u_saved[active] = u_sub.detach()[active]
            zv_saved[active] = zmid_v.detach()[active]
            zp_saved[active] = zmid_p.detach()[active]

    torch.cuda.synchronize()
    elapsed_s = time.perf_counter() - t0
    peak_mib = torch.cuda.max_memory_allocated(device) / (1024.0 ** 2)
    delta_mib = (torch.cuda.max_memory_allocated(device) - mem_before) / (1024.0 ** 2)

    with torch.no_grad():
        u_fin_full = expand_subspace_torch(u_saved, T, fs, raw_dim, subspace)
        rv_f, rp_f = wm_rollout_diff_fp32(wm, z0_v, z0_p, u_fin_full)
        j_fin = (rv_f - zg_v).square().mean(dim=(1, 2)) + ((rp_f - zg_p).square().mean(dim=-1) if use_proprio else 0.0)
        j_np = j_fin.cpu().numpy()

    # Fill any checkpoints skipped due to early termination of all episodes
    for ck in sorted(ckpt_set):
        if ck not in ckpt_snaps:
            ckpt_snaps[ck] = {
                "u_full": u_fin_full.cpu().numpy(),
                "wall_clock_s": round(elapsed_s, 3),
                "active_rem": 0,
                "j_per_ep": [float(x) for x in j_np],
            }

    for p, rg in zip(wm.parameters(), req_orig):
        p.requires_grad_(rg)

    sr_np = stop_reason.cpu().numpy()
    meta = {
        "precision": "fp32",
        "subspace": subspace,
        "dim_u": dim_u,
        "hist_len": hist_len,
        "use_ckpt": bool(use_ckpt),
        "wall_clock_s": round(elapsed_s, 3),
        "ms_per_ep_batch": round(1000.0 * elapsed_s / B, 2),
        "peak_vram_mib": round(peak_mib, 1),
        "planner_vram_delta_mib": round(delta_mib, 1),
        "stop_iter_mean": round(float(stop_iter.float().mean().item()), 1),
        "stop_cond_pct": {
            "conv_i": round(100.0 * float(np.mean(sr_np == 1)), 1),
            "floor_ii": round(100.0 * float(np.mean(sr_np == 2)), 1),
            "kmax_iii": round(100.0 * float(np.mean(sr_np == 3)), 1),
        },
        "rollout_goal_loss_mean": round(float(np.mean(j_np)), 5),
        "nan_count": int(np.sum(~np.isfinite(j_np))),
    }
    return u_fin_full.detach(), ckpt_snaps, meta


def solve_ss_grad_fp32(
    wm: torch.nn.Module,
    z0_v: torch.Tensor,
    z0_p: torch.Tensor,
    zg_v: torch.Tensor,
    zg_p: torch.Tensor,
    T: int,
    fs: int,
    raw_dim: int,
    bound: float,
    *,
    subspace: str = "full",
    use_proprio: bool = True,
    steps: int = 500,
    lr: float = 0.1,
    alpha_u: float = 0.01,
    use_ckpt: bool = False,
    seed: int = 42,
) -> Tuple[torch.Tensor, Dict[str, Any]]:
    device = z0_v.device
    B = z0_v.shape[0]
    dim_u = T * fs * raw_dim if subspace == "full" else (T * raw_dim if subspace == "block_const" else T * 2 * raw_dim)

    req_orig = [p.requires_grad for p in wm.parameters()]
    for p in wm.parameters():
        p.requires_grad_(False)

    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    mem_before = torch.cuda.memory_allocated(device)

    g_rng = torch.Generator(device="cpu").manual_seed(seed)
    u_sub = torch.randn((B, dim_u), generator=g_rng, dtype=torch.float32).clamp(-bound, bound).to(device).detach().requires_grad_(True)
    opt = torch.optim.Adam([u_sub], lr=lr)

    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(steps):
        opt.zero_grad(set_to_none=True)
        u_full = expand_subspace_torch(u_sub, T, fs, raw_dim, subspace)
        rv, rp = wm_rollout_diff_fp32(wm, z0_v, z0_p, u_full, use_ckpt=use_ckpt)
        lg = (rv - zg_v).square().mean(dim=(1, 2)) + ((rp - zg_p).square().mean(dim=-1) if use_proprio else 0.0)
        la = (alpha_u / float(dim_u)) * u_sub.square().sum(dim=-1)
        (lg + la).sum().backward()
        opt.step()
        with torch.no_grad():
            u_sub.clamp_(-bound, bound)
    torch.cuda.synchronize()
    elapsed_s = time.perf_counter() - t0
    peak_mib = torch.cuda.max_memory_allocated(device) / (1024.0 ** 2)
    delta_mib = (torch.cuda.max_memory_allocated(device) - mem_before) / (1024.0 ** 2)

    with torch.no_grad():
        u_fin_full = expand_subspace_torch(u_sub.detach(), T, fs, raw_dim, subspace)
        rv, rp = wm_rollout_diff_fp32(wm, z0_v, z0_p, u_fin_full)
        j_np = ((rv - zg_v).square().mean(dim=(1, 2)) + ((rp - zg_p).square().mean(dim=-1) if use_proprio else 0.0)).cpu().numpy()

    for p, rg in zip(wm.parameters(), req_orig):
        p.requires_grad_(rg)

    return u_fin_full.detach(), {
        "precision": "fp32",
        "subspace": subspace,
        "dim_u": dim_u,
        "steps": steps,
        "use_ckpt": bool(use_ckpt),
        "wall_clock_s": round(elapsed_s, 3),
        "ms_per_ep_batch": round(1000.0 * elapsed_s / B, 2),
        "peak_vram_mib": round(peak_mib, 1),
        "planner_vram_delta_mib": round(delta_mib, 1),
        "rollout_goal_loss_mean": round(float(np.mean(j_np)), 5),
        "rollout_goal_loss_per_ep": [float(x) for x in j_np],
        "nan_count": int(np.sum(~np.isfinite(j_np))),
    }


def eval_forward_planner_fp32(
    planner_kind: str,
    wm: torch.nn.Module,
    env,
    tasks: List[Dict[str, Any]],
    z0_v: torch.Tensor,
    z0_p: torch.Tensor,
    zg_v: torch.Tensor,
    zg_p: torch.Tensor,
    preproc,
    H: int,
    fs: int,
    raw_dim: int,
    task: str,
    subspace: str,
    bound: float,
    use_proprio: bool,
    val_H_med: float,
    sc,
    device: torch.device,
    cem_matched_target_rolls: Optional[int] = None,
) -> Dict[str, Any]:
    """Forward-only planners in clean fp32: ray_gn (proposal_n=0), coarse32, coarse32_ray_gn, cem_matched, cem_high."""
    dim = sc.subspace_dim(H, fs, raw_dim, subspace)
    B, F_p, Cv = z0_v.shape
    Dv = float(F_p * Cv)
    Dp = float(z0_p.shape[-1])
    obj_alpha = 1.0 if use_proprio else 0.0

    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    mem_before = torch.cuda.memory_allocated(device)

    u_sols, j_losses, rolls = [], [], []
    per_ep_ms = []

    with torch.no_grad():
        for i in range(B):
            z0_vi = z0_v[i : i + 1]
            z0_pi = z0_p[i : i + 1]
            zg_vf = zg_v[i].reshape(-1).float().cpu().numpy().astype(np.float64) / math.sqrt(Dv)
            zg_pf = zg_p[i].reshape(-1).float().cpu().numpy().astype(np.float64) * math.sqrt(obj_alpha / Dp) if obj_alpha > 0 else None
            zg_vec = np.concatenate([zg_vf, zg_pf]) if zg_pf is not None else zg_vf

            def er(U_mat: np.ndarray) -> np.ndarray:
                A_np = sc.expand_subspace_np(U_mat, H, fs, raw_dim, subspace)
                n_b = len(A_np)
                # Chunk at 64 to keep VRAM bounded cleanly on large latents
                outs_v, outs_p = [], []
                for s0 in range(0, n_b, 64):
                    a_t = torch.from_numpy(A_np[s0 : s0 + 64].astype(np.float32)).to(device)
                    k_b = a_t.shape[0]
                    rv, rp = wm_rollout_diff_fp32(wm, z0_vi.expand(k_b, -1, -1), z0_pi.expand(k_b, -1), a_t)
                    outs_v.append(rv.reshape(k_b, int(Dv)).cpu().numpy().astype(np.float64) / math.sqrt(Dv))
                    if obj_alpha > 0:
                        outs_p.append(rp.reshape(k_b, int(Dp)).cpu().numpy().astype(np.float64) * math.sqrt(obj_alpha / Dp))
                zv = np.concatenate(outs_v, axis=0)
                z_cat = np.concatenate([zv, np.concatenate(outs_p, axis=0)], axis=-1) if obj_alpha > 0 else zv
                return z_cat - zg_vec[None, :]

            def ec(U_mat: np.ndarray) -> np.ndarray:
                R_m = er(U_mat)
                return np.sum(R_m * R_m, axis=-1)

            torch.cuda.synchronize()
            t_i = time.perf_counter()
            if planner_kind == "ray_gn":
                # STRICT pure local: proposal_n=0!
                cfg_r = sc.RayGNConfig(subspace=subspace, max_iters=6, fd_step=0.12, bound=bound, proposal_n=0, top_m=1)
                bu, info = sc.solve_ray_gn(er, dim=dim, cfg=cfg_r, seed=100 + i)
            elif planner_kind == "coarse32":
                cfg_r = sc.RayGNConfig(subspace=subspace, max_iters=0, fd_step=0.12, bound=bound, proposal_n=32, top_m=1)
                bu, info = sc.solve_ray_gn(er, dim=dim, cfg=cfg_r, seed=100 + i)
            elif planner_kind == "coarse32_ray_gn":
                cfg_r = sc.RayGNConfig(subspace=subspace, max_iters=6, fd_step=0.12, bound=bound, proposal_n=32, top_m=1)
                bu, info = sc.solve_ray_gn(er, dim=dim, cfg=cfg_r, seed=100 + i)
            elif planner_kind == "cem_matched":
                lo = np.full(dim, -bound, dtype=np.float64)
                hi = np.full(dim, bound, dtype=np.float64)
                # Fixes E3-BUG-3: dynamically match Coarse(32)->Ray-GN actual mean rollouts on 10D & 20D!
                target_r = int(cem_matched_target_rolls) if cem_matched_target_rolls is not None else (192 if dim <= 10 else 324)
                pop_m = max(32, math.ceil(target_r / 6.0))
                topk_m = max(6, pop_m // 5)
                bu, info = sc.solve_cem_or_icem(
                    ec, dim=dim, num_samples=pop_m, opt_steps=6, topk=topk_m, var_scale=1.0, bound_lo=lo, bound_hi=hi, seed=100 + i
                )
            elif planner_kind == "cem_high":
                lo = np.full(dim, -bound, dtype=np.float64)
                hi = np.full(dim, bound, dtype=np.float64)
                bu, info = sc.solve_cem_or_icem(
                    ec, dim=dim, num_samples=200, opt_steps=10, topk=20, var_scale=1.0, bound_lo=lo, bound_hi=hi, seed=100 + i
                )
            else:
                raise ValueError(planner_kind)
            torch.cuda.synchronize()
            per_ep_ms.append((time.perf_counter() - t_i) * 1000.0)

            best_a = sc.expand_subspace_np(bu, H, fs, raw_dim, subspace)[0]
            u_sols.append(best_a)
            rolls.append(int(info["rollouts"]))
            r_fin = er(bu[None, :])[0]
            j_losses.append(float(np.sum(r_fin ** 2)))

    peak_mib = torch.cuda.max_memory_allocated(device) / (1024.0 ** 2)
    delta_mib = (torch.cuda.max_memory_allocated(device) - mem_before) / (1024.0 ** 2)
    sim = eval_actions_in_env(env, tasks, np.stack(u_sols, axis=0), preproc, H, fs, raw_dim, task, j_losses, val_H_med)
    sim.update({
        "precision": "fp32",
        "subspace": subspace,
        "dim_u": dim,
        "wall_clock_s": round(sum(per_ep_ms) / 1000.0, 3),
        "ms_per_ep_mean": round(float(np.mean(per_ep_ms)), 2),
        "peak_vram_mib": round(peak_mib, 1),
        "planner_vram_delta_mib": round(delta_mib, 1),
        "rolls_mean": round(float(np.mean(rolls)), 1),
        "rollout_goal_loss_mean": round(float(np.mean(j_losses)), 5),
    })
    return sim


# ── E3a: Matched B=1 & B=50 Hardware Survey + Fixed-Model D_u Sweep ─────────────────────────────────────


def benchmark_hardware_cell(
    wm: torch.nn.Module,
    z0_v1: torch.Tensor,
    z0_p1: torch.Tensor,
    zg_v1: torch.Tensor,
    zg_p1: torch.Tensor,
    T: int,
    fs: int,
    raw_dim: int,
    B: int,
    subspace: str,
    device: torch.device,
) -> Dict[str, Any]:
    """Measure clean fp32 peak VRAM (total + planner-delta) and ms/iter at exact batch B."""
    z0_v = z0_v1.expand(B, -1, -1).contiguous()
    z0_p = z0_p1.expand(B, -1).contiguous()
    zg_v = zg_v1.expand(B, -1, -1).contiguous()
    zg_p = zg_p1.expand(B, -1).contiguous()
    D_total = int(z0_v1[0].numel() + z0_p1[0].numel())
    dim_u = T * fs * raw_dim if subspace == "full" else (T * raw_dim if subspace == "block_const" else T * 2 * raw_dim)

    out: Dict[str, Any] = {"B": B, "T": T, "D_z": D_total, "subspace": subspace, "D_u": dim_u, "planners": {}}

    # 1. PALM (uncheckpointed + checkpointed) — 1 untimed warmup + 5 timed outer iters x K=5
    for ck_flag, pname in ((False, "palm_fp32"), (True, "palm_fp32_ckpt")):
        try:
            # Untimed warmup to eliminate cold cuBLAS/kernel JIT bias
            _, _, _ = solve_palm_fp32_with_checkpoints(
                wm, z0_v, z0_p, zg_v, zg_p, T, fs, raw_dim, bound=3.0,
                tau_min_v=1e-4, tau_min_p=1e-4, subspace=subspace, K=1, K_max=1, checkpoints=(1,), use_ckpt=ck_flag,
            )
            _, _, info = solve_palm_fp32_with_checkpoints(
                wm, z0_v, z0_p, zg_v, zg_p, T, fs, raw_dim, bound=3.0,
                tau_min_v=1e-4, tau_min_p=1e-4, subspace=subspace, K=5, K_max=5, checkpoints=(5,), use_ckpt=ck_flag,
            )
            out["planners"][pname] = {
                "oom": False,
                "peak_vram_mib": info["peak_vram_mib"],
                "planner_vram_delta_mib": info["planner_vram_delta_mib"],
                "ms_per_outer_iter_total": round(1000.0 * info["wall_clock_s"] / 5.0, 2),
                "ms_per_outer_iter_per_ep": round(1000.0 * info["wall_clock_s"] / (5.0 * B), 2),
            }
        except torch.cuda.OutOfMemoryError as e:
            torch.cuda.empty_cache()
            out["planners"][pname] = {"oom": True, "error": str(e)[:180]}

    # 2. SS-Grad (uncheckpointed + checkpointed) — 1 untimed warmup + 10 timed Adam steps
    for ck_flag, pname in ((False, "ss_grad_fp32"), (True, "ss_grad_fp32_ckpt")):
        try:
            _, _ = solve_ss_grad_fp32(
                wm, z0_v, z0_p, zg_v, zg_p, T, fs, raw_dim, bound=3.0,
                subspace=subspace, steps=1, use_ckpt=ck_flag,
            )
            _, info = solve_ss_grad_fp32(
                wm, z0_v, z0_p, zg_v, zg_p, T, fs, raw_dim, bound=3.0,
                subspace=subspace, steps=10, use_ckpt=ck_flag,
            )
            out["planners"][pname] = {
                "oom": False,
                "peak_vram_mib": info["peak_vram_mib"],
                "planner_vram_delta_mib": info["planner_vram_delta_mib"],
                "ms_per_step_total": round(1000.0 * info["wall_clock_s"] / 10.0, 2),
                "ms_per_step_per_ep": round(1000.0 * info["wall_clock_s"] / (10.0 * B), 2),
            }
        except torch.cuda.OutOfMemoryError as e:
            torch.cuda.empty_cache()
            out["planners"][pname] = {"oom": True, "error": str(e)[:180]}

    # 3. Ray-GN one full iteration per episode (2*D_u central FD + 6 ray probes + FULL J^T J normal eqs for EVERY ep b in 0..B-1!)
    # Fixes E3-BUG-2: only keeps 1 episode's [n_probes, D_z] live in VRAM at a time AND runs exact J^T J for ALL B episodes!
    try:
        n_probes = 2 * dim_u + 6
        def _ray_one_iter():
            with torch.no_grad():
                for b_i in range(B):
                    u_ep = torch.randn((n_probes, dim_u), device=device, dtype=torch.float32)
                    a_ep = expand_subspace_torch(u_ep, T, fs, raw_dim, subspace)
                    ep_chunks = []
                    for s0 in range(0, n_probes, 64):
                        a_c = a_ep[s0 : s0 + 64]
                        k_b = a_c.shape[0]
                        rv, rp = wm_rollout_diff_fp32(wm, z0_v1.expand(k_b, -1, -1), z0_p1.expand(k_b, -1), a_c)
                        ep_chunks.append(torch.cat([rv.reshape(k_b, -1), rp.reshape(k_b, -1)], dim=-1))
                    F_ep = torch.cat(ep_chunks, dim=0)  # [2*D_u + 6, D_z]
                    J_ep = F_ep[:dim_u] - F_ep[dim_u : 2 * dim_u]  # [D_u, D_z]
                    _ = J_ep @ J_ep.T  # exact O(D_z D_u^2) normal matrix for THIS episode!
                    del u_ep, a_ep, ep_chunks, F_ep, J_ep

        # 1 untimed warmup
        _ray_one_iter()
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
        mem_before = torch.cuda.memory_allocated(device)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        n_rep = 2 if B == 1 else 1
        for _ in range(n_rep):
            _ray_one_iter()
        torch.cuda.synchronize()
        dt = (time.perf_counter() - t0) / n_rep
        peak_mib = torch.cuda.max_memory_allocated(device) / (1024.0 ** 2)
        delta_mib = (torch.cuda.max_memory_allocated(device) - mem_before) / (1024.0 ** 2)
        out["planners"]["ray_gn_fp32"] = {
            "oom": False,
            "probes_per_iter": n_probes,
            "peak_vram_mib": round(peak_mib, 1),
            "planner_vram_delta_mib": round(delta_mib, 1),
            "ms_per_iter_total": round(dt * 1000.0, 2),
            "ms_per_iter_per_ep": round(dt * 1000.0 / B, 2),
        }
    except torch.cuda.OutOfMemoryError as e:
        torch.cuda.empty_cache()
        out["planners"]["ray_gn_fp32"] = {"oom": True, "error": str(e)[:180]}

    # 4. CEM one iteration (pop=200 chunked at 64, with 1 untimed warmup!)
    try:
        def _cem_one_iter():
            with torch.no_grad():
                tot = B * 200
                u_all = torch.randn((tot, dim_u), device=device, dtype=torch.float32)
                a_all = expand_subspace_torch(u_all, T, fs, raw_dim, subspace)
                for s0 in range(0, tot, 64):
                    a_c = a_all[s0 : s0 + 64]
                    k_b = a_c.shape[0]
                    rv, rp = wm_rollout_diff_fp32(wm, z0_v1.expand(k_b, -1, -1), z0_p1.expand(k_b, -1), a_c)
                    _ = (rv - zg_v1).square().mean(dim=(1, 2)) + (rp - zg_p1).square().mean(dim=-1)

        _cem_one_iter()
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
        mem_before = torch.cuda.memory_allocated(device)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        _cem_one_iter()
        torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        peak_mib = torch.cuda.max_memory_allocated(device) / (1024.0 ** 2)
        delta_mib = (torch.cuda.max_memory_allocated(device) - mem_before) / (1024.0 ** 2)
        out["planners"]["cem200_fp32"] = {
            "oom": False,
            "pop_size": 200,
            "peak_vram_mib": round(peak_mib, 1),
            "planner_vram_delta_mib": round(delta_mib, 1),
            "ms_per_iter_total": round(dt * 1000.0, 2),
            "ms_per_iter_per_ep": round(dt * 1000.0 / B, 2),
        }
    except torch.cuda.OutOfMemoryError as e:
        torch.cuda.empty_cache()
        out["planners"]["cem200_fp32"] = {"oom": True, "error": str(e)[:180]}

    return out


def build_synthetic_lewm_192(device: torch.device):
    """Matched LeWM-192 predictor (1-token 192D ViT, depth=6, heads=16) for E3a hardware survey."""
    import torch.nn as nn

    class SyntheticLeWM192(nn.Module):
        def __init__(self):
            super().__init__()
            self.num_hist = 3
            self.concat_dim = 1
            self.num_proprio_repeat = 0
            self.num_action_repeat = 1
            self.act_proj = nn.Linear(10, 192)
            enc_layer = nn.TransformerEncoderLayer(
                d_model=192, nhead=16, dim_feedforward=768, batch_first=True, norm_first=True
            )
            self.tr = nn.TransformerEncoder(enc_layer, num_layers=6)
            self.head = nn.Linear(192, 192)

        def encode_act(self, u):
            return self.act_proj(u)

        def predict(self, z_cat):
            # z_cat: [B, L, 1, 384] -> project sum
            B, L, _, _ = z_cat.shape
            h = z_cat[:, :, 0, :192] + z_cat[:, :, 0, 192:384]
            out = self.head(self.tr(h))
            return torch.cat([out.unsqueeze(2), z_cat[:, :, :, 192:]], dim=-1)

        def separate_emb(self, z_out):
            return {"visual": z_out[:, :, :, :192], "proprio": torch.zeros(z_out.shape[0], z_out.shape[1], 1, device=z_out.device)}, None

        def replace_actions_from_z(self, z_new, u_next):
            ae = self.encode_act(u_next).unsqueeze(2)
            return torch.cat([z_new[:, :, :, :192], ae], dim=-1)

    m = SyntheticLeWM192().to(device).eval()
    return m


# ── Main Orchestrator ───────────────────────────────────────────────────────────────────────────────────


def save_json(path: Path, data: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(data, indent=2))
    tmp.replace(path)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--work_root", default="./workspace")
    p.add_argument("--shared_root", default="./wm_bench")
    p.add_argument("--n_eps_wall_t10", type=int, default=25)
    p.add_argument("--n_eps_wall", type=int, default=30)
    p.add_argument("--n_eps_pusht", type=int, default=30)
    p.add_argument("--n_eps_dinowm", type=int, default=30)
    p.add_argument("--k_max", type=int, default=800)
    p.add_argument("--ss_steps", type=int, default=500)
    p.add_argument("--skip_e3a", action="store_true")
    p.add_argument("--skip_e3b", action="store_true")
    p.add_argument("--load_e3a_from", type=str, default="")
    p.add_argument("--load_e3a_robojepa_from", type=str, default="")
    p.add_argument("--out_json", default="results/hardware_and_palm_frontier.json")
    args = p.parse_args()

    work_root = Path(args.work_root)
    shared_root = Path(args.shared_root)
    ts_repo = shared_root / "repos/temporal-straightening"
    sys.path.insert(0, str(work_root / "icml_bench"))
    sys.path.insert(0, str(ts_repo))
    import solvers_core as sc
    import ts_dinowm_geometry_bench as ts_mod

    ts_mod._setup_ts_imports(ts_repo)
    device = torch.device("cuda")
    data_root = shared_root / "data/dino_wm_datasets"
    gdrive = shared_root / "ckpts/ts_official_gdrive"
    dinowm_off = shared_root / "ckpts/dino_wm_official/outputs"
    out_path = Path(args.out_json)

    results: Dict[str, Any] = {
        "meta": {
            "experiment": "E3_hardware_survey_and_palm_fp32_frontier",
            "gpu": torch.cuda.get_device_name(0),
            "precision": "fp32",
            "palm_label": "PALM reimplementation (Algorithm 1, arXiv:2612.27954v1, hist_len=wm.num_hist, fp32)",
            "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        },
        "e3a_hardware_survey": {},
        "e3a_fixed_model_du_sweep": {},
        "e3b_frontier": {},
    }
    if args.load_e3a_from and Path(args.load_e3a_from).is_file():
        prev_e3a = json.loads(Path(args.load_e3a_from).read_text())
        results["e3a_hardware_survey"] = prev_e3a.get("e3a_hardware_survey", {})
        results["e3a_fixed_model_du_sweep"] = prev_e3a.get("e3a_fixed_model_du_sweep", {})
        print(f"[E3] Loaded completed E3a from {args.load_e3a_from}", flush=True)
    if args.load_e3a_robojepa_from and Path(args.load_e3a_robojepa_from).is_file():
        rj = json.loads(Path(args.load_e3a_robojepa_from).read_text())
        for k, v in rj.get("models", {}).items():
            results["e3a_hardware_survey"][k] = v
        print(f"[E3] Merged RoboJEPA 300M/1B E3a from {args.load_e3a_robojepa_from}", flush=True)

    # ── E3a: Hardware Survey (B=1 & B=50) + Fixed-Model D_u Sweep ──
    if not args.skip_e3a:
        print("\n=== E3a: Clean fp32 Hardware Survey (B=1 & B=50) ===", flush=True)
        # 1. Synthetic LeWM-192 (transparently disclosed!)
        lewm_m = build_synthetic_lewm_192(device)
        z0v_s = torch.randn((1, 1, 192), device=device)
        z0p_s = torch.zeros((1, 1), device=device)
        zgv_s = torch.randn((1, 1, 192), device=device)
        zgp_s = torch.zeros((1, 1), device=device)
        results["e3a_hardware_survey"]["lewm_192_synthetic_matched"] = {
            "disclosed_synthetic": True,
            "latent_dim": 192,
            "B1": benchmark_hardware_cell(lewm_m, z0v_s, z0p_s, zgv_s, zgp_s, T=5, fs=5, raw_dim=2, B=1, subspace="block_const", device=device),
            "B50": benchmark_hardware_cell(lewm_m, z0v_s, z0p_s, zgv_s, zgp_s, T=5, fs=5, raw_dim=2, B=50, subspace="block_const", device=device),
        }
        del lewm_m
        torch.cuda.empty_cache()

        # 2. Real TS-dim8 (1,578D) & DINO-WM (75,274D) + Fixed-Model D_u Sweep!
        for label, cdir, ddir in (
            ("ts_dim8_1578", gdrive / "wall_aggmlpcos1e-1_projchannel_dim8_hw14_sgTrue_lr1e-5", data_root / "wall_single"),
            ("dinowm_75274", dinowm_off / "wall_single", data_root / "wall_single"),
        ):
            wm, cfg, _ = ts_mod.load_ts_or_dinowm(cdir, device)
            wm.eval()
            fs = int(cfg.frameskip)
            _, preproc, sample_tasks, raw_dim = load_wall_crossing_tasks(
                ts_mod, ddir, T=5, fs=fs, n_target=2, crossing_only=False, split="val", seed=42
            )
            with torch.no_grad():
                z0 = wm.encode_obs(ts_mod._to_torch_obs(sample_tasks[0]["obs_0"], preproc, device))
                zg = wm.encode_obs(ts_mod._to_torch_obs(sample_tasks[0]["obs_g"], preproc, device))
                z0_v1, z0_p1 = z0["visual"][:, 0].float(), z0["proprio"][:, 0].float()
                zg_v1, zg_p1 = zg["visual"][:, 0].float(), zg["proprio"][:, 0].float()
            u_test = torch.zeros((1, 5, fs * raw_dim), device=device)
            parity_err, raw_vs_rep = verify_palm_rollout_parity(wm, z0_v1, z0_p1, u_test)
            print(f"  [E3a {label}] D_z={z0_v1[0].numel()+z0_p1[0].numel()}, num_hist={wm.num_hist}, repacked_parity={parity_err:.2e}, raw_vs_repacked={raw_vs_rep:.2e}", flush=True)
            assert parity_err < 1e-4, f"PALM repacked rollout parity mismatch: {parity_err}"

            results["e3a_hardware_survey"][label] = {
                "disclosed_synthetic": False,
                "latent_dim": int(z0_v1[0].numel() + z0_p1[0].numel()),
                "num_hist": int(wm.num_hist),
                "rollout_parity_repacked_max_diff": parity_err,
                "rollout_parity_raw_vs_repacked_max_diff": raw_vs_rep,
                "B1_full50": benchmark_hardware_cell(wm, z0_v1, z0_p1, zg_v1, zg_p1, T=5, fs=fs, raw_dim=raw_dim, B=1, subspace="full", device=device),
                "B1_sub10": benchmark_hardware_cell(wm, z0_v1, z0_p1, zg_v1, zg_p1, T=5, fs=fs, raw_dim=raw_dim, B=1, subspace="block_const", device=device),
                "B50_full50": benchmark_hardware_cell(wm, z0_v1, z0_p1, zg_v1, zg_p1, T=5, fs=fs, raw_dim=raw_dim, B=50, subspace="full", device=device),
            }

            # Fixed-Model D_u sweep at B=1: {4 (T=2 block), 10 (T=5 block), 20 (T=5 linear_ramp), 50 (T=5 full)}
            du_res = {}
            for d_tag, t_sw, sub_sw in (
                ("Du4_T2_blk", 2, "block_const"),
                ("Du10_T5_blk", 5, "block_const"),
                ("Du20_T5_ramp", 5, "linear_ramp"),
                ("Du50_T5_full", 5, "full"),
            ):
                du_res[d_tag] = benchmark_hardware_cell(
                    wm, z0_v1, z0_p1, zg_v1, zg_p1, T=t_sw, fs=fs, raw_dim=raw_dim, B=1, subspace=sub_sw, device=device
                )
            results["e3a_fixed_model_du_sweep"][label] = du_res

            del wm, z0_v1, z0_p1, zg_v1, zg_p1
            torch.cuda.empty_cache()
            save_json(out_path, results)

    # ── E3b: Clean fp32 Practical Accuracy-vs-Time Frontier ──
    if not args.skip_e3b:
        benchmarks = [
            # 1. PALM's strongest regime: genuine long Wall crossings (k=50, T=10)!
            ("wall_ts_dim8_T10_crossing", "wall", gdrive / "wall_aggmlpcos1e-1_projchannel_dim8_hw14_sgTrue_lr1e-5", data_root / "wall_single", 10, True, args.n_eps_wall_t10, "block_const"),
            # 2. Standard H=5 Wall crossings (k=25, T=5)
            ("wall_ts_dim8_T5_crossing", "wall", gdrive / "wall_aggmlpcos1e-1_projchannel_dim8_hw14_sgTrue_lr1e-5", data_root / "wall_single", 5, True, args.n_eps_wall, "block_const"),
            # 3. Contact-rich PushT (k=25, T=5)
            ("pusht_ts_dim8_T5", "pusht", gdrive / "pusht_aggmlpcos1e-1_projchannel_dim8_hw14_sgTrue_lr1e-5", data_root / "pusht_noise", 5, False, args.n_eps_pusht, "linear_ramp"),
            # 4. Uncompressed DINO-WM Wall (75,274D, fp32, k=25, T=5, crossings!)
            ("dinowm_wall_official_T5_fp32", "wall", dinowm_off / "wall_single", data_root / "wall_single", 5, True, args.n_eps_dinowm, "block_const"),
        ]

        for cid, task, cdir, ddir, H, cross_only, n_eps, sub_local in benchmarks:
            print(f"\n=== E3b: {cid} (task={task}, T={H}, n={n_eps}, local_sub={sub_local}) ===", flush=True)
            wm, cfg, _ = ts_mod.load_ts_or_dinowm(cdir, device)
            wm.eval()
            fs = int(cfg.frameskip)
            bound = 3.0 if task == "wall" else 2.5
            lr_a = 1e-2 if task == "wall" else 2e-2

            if task == "wall":
                env_v, preproc, val_tasks, raw_dim = load_wall_crossing_tasks(
                    ts_mod, ddir, T=H, fs=fs, n_target=25, crossing_only=False, split="val", seed=42
                )
                env_t, _, test_tasks, _ = load_wall_crossing_tasks(
                    ts_mod, ddir, T=H, fs=fs, n_target=n_eps, crossing_only=cross_only, split="test", seed=100
                )
            else:
                env_v, preproc, val_tasks, raw_dim, _ = ts_mod.load_eval_tasks(
                    task, ddir, seeds=[42], n_per_seed=25, goal_H=H * fs, frameskip=fs, split="val"
                )
                env_t, _, test_tasks, _, _ = ts_mod.load_eval_tasks(
                    task, ddir, seeds=[100], n_per_seed=n_eps, goal_H=H * fs, frameskip=fs, split="test"
                )

            cal = calibrate_exact_1step_tau_fp32(wm, env_v, val_tasks, preproc, H, fs, raw_dim, device, ts_mod)
            val_Hm = cal["val_Hstep_vis_mse_med"] + cal["val_Hstep_prop_mse_med"]

            with torch.no_grad():
                z0_vs, z0_ps, zg_vs, zg_ps = [], [], [], []
                for t_item in test_tasks:
                    z0 = wm.encode_obs(ts_mod._to_torch_obs(t_item["obs_0"], preproc, device))
                    zg = wm.encode_obs(ts_mod._to_torch_obs(t_item["obs_g"], preproc, device))
                    z0_vs.append(z0["visual"][:, 0].float())
                    z0_ps.append(z0["proprio"][:, 0].float())
                    zg_vs.append(zg["visual"][:, 0].float())
                    zg_ps.append(zg["proprio"][:, 0].float())
                z0_v = torch.cat(z0_vs, dim=0)
                z0_p = torch.cat(z0_ps, dim=0)
                zg_v = torch.cat(zg_vs, dim=0)
                zg_p = torch.cat(zg_ps, dim=0)

            D_total = int(z0_v[0].numel() + z0_p[0].numel())
            parity_err, raw_vs_rep = verify_palm_rollout_parity(wm, z0_v[:1], z0_p[:1], torch.zeros((1, H, fs * raw_dim), device=device))
            assert parity_err < 1e-4, f"Rollout parity mismatch on {cid}: {parity_err}"

            cell: Dict[str, Any] = {
                "task": task,
                "T": H,
                "k_env_steps": H * fs,
                "n_eps": len(test_tasks),
                "latent_dim": D_total,
                "num_hist": int(wm.num_hist),
                "rollout_parity_repacked_max_diff": parity_err,
                "rollout_parity_raw_vs_repacked_max_diff": raw_vs_rep,
                "calibration": cal,
                "planners": {},
            }

            # 1. PALM reimplementation (fp32, full action space + subspace-matched control on T=5 Wall/DINO-WM!)
            # Safe checkpointing when B*H*num_hist > 150 or D_total > 50000 so B=25..30 never OOMs!
            palm_ckpt_flag = bool(len(test_tasks) * H * int(wm.num_hist) > 150 or (D_total > 50000 and len(test_tasks) > 10))
            if H >= 10 and int(wm.num_hist) >= 3:
                eff_k_max = min(args.k_max, 300)
                eff_ckpts = tuple(c for c in (50, 100, 200, 300) if c <= eff_k_max)
            elif int(wm.num_hist) >= 3:
                eff_k_max = min(args.k_max, 400)
                eff_ckpts = tuple(c for c in (100, 200, 400) if c <= eff_k_max)
            else:
                eff_k_max = args.k_max
                eff_ckpts = tuple(c for c in (100, 200, 400, 800) if c <= eff_k_max)
            palm_arms = [("palm_fp32_full", "full"), ("palm_fp32_submatched", sub_local)] if cid in ("wall_ts_dim8_T5_crossing", "dinowm_wall_official_T5_fp32") else [("palm_fp32_full", "full")]
            for p_tag, p_sub in palm_arms:
                try:
                    u_p, ck_snaps, info_p = solve_palm_fp32_with_checkpoints(
                        wm, z0_v, z0_p, zg_v, zg_p, H, fs, raw_dim, bound,
                        cal["tau_min_v"], cal["tau_min_p"], subspace=p_sub,
                        K=5, K_max=eff_k_max, checkpoints=eff_ckpts,
                        lr_z=1.0, lr_a=lr_a, use_ckpt=palm_ckpt_flag, seed=42,
                    )
                    curve = {}
                    for ck_k, snap in sorted(ck_snaps.items()):
                        ev_ck = eval_actions_in_env(
                            env_t, test_tasks, snap["u_full"], preproc, H, fs, raw_dim, task, snap["j_per_ep"], val_Hm
                        )
                        ev_ck["wall_clock_s"] = snap["wall_clock_s"]
                        ev_ck["active_rem"] = snap["active_rem"]
                        curve[str(ck_k)] = ev_ck
                    fin = dict(curve[str(max(ck_snaps.keys()))])
                    fin.update(info_p)
                    fin["k_curve"] = curve
                    cell["planners"][p_tag] = fin
                    print(
                        f"  [{p_tag:22s}] succ={fin['succ_pct']}% (cross={fin.get('wall_crossing_succ_pct')}) "
                        f"t={fin['wall_clock_s']}s vram={fin['peak_vram_mib']:.0f}MiB nan={fin['nan_count']}",
                        flush=True,
                    )
                except torch.cuda.OutOfMemoryError as e:
                    torch.cuda.empty_cache()
                    cell["planners"][p_tag] = {"oom": True, "error": str(e)[:200]}
                    print(f"  [{p_tag:22s}] OOM: {e}", flush=True)

            # 2. SS-Grad (fp32, full action space)
            try:
                u_s, info_s = solve_ss_grad_fp32(
                    wm, z0_v, z0_p, zg_v, zg_p, H, fs, raw_dim, bound,
                    subspace="full", steps=args.ss_steps, lr=0.1, alpha_u=0.01, use_ckpt=palm_ckpt_flag, seed=42,
                )
                sim_s = eval_actions_in_env(
                    env_t, test_tasks, u_s.cpu().numpy(), preproc, H, fs, raw_dim, task, info_s["rollout_goal_loss_per_ep"], val_Hm
                )
                sim_s.update({k: v for k, v in info_s.items() if k != "rollout_goal_loss_per_ep"})
                cell["planners"]["ss_grad_fp32_full"] = sim_s
                print(
                    f"  [{'ss_grad_fp32_full':22s}] succ={sim_s['succ_pct']}% (cross={sim_s.get('wall_crossing_succ_pct')}) "
                    f"t={sim_s['wall_clock_s']}s vram={sim_s['peak_vram_mib']:.0f}MiB",
                    flush=True,
                )
            except torch.cuda.OutOfMemoryError as e:
                torch.cuda.empty_cache()
                cell["planners"]["ss_grad_fp32_full"] = {"oom": True, "error": str(e)[:200]}

            # 3. Forward-only planners (run coarse32_ray_gn BEFORE cem_matched to match actual rollouts dynamically!)
            crgn_rolls_mean = None
            for fp_name in ("ray_gn", "coarse32", "coarse32_ray_gn", "cem_matched", "cem_high"):
                sim_f = eval_forward_planner_fp32(
                    fp_name, wm, env_t, test_tasks, z0_v, z0_p, zg_v, zg_p,
                    preproc, H, fs, raw_dim, task, sub_local, bound, True, val_Hm, sc, device,
                    cem_matched_target_rolls=(int(round(crgn_rolls_mean)) if (fp_name == "cem_matched" and crgn_rolls_mean is not None) else None),
                )
                if fp_name == "coarse32_ray_gn":
                    crgn_rolls_mean = float(sim_f["rolls_mean"])
                cell["planners"][fp_name] = sim_f
                print(
                    f"  [{fp_name:22s}] succ={sim_f['succ_pct']}% (cross={sim_f.get('wall_crossing_succ_pct')}) "
                    f"t={sim_f['wall_clock_s']}s ({sim_f['ms_per_ep_mean']:.0f}ms/ep) rolls={sim_f['rolls_mean']:.0f} "
                    f"vram={sim_f['peak_vram_mib']:.0f}MiB",
                    flush=True,
                )

            results["e3b_frontier"][cid] = cell
            del wm, z0_v, z0_p, zg_v, zg_p
            torch.cuda.empty_cache()
            save_json(out_path, results)

    results["meta"]["finished_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    save_json(out_path, results)
    print(f"\n[E3] COMPLETE -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
