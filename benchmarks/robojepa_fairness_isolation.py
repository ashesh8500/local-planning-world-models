#!/usr/bin/env python3
"""E4 (Appendix Fairness & Causal Isolation Controls on RoboJEPA 300M, H=1, EMBODIMENT=2).

Design locks from Phase 2 (#183, #187, #188):
  - E4a (ObjectReach 300M, n=20 canonical setups from setups/objreach.txt, PAPER=1):
      Complete 2x2 Radius (rho in {0.10, 0.30} m) x Patch Weighting (q in {0, 4}) factorial
      for BOTH Ray-GN (proposal_n=0, central FD, max_iters=6) AND CEM-128 (4 iters x 32 pop = 128,
      with CEM init_std retuned proportionally to rho: 0.10 at rho=0.10, 0.30 at rho=0.30!).
      Exact paired McNemar (success) and Wilcoxon signed-rank (final d_phys & reward).
  - E4b (Reach 300M, n=20 canonical setups from setups/reach.txt, PAPER=1, box=0.10):
      6-arm causal isolation holding acceptance, init, warm-start, stopping, and bounds identical:
        1. gn_1x_fixed_lam   : alpha=(1.0,),             damp=(1.0,)
        2. gn_1x_4damp       : alpha=(1.0,),             damp=(0.25, 1.0, 4.0, 16.0)
        3. ray_gn_fixed_lam  : alpha=(0.25..16.0),       damp=(1.0,)
        4. ray_gn_full       : alpha=(0.25..16.0),       damp=(0.25, 1.0, 4.0, 16.0)
        5. seq_expanding_ls  : sequential expanding line search (1->2->4->8->16 one-by-one!)
        6. rand_dir_matched  : budget-matched random-direction ray search (replaces d_GN!)
      Logs exact mean rollouts/step, sequential GPU calls/step, ms/step, success %, d_phys, reward.

Runs in-process in $E001/env/bin/python with incremental per-setup checkpointing (--resume).
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import multiprocessing as mp
import os
import sys
import time
import traceback
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np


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


# ── Exact Paired Nonparametric Tests (Pure NumPy/Math — No SciPy Dependency Required) ───────────────────


def mcnemar_exact_p(succ_a: List[bool], succ_b: List[bool]) -> Dict[str, Any]:
    b_01 = sum(1 for a, b in zip(succ_a, succ_b) if (not a) and b)
    c_10 = sum(1 for a, b in zip(succ_a, succ_b) if a and (not b))
    n_disc = b_01 + c_10
    if n_disc == 0:
        return {"n_disc": 0, "a_only": c_10, "b_only": b_01, "p_exact": 1.0}
    k = min(b_01, c_10)
    p = 2.0 * sum(math.comb(n_disc, i) * (0.5 ** n_disc) for i in range(k + 1))
    return {"n_disc": n_disc, "a_only": c_10, "b_only": b_01, "p_exact": round(min(1.0, p), 5)}


def wilcoxon_signed_rank_p(x: List[float], y: List[float]) -> Dict[str, Any]:
    diffs = np.asarray(x, dtype=np.float64) - np.asarray(y, dtype=np.float64)
    nz = diffs[np.abs(diffs) > 1e-12]
    n = len(nz)
    if n == 0:
        return {"n_nz": 0, "median_diff": 0.0, "p_approx": 1.0}
    abs_d = np.abs(nz)
    order = np.argsort(abs_d)
    ranks = np.empty(n, dtype=np.float64)
    i = 0
    while i < n:
        j = i + 1
        while j < n and abs_d[order[j]] == abs_d[order[i]]:
            j += 1
        ranks[order[i:j]] = 0.5 * (i + j + 1)
        i = j
    w_plus = float(ranks[nz > 0].sum())
    w_minus = float(ranks[nz < 0].sum())
    mean_w = n * (n + 1) / 4.0
    std_w = math.sqrt(n * (n + 1) * (2 * n + 1) / 24.0)
    z = (abs(w_plus - mean_w) - 0.5) / max(std_w, 1e-12)
    p_two = math.erfc(max(0.0, z) / math.sqrt(2.0))
    return {
        "n_nz": int(n),
        "median_diff": round(float(np.median(diffs)), 4),
        "mean_diff": round(float(np.mean(diffs)), 4),
        "w_plus": round(w_plus, 2),
        "w_minus": round(w_minus, 2),
        "p_approx": round(float(min(1.0, p_two)), 5),
    }


def median_iqr(vals: List[float]) -> Dict[str, Any]:
    arr = np.asarray([v for v in vals if v is not None and math.isfinite(v)], dtype=np.float64)
    if len(arr) == 0:
        return {"n": 0, "median": None, "q25": None, "q75": None, "mean": None}
    q25, med, q75 = np.percentile(arr, [25.0, 50.0, 75.0])
    return {
        "n": int(len(arr)),
        "median": round(float(med), 4),
        "q25": round(float(q25), 4),
        "q75": round(float(q75), 4),
        "mean": round(float(arr.mean()), 4),
    }


# ── Custom Isolation Solvers (E4b Arms 5 & 6: Sequential Expanding LS & Budget-Matched Random Dir) ──────


class CountingProblem:
    """Problem wrapper counting exact total rollouts AND sequential GPU batch calls."""

    def __init__(self, domain, scorer, eval_fn, device="cuda"):
        self.domain = domain
        self.box = domain.box
        self.maxnorm = domain.maxnorm
        self.score = scorer
        self.device = device
        self._eval_fn = eval_fn
        self.rollouts = 0
        self.seq_calls = 0
        self.kw = {}

    def features(self, X):
        self.rollouts += int(X.shape[0])
        self.seq_calls += 1
        return self._eval_fn(X)


def run_seq_expanding_ls(
    problem: CountingProblem,
    R: int,
    domain,
    warm_x,
    max_iters: int = 6,
    fd_step: float = 0.02,
    max_rollouts: int = 128,
):
    """GN-FD with SEQUENTIAL expanding line search (alpha=1->2->4->8->16 one-by-one), exact L1-IRLS parity!"""
    import torch
    from ray_gn import accumulate_normal_equations, build_fd_stencil, solve_constrained_lm

    u = domain.project_torch(warm_x.detach().float().cpu())
    F_u = problem.features(u.unsqueeze(0))
    J_u = float(problem.score.J(F_u)[0].item())
    lam = 1e-3
    alphas_seq = (1.0, 2.0, 4.0, 8.0, 16.0)

    for _ in range(max_iters):
        if problem.rollouts + 2 * 3 * R >= max_rollouts:
            break
        # Exact ray_gn.py central FD stencil + L1-IRLS normal equations!
        stencil, denoms = build_fd_stencil(u, domain, fd_step=fd_step, fd_mode="central")
        F_st = problem.features(stencil)
        H_mat, g_vec = accumulate_normal_equations(
            F_base=F_u,
            F_stencil=F_st,
            denoms=denoms,
            goal=problem.score.goal,
            view_weights=problem.score.w,
            loss="l1",
            fd_mode="central",
            delta_frac=0.1,
            delta_floor=1e-8,
            patch_w=problem.score.pw,
        )
        scale_h = max(float(np.trace(H_mat)) / max(H_mat.shape[0], 1), 1e-12)
        d_gn = solve_constrained_lm(H_mat, g_vec, u.numpy(), lam * scale_h, domain)
        if float(np.linalg.norm(d_gn)) < 5e-4:
            break

        # Evaluate alpha = 1, 2, 4, 8, 16 SEQUENTIALLY (1 rollout per GPU call!), stopping when J stops improving
        best_a_u, best_a_F, best_a_J = None, None, J_u
        for a in alphas_seq:
            if problem.rollouts >= max_rollouts:
                break
            u_try = domain.project_torch(u + float(a) * torch.from_numpy(d_gn.reshape(R, 3)).float())
            F_try = problem.features(u_try.unsqueeze(0))
            J_try = float(problem.score.J(F_try)[0].item())
            if J_try < best_a_J - 1e-9:
                best_a_u, best_a_F, best_a_J = u_try, F_try, J_try
            else:
                if best_a_u is not None:
                    break
                if a == 1.0 and problem.rollouts < max_rollouts:
                    u_bt = domain.project_torch(u + 0.25 * torch.from_numpy(d_gn.reshape(R, 3)).float())
                    F_bt = problem.features(u_bt.unsqueeze(0))
                    J_bt = float(problem.score.J(F_bt)[0].item())
                    if J_bt < best_a_J - 1e-9:
                        best_a_u, best_a_F, best_a_J = u_bt, F_bt, J_bt
                        break
        if best_a_u is not None:
            u, F_u, J_u = best_a_u, best_a_F, best_a_J
            lam = max(lam * 0.5, 1e-6)
        else:
            lam = min(lam * 4.0, 1e2)
            if lam >= 1e2:
                break
    return u.numpy(), J_u


def run_cem_best_box(
    problem: CountingProblem,
    R: int,
    domain,
    warm_x,
    cem_iters: int = 4,
    pop_size: int = 32,
    elites: int = 6,
    init_std: float = 0.10,
    max_rollouts: int = 128,
):
    """Bug-free CEM returning strictly best_X ever evaluated across all iterations (Fixes E4-BUG-5!)."""
    import torch

    mu = domain.project_torch(warm_x.detach().float().cpu())
    sigma = torch.full((R, 3), float(init_std), dtype=torch.float32)
    best_x = mu.clone()
    best_J = math.inf
    used = 0

    for it in range(cem_iters):
        pop = min(pop_size, max_rollouts - used)
        if pop <= 0:
            break
        X_pop = domain.project_torch(mu.unsqueeze(0) + sigma.unsqueeze(0) * torch.randn(pop, R, 3))
        if it == 0:
            X_pop[0] = mu
        F_pop = problem.features(X_pop)
        J_pop = problem.score.J(F_pop).detach().float().cpu()
        J_clean = torch.where(torch.isfinite(J_pop), J_pop, torch.full_like(J_pop, math.inf))
        used += len(X_pop)

        idx = torch.argsort(J_clean)
        if float(J_clean[idx[0]].item()) < best_J:
            best_J = float(J_clean[idx[0]].item())
            best_x = X_pop[idx[0]].clone()

        k_e = max(1, min(elites, len(X_pop)))
        el_X = X_pop[idx[:k_e]]
        new_mu = el_X.mean(dim=0)
        new_sig = el_X.std(dim=0, unbiased=False) if k_e > 1 else torch.full_like(sigma, 1e-4)
        mu = domain.project_torch(new_mu)
        sigma = (0.7 * sigma + 0.3 * new_sig).clamp_min(1e-4)

    return best_x.numpy(), float(best_J)


def run_rand_dir_matched(problem: CountingProblem, R: int, domain, warm_x, target_rollouts: int = 72, seed: int = 0):
    """Budget-matched random-direction ray search (6 parallel rays along random unit direction per iter)."""
    import torch

    rng = np.random.default_rng(seed)
    u = domain.project_torch(warm_x.detach().float().cpu())
    F_u = problem.features(u.unsqueeze(0))
    J_u = float(problem.score.J(F_u)[0].item())
    ray_scales = (0.005, 0.02, 0.04, 0.08, 0.12, 0.20)

    while problem.rollouts + len(ray_scales) <= target_rollouts:
        d = rng.normal(0.0, 1.0, size=(R, 3)).astype(np.float32)
        d /= max(float(np.linalg.norm(d)), 1e-8)
        cands = torch.stack([domain.project_torch(u + float(s) * torch.from_numpy(d)) for s in ray_scales], dim=0)
        F_c = problem.features(cands)
        J_c = problem.score.J(F_c).cpu().numpy()
        bi = int(np.argmin(J_c))
        if float(J_c[bi]) < J_u - 1e-9:
            u, F_u, J_u = cands[bi], F_c[bi : bi + 1], float(J_c[bi])
    return u.numpy(), J_u


# ── Episode Runner (In-Process RoboCasa + RoboJEPA 300M, H=1, EMBODIMENT=2) ────────────────────────────


def _plan_single_step(
    wm: Any,
    wm_state: Any,
    scorer: Any,
    domain: Any,
    arm_name: str,
    device: str,
    seed: int,
    step_idx: int,
    cem_init_std: float,
    rand_target_rollouts: int,
) -> Tuple[np.ndarray, int, int, float]:
    """Execute one serialized, uncontended GPU planning step and return (a7, rolls, seq_calls, plan_ms)."""
    import torch
    from core import rollout_features, to_actions
    from ray_gn import GNConfig, gn_fd_optimize

    warm_x = torch.zeros((1, 3), dtype=torch.float32)  # H=1 shifted plan is zero

    def _eval_wm(X):
        A_t = to_actions(X.detach().float().to(device))
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16, enabled=True):
            return rollout_features(wm_state, A_t, wm.step, device, use_cache=True, repeat=2, count=False).float()

    prob = CountingProblem(domain, scorer, _eval_wm, device=device)
    torch.manual_seed(seed * 100 + step_idx)
    np.random.seed((seed * 100 + step_idx) % (2**31 - 1))

    torch.cuda.synchronize()
    t_p = time.perf_counter()

    if arm_name == "ray_gn" or arm_name == "ray_gn_full":
        cfg = GNConfig(
            loss="l1", fd_mode="central", fd_step=0.02, max_iters=6, max_rollouts=128,
            damping_multipliers=(0.25, 1.0, 4.0, 16.0),
            step_alphas=(0.25, 1.0, 2.0, 4.0, 8.0, 16.0),
        )
        res = gn_fd_optimize(prob, 1, domain, cfg, warm=warm_x, rollout_getter=lambda: prob.rollouts)
        u_act = res.best_X.detach().cpu().numpy()
    elif arm_name == "gn_1x_fixed_lam":
        cfg = GNConfig(
            loss="l1", fd_mode="central", fd_step=0.02, max_iters=6, max_rollouts=128,
            damping_multipliers=(1.0,), step_alphas=(1.0,),
        )
        res = gn_fd_optimize(prob, 1, domain, cfg, warm=warm_x, rollout_getter=lambda: prob.rollouts)
        u_act = res.best_X.detach().cpu().numpy()
    elif arm_name == "gn_1x_4damp":
        cfg = GNConfig(
            loss="l1", fd_mode="central", fd_step=0.02, max_iters=6, max_rollouts=128,
            damping_multipliers=(0.25, 1.0, 4.0, 16.0), step_alphas=(1.0,),
        )
        res = gn_fd_optimize(prob, 1, domain, cfg, warm=warm_x, rollout_getter=lambda: prob.rollouts)
        u_act = res.best_X.detach().cpu().numpy()
    elif arm_name == "ray_gn_fixed_lam":
        cfg = GNConfig(
            loss="l1", fd_mode="central", fd_step=0.02, max_iters=6, max_rollouts=128,
            damping_multipliers=(1.0,), step_alphas=(0.25, 1.0, 2.0, 4.0, 8.0, 16.0),
        )
        res = gn_fd_optimize(prob, 1, domain, cfg, warm=warm_x, rollout_getter=lambda: prob.rollouts)
        u_act = res.best_X.detach().cpu().numpy()
    elif arm_name == "seq_expanding_ls":
        u_act, _ = run_seq_expanding_ls(prob, 1, domain, warm_x, max_iters=6, fd_step=0.02, max_rollouts=128)
    elif arm_name == "rand_dir_matched":
        u_act, _ = run_rand_dir_matched(prob, 1, domain, warm_x, target_rollouts=rand_target_rollouts, seed=seed * 100 + step_idx)
    elif arm_name == "cem128":
        # 4 iters x 32 pop = 128 rollouts, init_std retuned to match domain radius, strictly returns best_X!
        u_act, _ = run_cem_best_box(prob, 1, domain, warm_x, cem_iters=4, pop_size=32, elites=6, init_std=cem_init_std, max_rollouts=128)
    else:
        raise ValueError(f"Unknown arm: {arm_name}")

    torch.cuda.synchronize()
    plan_ms = (time.perf_counter() - t_p) * 1000.0
    a7 = np.array([float(u_act[0, 0]), float(u_act[0, 1]), float(u_act[0, 2]), 0.0, 0.0, 0.0, 0.0], dtype=np.float32)
    return a7, int(prob.rollouts), int(prob.seq_calls), float(plan_ms)


def _cpu_worker_loop(wid: int, work_q: Any, req_q: Any, resp_q: Any, total_steps: int) -> None:
    """CPU-only MuJoCo/EGL worker: never imports torch/CUDA; overlaps env.reset/step while GPU server runs serialized plans."""
    os.environ["MUJOCO_GL"] = "egl"
    os.environ["PYOPENGL_PLATFORM"] = "egl"
    _bootstrap()
    env = None
    cur_env_key = None
    try:
        from action_components import split_7d_action
        from probe_geometry import _extract_images, _reset_kwargs, create_inprocess_env

        while True:
            item = work_q.get()
            if item is None:
                break
            phase, task, sc, obj, sd, arm_specs, init_ray_rolls = item
            ekey = (task, sc, obj)
            if ekey != cur_env_key:
                if env is not None and hasattr(env, "close"):
                    env.close()
                if task == "objreach":
                    env = create_inprocess_env("objreach", scene=sc, paper=True, object_name=obj)
                else:
                    env = create_inprocess_env("reach", scene=sc, paper=True)
                cur_env_key = ekey

            # Compute goal reset ONCE per (sc, obj, sd): _object_reach_target_world / _reach_goal_world persist across init resets!
            goal_obs, _ = env.reset(**_reset_kwargs(task, "goal", sd, sc, True, object_name=obj))
            goal_key = (phase, task, sc, obj, sd)
            req_q.put(("encode_goal", wid, goal_key, _extract_images(goal_obs)))
            ack = resp_q.get()
            if ack[0] != "ok":
                raise RuntimeError(f"Unexpected encode_goal ack: {ack!r}")

            ray_full_rolls = int(init_ray_rolls)
            d_key = "reach_distance_to_goal" if task == "reach" else "object_reach_distance_to_goal"
            r_key = "reach_reward" if task == "reach" else "object_reach_reward"
            d0_key = "reach_d0" if task == "reach" else "object_reach_d0"

            for ak, aname, rad, box, maxnorm, ppow, cstd in arm_specs:
                init_obs, _ = env.reset(**_reset_kwargs(task, "init", sd, sc, True, object_name=obj))
                cur_obs = init_obs
                d0 = float(init_obs.get(d0_key, 0.0))
                step_rolls, step_seq, step_ms = [], [], []
                step_dists, step_rews = [], []
                succeeded = False
                fell = False
                t_ep = time.time()

                for step_idx in range(total_steps):
                    imgs = _extract_images(cur_obs)
                    pose_meta: Dict[str, Any] = {}
                    for pk in ("pose", "proprio_robocasa"):
                        if pk in cur_obs:
                            pose_meta[pk] = np.asarray(cur_obs[pk], dtype=np.float32)
                    req_q.put((
                        "plan_step", wid, goal_key, imgs, pose_meta, aname,
                        (float(rad), float(box), float(maxnorm)), int(ppow),
                        int(step_idx), int(sd), float(cstd), int(ray_full_rolls),
                    ))
                    tag, a7, rolls, seq_calls, plan_ms = resp_q.get()
                    if tag != "step_ok":
                        raise RuntimeError(f"Unexpected plan_step resp: {tag!r}")
                    step_rolls.append(int(rolls))
                    step_seq.append(int(seq_calls))
                    step_ms.append(float(plan_ms))

                    cur_obs, rew, _, info = env.step(split_7d_action(a7))
                    d_now = float(info.get(d_key, cur_obs.get(d_key, float("nan"))))
                    r_now = float(info.get(r_key, rew))
                    step_dists.append(d_now)
                    step_rews.append(r_now)
                    if info.get("object_reach_object_fell"):
                        fell = True
                    if info.get("success"):
                        succeeded = True
                        break

                rec: Dict[str, Any] = {
                    "d0_m": round(d0, 4),
                    "final_d_m": round(float(step_dists[-1]), 4) if step_dists else None,
                    "min_d_m": round(float(min(step_dists)), 4) if step_dists else None,
                    "final_rew": round(float(step_rews[-1]), 4) if step_rews else None,
                    "max_rew": round(float(max(step_rews)), 4) if step_rews else None,
                    "success": bool(succeeded),
                    "object_fell": bool(fell) if task == "objreach" else None,
                    "steps_taken": len(step_dists),
                    "mean_rollouts_per_step": round(float(np.mean(step_rolls)), 2),
                    "mean_seq_calls_per_step": round(float(np.mean(step_seq)), 2),
                    "mean_plan_ms_per_step": round(float(np.mean(step_ms)), 1),
                    "ep_wall_s": round(time.time() - t_ep, 2),
                    "arm_key": ak,
                    "scene": int(sc),
                    "seed": int(sd),
                }
                if phase == "e4a":
                    rec.update({"planner": aname, "radius": float(rad), "patch_pow": int(ppow), "object": obj})
                elif ak == "ray_gn_full":
                    ray_full_rolls = max(84, int(math.ceil(rec["mean_rollouts_per_step"])))

                req_q.put(("record", wid, phase, rec))
                _ = resp_q.get()

            req_q.put(("release_goal", wid, goal_key))
            _ = resp_q.get()

        req_q.put(("worker_done", wid, None))
    except Exception:
        req_q.put(("worker_done", wid, traceback.format_exc()))
    finally:
        if env is not None and hasattr(env, "close"):
            try:
                env.close()
            except Exception:
                pass


def _run_parallel_phase(
    items: List[Tuple[Any, ...]],
    n_workers: int,
    total_steps: int,
    wm: Any,
    device: str,
    payload: Dict[str, Any],
    out_path: str,
) -> None:
    """Serve serialized GPU planning to N CPU-only MuJoCo/EGL workers with incremental atomic JSON saves."""
    if not items:
        return
    from core import ActionDomain, Scorer, patch_weights
    from probe_geometry import _build_wm_state, _encode_images_dict

    n_w = max(1, min(int(n_workers), len(items)))
    ctx = mp.get_context("spawn")
    work_q = ctx.Queue()
    req_q = ctx.Queue()
    resp_qs = [ctx.Queue() for _ in range(n_w)]

    for it in items:
        work_q.put(it)
    for _ in range(n_w):
        work_q.put(None)

    procs = [
        ctx.Process(target=_cpu_worker_loop, args=(wid, work_q, req_q, resp_qs[wid], total_steps), daemon=False)
        for wid in range(n_w)
    ]
    for pr in procs:
        pr.start()

    goal_cache: Dict[Any, Any] = {}
    scorer_cache: Dict[int, Any] = {}
    alive = n_w
    worker_errors: List[str] = []

    try:
        while alive > 0:
            msg = req_q.get()
            kind = msg[0]
            if kind == "encode_goal":
                _, wid, goal_key, imgs = msg
                goal_cache[goal_key] = _encode_images_dict(wm, imgs, device)
                resp_qs[wid].put(("ok",))
            elif kind == "plan_step":
                _, wid, goal_key, imgs, pose_meta, aname, dom_tuple, ppow, step_idx, sd, cstd, rand_rolls = msg
                rad, box, maxnorm = dom_tuple
                dom_kind = "ball" if box <= 0.0 else "box"
                domain = ActionDomain(kind=dom_kind, radius=rad, box=box, maxnorm=maxnorm, embodiment_id=2)
                obs_feat = _encode_images_dict(wm, imgs, device)
                wm_state = _build_wm_state(wm, obs_feat, pose_meta, embodiment_id=2, device=device)
                goal_feat = goal_cache[goal_key]
                if step_idx == 0:
                    pw = patch_weights(wm_state, goal_feat, ppow) if ppow > 0 else None
                    scorer_cache[wid] = Scorer(goal_feat, [0.5, 0.5], device, patch_w=pw)
                a7, rolls, seq_calls, plan_ms = _plan_single_step(
                    wm, wm_state, scorer_cache[wid], domain, aname, device, sd, step_idx, cstd, rand_rolls
                )
                resp_qs[wid].put(("step_ok", a7, rolls, seq_calls, plan_ms))
            elif kind == "record":
                _, wid, phase, rec = msg
                if phase == "e4a":
                    payload["e4a_records"].append(rec)
                    save_json(out_path, payload)
                    print(
                        f"[E4a sc={rec['scene']} sd={rec['seed']} {rec['object']:6s} | {rec['arm_key']:15s}] "
                        f"succ={int(rec['success'])} d={rec['final_d_m']:.3f} rew={rec['final_rew']:.3f} "
                        f"rolls={rec['mean_rollouts_per_step']:.0f} ms={rec['mean_plan_ms_per_step']:.0f}",
                        flush=True,
                    )
                else:
                    payload["e4b_records"].append(rec)
                    save_json(out_path, payload)
                    print(
                        f"[E4b sc={rec['scene']} sd={rec['seed']} | {rec['arm_key']:17s}] "
                        f"succ={int(rec['success'])} d={rec['final_d_m']:.3f} rew={rec['final_rew']:.3f} "
                        f"rolls={rec['mean_rollouts_per_step']:.1f} seq={rec['mean_seq_calls_per_step']:.1f} "
                        f"ms={rec['mean_plan_ms_per_step']:.0f}",
                        flush=True,
                    )
                resp_qs[wid].put(("ok",))
            elif kind == "release_goal":
                _, wid, goal_key = msg
                goal_cache.pop(goal_key, None)
                scorer_cache.pop(wid, None)
                resp_qs[wid].put(("ok",))
            elif kind == "worker_done":
                _, wid, err = msg
                alive -= 1
                if err is not None:
                    worker_errors.append(f"Worker {wid} failed:\n{err}")
                    print(f"[ERROR] Worker {wid} failed:\n{err}", flush=True)
            else:
                raise RuntimeError(f"Unknown message kind: {kind!r}")
    finally:
        for pr in procs:
            pr.join(timeout=30)
            if pr.is_alive():
                pr.terminate()

    if worker_errors:
        raise RuntimeError("\n".join(worker_errors))


def run_h1_episode(
    task: str,
    env: Any,
    wm: Any,
    goal_obs: Dict[str, Any],
    init_obs: Dict[str, Any],
    arm_name: str,
    domain: Any,
    patch_pow: int,
    device: str,
    total_steps: int = 18,
    seed: int = 0,
    cem_init_std: float = 0.10,
    rand_target_rollouts: int = 128,
) -> Dict[str, Any]:
    from action_components import split_7d_action
    from core import Scorer, patch_weights
    from probe_geometry import _build_wm_state, _encode_images_dict, _extract_images

    goal_feat = _encode_images_dict(wm, _extract_images(goal_obs), device)
    init_feat = _encode_images_dict(wm, _extract_images(init_obs), device)
    init_wm_state = _build_wm_state(wm, init_feat, init_obs, embodiment_id=2, device=device)
    pw = patch_weights(init_wm_state, goal_feat, patch_pow) if patch_pow > 0 else None
    scorer = Scorer(goal_feat, [0.5, 0.5], device, patch_w=pw)

    cur_obs = init_obs
    d_key = "reach_distance_to_goal" if task == "reach" else "object_reach_distance_to_goal"
    r_key = "reach_reward" if task == "reach" else "object_reach_reward"
    d0 = float(init_obs.get("reach_d0" if task == "reach" else "object_reach_d0", 0.0))

    step_rolls, step_seq, step_ms = [], [], []
    step_dists, step_rews = [], []
    succeeded = False
    fell = False

    t_ep = time.time()
    for step_idx in range(total_steps):
        obs_feat = _encode_images_dict(wm, _extract_images(cur_obs), device)
        wm_state = _build_wm_state(wm, obs_feat, cur_obs, embodiment_id=2, device=device)
        a7, rolls, seq_calls, plan_ms = _plan_single_step(
            wm, wm_state, scorer, domain, arm_name, device, seed, step_idx, cem_init_std, rand_target_rollouts
        )
        step_ms.append(plan_ms)
        step_rolls.append(rolls)
        step_seq.append(seq_calls)

        cur_obs, rew, _, info = env.step(split_7d_action(a7))
        d_now = float(info.get(d_key, cur_obs.get(d_key, float("nan"))))
        r_now = float(info.get(r_key, rew))
        step_dists.append(d_now)
        step_rews.append(r_now)
        if info.get("object_reach_object_fell"):
            fell = True
        if info.get("success"):
            succeeded = True
            break

    return {
        "d0_m": round(d0, 4),
        "final_d_m": round(float(step_dists[-1]), 4) if step_dists else None,
        "min_d_m": round(float(min(step_dists)), 4) if step_dists else None,
        "final_rew": round(float(step_rews[-1]), 4) if step_rews else None,
        "max_rew": round(float(max(step_rews)), 4) if step_rews else None,
        "success": bool(succeeded),
        "object_fell": bool(fell) if task == "objreach" else None,
        "steps_taken": len(step_dists),
        "mean_rollouts_per_step": round(float(np.mean(step_rolls)), 2),
        "mean_seq_calls_per_step": round(float(np.mean(step_seq)), 2),
        "mean_plan_ms_per_step": round(float(np.mean(step_ms)), 1),
        "ep_wall_s": round(time.time() - t_ep, 2),
    }


def load_setups_file(root: str, task: str, n_max: int) -> List[Tuple[int, int, str]]:
    path = os.path.join(root, "code_final", "setups", f"{task}.txt")
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if not s or s.startswith("#"):
                continue
            parts = s.split()
            rows.append((int(parts[0]), int(parts[1]), parts[2] if len(parts) >= 3 else "banana"))
    return rows[:n_max]


def save_json(path: str, data: Dict[str, Any]) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)
    os.replace(tmp, path)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--n-setups", type=int, default=20)
    p.add_argument("--total-steps", type=int, default=18)
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--skip-e4a", action="store_true")
    p.add_argument("--skip-e4b", action="store_true")
    p.add_argument("--out", default="results/robojepa_fairness_isolation.json")
    p.add_argument("--resume", action="store_true")
    args = p.parse_args()

    os.environ["MUJOCO_GL"] = "egl"
    os.environ["PYOPENGL_PLATFORM"] = "egl"
    os.environ.setdefault("PLAN_CHUNK", "16")
    root, repo, models = _bootstrap()

    import torch
    from app.robo_jepa.world_model import WorldModel
    from core import ActionDomain
    from probe_geometry import _patch_offline_torch_hub, _reset_kwargs, _resolve_weights_filename, create_inprocess_env

    _patch_offline_torch_hub()
    device = "cuda"

    payload: Dict[str, Any] = {
        "meta": {
            "experiment": "E4_appendix_fairness_and_causal_isolation",
            "model": "wm-300m (cooldown_300m_300k.pth.tar)",
            "horizon": 1,
            "embodiment_id": 2,
            "n_setups": args.n_setups,
            "total_steps": args.total_steps,
            "gpu": torch.cuda.get_device_name(0),
            "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        },
        "e4a_records": [],
        "e4b_records": [],
        "e4a_summary": {},
        "e4b_summary": {},
    }
    if args.resume and os.path.isfile(args.out):
        with open(args.out, "r", encoding="utf-8") as f:
            payload = json.load(f)

    done_e4a = {(r["arm_key"], r["scene"], r["seed"]) for r in payload["e4a_records"]}
    done_e4b = {(r["arm_key"], r["scene"], r["seed"]) for r in payload["e4b_records"]}

    ckpt_dir, wfile = _resolve_weights_filename(models, "300m", step="300k")
    wm = WorldModel.load_pretrained(
        ckpt_dir, load_encoder=True, load_decoder=False, load_compiled=False, device=device, weights_filename=wfile
    )
    wm.to(device)
    wm.transition_model.eval()
    wm.encoder.eval()

    # ── E4a: ObjectReach 2x2 Radius x Patch Factorial (Ray-GN vs CEM-128) ──
    if not args.skip_e4a:
        setups = load_setups_file(root, "objreach", args.n_setups)
        e4a_arms = [
            ("ray_gn_r010_p0", "ray_gn", 0.10, 0, 0.10),
            ("ray_gn_r010_p4", "ray_gn", 0.10, 4, 0.10),
            ("ray_gn_r030_p0", "ray_gn", 0.30, 0, 0.30),
            ("ray_gn_r030_p4", "ray_gn", 0.30, 4, 0.30),
            ("cem128_r010_p0", "cem128", 0.10, 0, 0.10),
            ("cem128_r010_p4", "cem128", 0.10, 4, 0.10),
            ("cem128_r030_p0", "cem128", 0.30, 0, 0.30),
            ("cem128_r030_p4", "cem128", 0.30, 4, 0.30),
        ]
        # Group by (scene, obj) so env is rebuilt minimally
        by_group: Dict[Tuple[int, str], List[int]] = {}
        for sc, sd, obj in setups:
            by_group.setdefault((sc, obj), []).append(sd)

        if args.workers > 0:
            e4a_items = []
            for (sc, obj), seeds in by_group.items():
                for sd in seeds:
                    needed = [
                        (ak, aname, rad, 0.0, rad, ppow, cstd)
                        for ak, aname, rad, ppow, cstd in e4a_arms
                        if (ak, sc, sd) not in done_e4a
                    ]
                    if needed:
                        e4a_items.append(("e4a", "objreach", sc, obj, sd, needed, 128))
            print(f"[E4a] Launching {len(e4a_items)} setup units across {min(args.workers, max(1, len(e4a_items)))} CPU workers + 1 serialized GPU planner", flush=True)
            _run_parallel_phase(e4a_items, args.workers, args.total_steps, wm, device, payload, args.out)
        else:
            for (sc, obj), seeds in by_group.items():
                need = any((ak, sc, sd) not in done_e4a for sd in seeds for ak, *_ in e4a_arms)
                if not need:
                    continue
                env = create_inprocess_env("objreach", scene=sc, paper=True, object_name=obj)
                try:
                    for sd in seeds:
                        if not any((ak, sc, sd) not in done_e4a for ak, *_ in e4a_arms):
                            continue
                        goal_obs, _ = env.reset(**_reset_kwargs("objreach", "goal", sd, sc, True, object_name=obj))
                        for ak, aname, rad, ppow, cstd in e4a_arms:
                            if (ak, sc, sd) in done_e4a:
                                continue
                            init_obs, _ = env.reset(**_reset_kwargs("objreach", "init", sd, sc, True, object_name=obj))
                            dom = ActionDomain(kind="ball", radius=rad, box=0.0, maxnorm=rad, embodiment_id=2)
                            rec = run_h1_episode(
                                "objreach", env, wm, goal_obs, init_obs, aname, dom, ppow, device,
                                total_steps=args.total_steps, seed=sd, cem_init_std=cstd,
                            )
                            rec.update({"arm_key": ak, "planner": aname, "radius": rad, "patch_pow": ppow, "scene": sc, "seed": sd, "object": obj})
                            payload["e4a_records"].append(rec)
                            done_e4a.add((ak, sc, sd))
                            save_json(args.out, payload)
                            print(f"[E4a sc={sc} sd={sd} {obj:6s} | {ak:15s}] succ={int(rec['success'])} d={rec['final_d_m']:.3f} rew={rec['final_rew']:.3f} rolls={rec['mean_rollouts_per_step']:.0f} ms={rec['mean_plan_ms_per_step']:.0f}", flush=True)
                finally:
                    if hasattr(env, "close"):
                        env.close()

        # Summarize E4a + exact paired McNemar / Wilcoxon
        e4a_sum: Dict[str, Any] = {"arms": {}, "paired_comparisons": {}}
        for ak, *_ in e4a_arms:
            recs = [r for r in payload["e4a_records"] if r["arm_key"] == ak]
            if recs:
                e4a_sum["arms"][ak] = {
                    "n": len(recs),
                    "success_pct": round(100.0 * float(np.mean([r["success"] for r in recs])), 1),
                    "final_d_m": median_iqr([r["final_d_m"] for r in recs]),
                    "final_rew": median_iqr([r["final_rew"] for r in recs]),
                    "mean_rollouts": round(float(np.mean([r["mean_rollouts_per_step"] for r in recs])), 1),
                    "mean_plan_ms": round(float(np.mean([r["mean_plan_ms_per_step"] for r in recs])), 1),
                }
        by_k = {(r["arm_key"], r["scene"], r["seed"]): r for r in payload["e4a_records"]}
        skeys = sorted(set((r["scene"], r["seed"]) for r in payload["e4a_records"]))
        for r_tag in ("r010_p0", "r010_p4", "r030_p0", "r030_p4"):
            ka, kb = f"ray_gn_{r_tag}", f"cem128_{r_tag}"
            pairs = [(by_k[(ka, sc, sd)], by_k[(kb, sc, sd)]) for sc, sd in skeys if (ka, sc, sd) in by_k and (kb, sc, sd) in by_k]
            if pairs:
                e4a_sum["paired_comparisons"][f"ray_vs_cem_{r_tag}"] = {
                    "n": len(pairs),
                    "mcnemar_succ": mcnemar_exact_p([a["success"] for a, _ in pairs], [b["success"] for _, b in pairs]),
                    "wilcoxon_d_phys_ray_minus_cem": wilcoxon_signed_rank_p([a["final_d_m"] for a, _ in pairs], [b["final_d_m"] for _, b in pairs]),
                    "wilcoxon_rew_ray_minus_cem": wilcoxon_signed_rank_p([a["final_rew"] for a, _ in pairs], [b["final_rew"] for _, b in pairs]),
                }
        payload["e4a_summary"] = e4a_sum
        save_json(args.out, payload)

    # ── E4b: Reach 300M 6-Arm Causal Isolation ──
    if not args.skip_e4b:
        setups = load_setups_file(root, "reach", args.n_setups)
        e4b_arms = [
            "ray_gn_full",
            "gn_1x_fixed_lam",
            "gn_1x_4damp",
            "ray_gn_fixed_lam",
            "seq_expanding_ls",
            "rand_dir_matched",
        ]
        by_scene: Dict[int, List[int]] = {}
        for sc, sd, _ in setups:
            by_scene.setdefault(sc, []).append(sd)

        if args.workers > 0:
            e4b_items = []
            for sc, seeds in by_scene.items():
                for sd in seeds:
                    prev_r = [r for r in payload["e4b_records"] if r["arm_key"] == "ray_gn_full" and r["scene"] == sc and r["seed"] == sd]
                    init_rolls = max(84, int(math.ceil(prev_r[0]["mean_rollouts_per_step"]))) if prev_r else 128
                    needed = [
                        (ak, ak, 0.10, 0.10, 0.30, 0, 0.10)
                        for ak in e4b_arms
                        if (ak, sc, sd) not in done_e4b
                    ]
                    if needed:
                        e4b_items.append(("e4b", "reach", sc, "banana", sd, needed, init_rolls))
            print(f"[E4b] Launching {len(e4b_items)} setup units across {min(args.workers, max(1, len(e4b_items)))} CPU workers + 1 serialized GPU planner", flush=True)
            _run_parallel_phase(e4b_items, args.workers, args.total_steps, wm, device, payload, args.out)
        else:
            for sc, seeds in by_scene.items():
                need = any((ak, sc, sd) not in done_e4b for sd in seeds for ak in e4b_arms)
                if not need:
                    continue
                env = create_inprocess_env("reach", scene=sc, paper=True)
                try:
                    for sd in seeds:
                        if not any((ak, sc, sd) not in done_e4b for ak in e4b_arms):
                            continue
                        goal_obs, _ = env.reset(**_reset_kwargs("reach", "goal", sd, sc, True))
                        # Run ray_gn_full first so rand_dir_matched matches its ACTUAL rollout budget (>= full)!
                        ray_full_rolls = 128
                        for ak in e4b_arms:
                            if (ak, sc, sd) in done_e4b:
                                if ak == "ray_gn_full":
                                    prev = [r for r in payload["e4b_records"] if r["arm_key"] == ak and r["scene"] == sc and r["seed"] == sd]
                                    if prev:
                                        ray_full_rolls = max(84, int(math.ceil(prev[0]["mean_rollouts_per_step"])))
                                continue
                            init_obs, _ = env.reset(**_reset_kwargs("reach", "init", sd, sc, True))
                            dom = ActionDomain(kind="box", radius=0.10, box=0.10, maxnorm=0.30, embodiment_id=2)
                            rec = run_h1_episode(
                                "reach", env, wm, goal_obs, init_obs, ak, dom, 0, device,
                                total_steps=args.total_steps, seed=sd, rand_target_rollouts=ray_full_rolls,
                            )
                            if ak == "ray_gn_full":
                                ray_full_rolls = max(84, int(math.ceil(rec["mean_rollouts_per_step"])))
                            rec.update({"arm_key": ak, "scene": sc, "seed": sd})
                            payload["e4b_records"].append(rec)
                            done_e4b.add((ak, sc, sd))
                            save_json(args.out, payload)
                            print(f"[E4b sc={sc} sd={sd} | {ak:17s}] succ={int(rec['success'])} d={rec['final_d_m']:.3f} rew={rec['final_rew']:.3f} rolls={rec['mean_rollouts_per_step']:.1f} seq={rec['mean_seq_calls_per_step']:.1f} ms={rec['mean_plan_ms_per_step']:.0f}", flush=True)
                finally:
                    if hasattr(env, "close"):
                        env.close()

        e4b_sum: Dict[str, Any] = {"arms": {}, "paired_vs_full_ray_gn": {}}
        for ak in e4b_arms:
            recs = [r for r in payload["e4b_records"] if r["arm_key"] == ak]
            if recs:
                e4b_sum["arms"][ak] = {
                    "n": len(recs),
                    "success_pct": round(100.0 * float(np.mean([r["success"] for r in recs])), 1),
                    "final_d_m": median_iqr([r["final_d_m"] for r in recs]),
                    "final_rew": median_iqr([r["final_rew"] for r in recs]),
                    "mean_rollouts": round(float(np.mean([r["mean_rollouts_per_step"] for r in recs])), 2),
                    "mean_seq_calls": round(float(np.mean([r["mean_seq_calls_per_step"] for r in recs])), 2),
                    "mean_plan_ms": round(float(np.mean([r["mean_plan_ms_per_step"] for r in recs])), 1),
                }
        by_k = {(r["arm_key"], r["scene"], r["seed"]): r for r in payload["e4b_records"]}
        skeys = sorted(set((r["scene"], r["seed"]) for r in payload["e4b_records"]))
        for ak in e4b_arms:
            if ak == "ray_gn_full":
                continue
            pairs = [(by_k[("ray_gn_full", sc, sd)], by_k[(ak, sc, sd)]) for sc, sd in skeys if ("ray_gn_full", sc, sd) in by_k and (ak, sc, sd) in by_k]
            if pairs:
                e4b_sum["paired_vs_full_ray_gn"][f"full_vs_{ak}"] = {
                    "n": len(pairs),
                    "mcnemar_succ": mcnemar_exact_p([a["success"] for a, _ in pairs], [b["success"] for _, b in pairs]),
                    "wilcoxon_d_phys": wilcoxon_signed_rank_p([a["final_d_m"] for a, _ in pairs], [b["final_d_m"] for _, b in pairs]),
                    "wilcoxon_rew": wilcoxon_signed_rank_p([a["final_rew"] for a, _ in pairs], [b["final_rew"] for _, b in pairs]),
                }
        payload["e4b_summary"] = e4b_sum

    payload["meta"]["finished_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    save_json(args.out, payload)
    print(f"\n[E4] COMPLETE -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
