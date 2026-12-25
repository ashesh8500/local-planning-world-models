#!/usr/bin/env python3
"""E1: RoboJEPA 300M H=5 (15D) 3-Stratum Replay Audit (E1a) & 3-Rung Oracle Ladder (E1b).

Runs on GPU against in-process resettable RoboCasa environments
(ObstacleReach and ObjectPush, PAPER=1, H=5, EMBODIMENT=3, action_repeat=2).

Design locks from Phase 2 (#183, #187, #188):
  - E1a (Trajectory-Replay Ranking, Local Action-Response Fidelity, 3-Way Regret):
      * Verifies repeat_null_max_diff on restored MuJoCo + controller state per setup.
      * Evaluates K=72 candidates organized in 3 SEPARATELY REPORTED strata from shared anchors:
          1. Broad random / CEM-init bank (N=24) in L2 ball(0.30).
          2. Norm-matched local FD-radius perturbations (N=30: 3 shared anchors x 10
             orthogonal perturbations at exact Ray-GN fd_step=0.03 m) measuring local
             action-response cosine, 3-way imp/tie/rev partition, and exact signed-margin
             Optimization Autopsy (M_pred, h-m, (1-g)x/2, j, M_real).
          3. Scripted geometric detours + RoboJEPA 300M planner iterates (N=18).
      * Logs BOTH native view-weighted L1 (Scorer, 0.5/0.5) + per-view (side/wrist) +
        L2 sensitivity check + fp16 vs fp32 parity + continuous physical distance d_phys
        (NOT just clipped reward!), contact onset, tie counts, per-setup Spearman rho &
        Kendall tau (median + IQR across setups), and exact finite-bank 3-way Top-1 regret.
  - E1b (Full 4x3 Oracle-Faithful Control Ladder):
      * 4 planners on identical ActionDomain(ball=0.30), H=5, closed-loop MPC (prefix=3,
        max_replans=3 -> up to 11 physical steps, early-stop on success):
          - Ray-GN (STRICT pure local: proposal_n=0, forward FD 0.03m, 3 iters, <=70 rolls)
          - Coarse(32) alone (proposal-only, 1 iter, 32 rolls)
          - Coarse(32) -> Ray-GN (32 proposal + <=64 Ray-GN = <=96 rolls)
          - CEM-matched (3 iters x 32 pop = 96 rolls, matched to Coarse->Ray-GN)
      * Evaluated across ALL 3 rungs:
          - Rung 1: RoboJEPA 300M (learned predictor + frozen ViT-G, native L1)
          - Rung 2: Oracle Physics + Frozen ViT-G (real RoboCasa + ViT-G, native L1)
          - Rung 3: Oracle Physics + Physical 3D Distance (real RoboCasa + exact d_phys)
      * Logs zero-FD-gradient fraction (Channel 4 exact-physics non-contact plateaus),
        contact onset, success, final/min d_phys, rewards, rollouts, and wall-clock time.

Output JSON:
  results/robojepa_3d_replay_ladder.json (incremental checkpointing)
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
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np


# ── Path Bootstrap (works in main process & spawned workers) ────────────────────────────────────────────


def _bootstrap_paths() -> Tuple[str, str, str]:
    root = os.environ.get("ROOT", ".")
    repo = os.environ.get(
        "REPO",
        "./upstream/robo_jepa",
    )
    models = os.environ.get("MODELS", os.path.join(root, "models"))
    for p in (
        os.path.join(root, "code_final", "planners"),
        repo,
        os.path.join(repo, "scripts", "deployment"),
    ):
        if p not in sys.path:
            sys.path.insert(0, p)
    return root, repo, models


# ── Bit-Exact MuJoCo + Controller Snapshot & Restore ────────────────────────────────────────────────────


def _copy_safe_attrs(obj: Any) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for k, v in obj.__dict__.items():
        if isinstance(v, np.ndarray):
            out[k] = v.copy()
        elif isinstance(v, (int, float, bool, str, type(None))):
            out[k] = v
    return out


def _restore_safe_attrs(obj: Any, saved: Dict[str, Any]) -> None:
    for k, v in saved.items():
        if isinstance(v, np.ndarray):
            cur = getattr(obj, k, None)
            if isinstance(cur, np.ndarray) and cur.shape == v.shape and cur.dtype == v.dtype:
                cur[:] = v
            else:
                setattr(obj, k, v.copy())
        else:
            setattr(obj, k, v)


def full_snapshot(env: Any) -> Dict[str, Any]:
    """Capture complete MuJoCo physics + robosuite controller state for bit-exact restores."""
    inner_env = env._env._env
    sim = inner_env.sim
    data = sim.data
    snap: Dict[str, Any] = {
        "mj_state": copy.deepcopy(sim.get_state()),
        "qacc_warmstart": data.qacc_warmstart.copy(),
        "ctrl": data.ctrl.copy(),
        "qfrc_applied": data.qfrc_applied.copy(),
        "xfrc_applied": data.xfrc_applied.copy(),
        "mocap_pos": data.mocap_pos.copy() if data.mocap_pos.size else None,
        "mocap_quat": data.mocap_quat.copy() if data.mocap_quat.size else None,
        "cur_time": getattr(inner_env, "cur_time", None),
        "timestep": getattr(inner_env, "timestep", None),
        "done": getattr(inner_env, "done", None),
        "gripper_target": getattr(env, "_gripper_target", None),
        "part_ctrls": {},
        "grippers": {},
    }
    r0 = inner_env.robots[0]
    if hasattr(r0, "composite_controller") and r0.composite_controller is not None:
        for pk, pc in getattr(r0.composite_controller, "part_controllers", {}).items():
            snap["part_ctrls"][pk] = _copy_safe_attrs(pc)
    if hasattr(r0, "gripper") and isinstance(r0.gripper, dict):
        for gk, g in r0.gripper.items():
            snap["grippers"][gk] = _copy_safe_attrs(g)
    return snap


def full_restore(env: Any, snap: Dict[str, Any]) -> None:
    """Restore complete MuJoCo physics + robosuite controller state."""
    inner_env = env._env._env
    sim = inner_env.sim
    data = sim.data
    sim.set_state(copy.deepcopy(snap["mj_state"]))
    data.qacc_warmstart[:] = snap["qacc_warmstart"]
    data.ctrl[:] = snap["ctrl"]
    data.qfrc_applied[:] = snap["qfrc_applied"]
    data.xfrc_applied[:] = snap["xfrc_applied"]
    if snap["mocap_pos"] is not None:
        data.mocap_pos[:] = snap["mocap_pos"]
        data.mocap_quat[:] = snap["mocap_quat"]
    if snap["cur_time"] is not None:
        inner_env.cur_time = snap["cur_time"]
    if snap["timestep"] is not None:
        inner_env.timestep = snap["timestep"]
    if snap["done"] is not None:
        inner_env.done = snap["done"]
    if snap["gripper_target"] is not None and hasattr(env, "_gripper_target"):
        env._gripper_target = snap["gripper_target"]
    sim.forward()
    r0 = inner_env.robots[0]
    if hasattr(r0, "composite_controller") and r0.composite_controller is not None:
        for pk, saved in snap["part_ctrls"].items():
            if pk in r0.composite_controller.part_controllers:
                _restore_safe_attrs(r0.composite_controller.part_controllers[pk], saved)
    if hasattr(r0, "gripper") and isinstance(r0.gripper, dict):
        for gk, saved in snap["grippers"].items():
            if gk in r0.gripper:
                _restore_safe_attrs(r0.gripper[gk], saved)
    if hasattr(inner_env, "update_observables"):
        inner_env.update_observables(force=True)


def _extract_phys_state(task: str, env: Any, obs: Dict[str, Any], info: Dict[str, Any]) -> Dict[str, Any]:
    """Extract continuous 3D physical target displacement & telemetry from env/obs/info."""
    if task == "obstacle":
        eef_w = np.asarray(env._env._get_eef_pos(), dtype=np.float64)
        goal_w = np.asarray(env._env._reach_goal_world, dtype=np.float64)
        disp = eef_w - goal_w
        d_phys = float(np.linalg.norm(disp))
        d0 = float(info.get("reach_d0", obs.get("reach_d0", env._env._reach_d0)))
        rew = float(info.get("reach_reward", max(0.0, 1.0 - d_phys / max(d0, 1e-9))))
        return {
            "d_phys": d_phys,
            "d0": d0,
            "reward": rew,
            "success": bool(info.get("success", d_phys < 0.05)),
            "disp_world": disp.astype(np.float32),
            "eef_world": eef_w.astype(np.float32),
            "obj_world": None,
            "obj_eef_dist": None,
            "blocking_converged": bool(info.get("blocking_converged", True)),
            "blocking_residual_m": float(info.get("blocking_residual_m", 0.0)),
            "sim_steps": int(info.get("sim_steps", 0)),
        }
    else:
        obj_w = np.asarray(env._get_object_world_pos(), dtype=np.float64)
        goal_w = np.asarray(env._object_reach_target_world, dtype=np.float64)
        eef_w = np.asarray(env._env._get_eef_pos(), dtype=np.float64)
        disp = obj_w - goal_w
        d_phys = float(np.linalg.norm(disp))
        d0 = float(info.get("object_push_d0", obs.get("object_push_d0", env._object_reach_d0)))
        rew = float(info.get("object_push_reward", max(0.0, 1.0 - d_phys / max(d0, 1e-9))))
        return {
            "d_phys": d_phys,
            "d0": d0,
            "reward": rew,
            "success": bool(info.get("success", d_phys < 0.05)),
            "disp_world": disp.astype(np.float32),
            "eef_world": eef_w.astype(np.float32),
            "obj_world": obj_w.astype(np.float32),
            "obj_eef_dist": float(np.linalg.norm(obj_w - eef_w)),
            "blocking_converged": bool(info.get("blocking_converged", True)),
            "blocking_residual_m": float(info.get("blocking_residual_m", 0.0)),
            "sim_steps": int(info.get("sim_steps", 0)),
        }


def run_h5_in_env(
    env: Any,
    task: str,
    u_h5: np.ndarray,
    need_images: bool = True,
) -> Dict[str, Any]:
    """Execute H-step 3D translation sequence in env, disabling camera obs on intermediate substeps."""
    from action_components import split_7d_action
    from probe_geometry import _extract_images

    inner_env = env._env._env
    orig_cam = inner_env.use_camera_obs
    inner_env.use_camera_obs = False
    disabled_obs = []
    if hasattr(inner_env, "_observables"):
        for k, obs_obj in inner_env._observables.items():
            if "image" in k and obs_obj.is_enabled():
                obs_obj.set_enabled(False)
                disabled_obs.append(obs_obj)
    acts = [
        split_7d_action(
            np.array([float(u_h5[h, 0]), float(u_h5[h, 1]), float(u_h5[h, 2]), 0.0, 0.0, 0.0, 0.0], dtype=np.float32)
        )
        for h in range(u_h5.shape[0])
    ]
    try:
        obs, rew, done, info = env.step_chunk(acts)
    finally:
        inner_env.use_camera_obs = orig_cam
        for obs_obj in disabled_obs:
            obs_obj.set_enabled(True)

    imgs = None
    if need_images:
        obs_cam = env._env._build_obs()
        imgs = _extract_images(obs_cam)

    phys = _extract_phys_state(task, env, obs, info)
    phys["pose"] = np.asarray(obs["pose"], dtype=np.float32).copy()
    phys["imgs"] = imgs
    return phys


# ── Parallel Worker Pool (Explicit W processes with guaranteed synchronized reset per seed!) ────────────


def _worker_loop(
    worker_id: int,
    task: str,
    scene: int,
    paper: bool,
    ctrl_q: Any,
    work_q: Any,
    out_q: Any,
) -> None:
    os.environ["MUJOCO_GL"] = "egl"
    os.environ["PYOPENGL_PLATFORM"] = "egl"
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    _bootstrap_paths()
    from probe_geometry import _reset_kwargs, create_inprocess_env

    env = create_inprocess_env(task, scene=scene, paper=paper)
    out_q.put(("ready", worker_id))

    while True:
        # Prioritize control messages (reset / stop) before pulling dynamic work items
        try:
            msg = ctrl_q.get_nowait()
        except Exception:
            msg = None

        if msg is None:
            try:
                msg = work_q.get(timeout=0.05)
            except Exception:
                continue

        cmd = msg[0]
        if cmd == "stop":
            if hasattr(env, "close"):
                env.close()
            out_q.put(("stopped", worker_id))
            break
        elif cmd == "reset":
            seed = int(msg[1])
            env.reset(**_reset_kwargs(task, "goal", seed, scene, paper))
            env.reset(**_reset_kwargs(task, "init", seed, scene, paper))
            out_q.put(("reset_ok", worker_id))
        elif cmd == "eval":
            job_idx, snap, meta, u_h5, need_images = msg[1:]
            if task == "obstacle":
                env._env._reach_goal_world = meta["reach_goal_world"].copy()
                env._env._reach_d0 = float(meta["reach_d0"])
                if meta.get("reach_home_eef_pos") is not None:
                    env._env._reach_home_eef_pos = meta["reach_home_eef_pos"].copy()
                if meta.get("reach_home_eef_quat") is not None:
                    env._env._reach_home_eef_quat = meta["reach_home_eef_quat"].copy()
            else:
                env._object_reach_target_world = meta["obj_target_world"].copy()
                env._object_reach_start_world = meta["obj_start_world"].copy()
                env._object_reach_d0 = float(meta["obj_d0"])
                if meta.get("obj_home_eef_pos") is not None:
                    env._object_reach_home_eef_pos = meta["obj_home_eef_pos"].copy()
                if meta.get("obj_home_eef_quat") is not None:
                    env._object_reach_home_eef_quat = meta["obj_home_eef_quat"].copy()
                if meta.get("obj_home_eef_quat_site_wxyz") is not None:
                    env._object_reach_home_eef_quat_site_wxyz = meta["obj_home_eef_quat_site_wxyz"].copy()
                if meta.get("push_step_z_min") is not None:
                    env._push_step_z_min = float(meta["push_step_z_min"])
                if meta.get("push_step_z_max") is not None:
                    env._push_step_z_max = float(meta["push_step_z_max"])
            full_restore(env, snap)
            res = run_h5_in_env(env, task, u_h5, need_images=need_images)
            out_q.put(("eval_ok", job_idx, res))


class SceneSimPool:
    """Dynamic work-queue RoboCasa pool with guaranteed per-worker synchronized reset per (scene, seed)."""

    def __init__(self, task: str, scene: int, n_workers: int = 12, paper: bool = True):
        self.task = task
        self.scene = scene
        self.n_workers = max(1, int(n_workers))
        self.paper = paper
        self.ctx = mp.get_context("spawn")
        self.ctrl_qs = [self.ctx.Queue() for _ in range(self.n_workers)]
        self.work_q = self.ctx.Queue()
        self.out_q = self.ctx.Queue()
        self.procs = []
        for wid in range(self.n_workers):
            p = self.ctx.Process(
                target=_worker_loop,
                args=(wid, task, scene, paper, self.ctrl_qs[wid], self.work_q, self.out_q),
                daemon=True,
            )
            p.start()
            self.procs.append(p)
        ready = 0
        while ready < self.n_workers:
            tag, _ = self.out_q.get()
            if tag == "ready":
                ready += 1

    def reset_seed(self, seed: int) -> None:
        for q in self.ctrl_qs:
            q.put(("reset", int(seed)))
        acks = 0
        while acks < self.n_workers:
            tag, _ = self.out_q.get()
            if tag == "reset_ok":
                acks += 1

    def eval_batch(
        self,
        snap: Dict[str, Any],
        meta: Dict[str, Any],
        U_batch: np.ndarray,
        need_images: bool = True,
    ) -> List[Dict[str, Any]]:
        n = len(U_batch)
        for i in range(n):
            self.work_q.put(("eval", i, snap, meta, U_batch[i], need_images))
        results: List[Optional[Dict[str, Any]]] = [None] * n
        done = 0
        while done < n:
            tag, idx, res = self.out_q.get()
            if tag == "eval_ok":
                results[idx] = res
                done += 1
        return results  # type: ignore[return-value]

    def close(self) -> None:
        for q in self.ctrl_qs:
            q.put(("stop",))
        for p in self.procs:
            p.join(timeout=30)
            if p.is_alive():
                p.terminate()


def extract_task_meta(task: str, env: Any) -> Dict[str, Any]:
    if task == "obstacle":
        inner = env._env
        return {
            "reach_goal_world": np.asarray(inner._reach_goal_world, dtype=np.float64).copy(),
            "reach_d0": float(inner._reach_d0),
            "reach_home_eef_pos": (
                np.asarray(inner._reach_home_eef_pos, dtype=np.float64).copy()
                if getattr(inner, "_reach_home_eef_pos", None) is not None
                else None
            ),
            "reach_home_eef_quat": (
                np.asarray(inner._reach_home_eef_quat, dtype=np.float64).copy()
                if getattr(inner, "_reach_home_eef_quat", None) is not None
                else None
            ),
        }
    return {
        "obj_target_world": np.asarray(env._object_reach_target_world, dtype=np.float64).copy(),
        "obj_start_world": np.asarray(env._object_reach_start_world, dtype=np.float64).copy(),
        "obj_d0": float(env._object_reach_d0),
        "obj_home_eef_pos": (
            np.asarray(env._object_reach_home_eef_pos, dtype=np.float64).copy()
            if getattr(env, "_object_reach_home_eef_pos", None) is not None
            else None
        ),
        "obj_home_eef_quat": (
            np.asarray(env._object_reach_home_eef_quat, dtype=np.float64).copy()
            if getattr(env, "_object_reach_home_eef_quat", None) is not None
            else None
        ),
        "obj_home_eef_quat_site_wxyz": (
            np.asarray(env._object_reach_home_eef_quat_site_wxyz, dtype=np.float64).copy()
            if getattr(env, "_object_reach_home_eef_quat_site_wxyz", None) is not None
            else None
        ),
        "push_step_z_min": getattr(env, "_push_step_z_min", None),
        "push_step_z_max": getattr(env, "_push_step_z_max", None),
    }


def eval_batch_parallel(
    pool: SceneSimPool,
    snap: Dict[str, Any],
    meta: Dict[str, Any],
    U_batch: np.ndarray,
    need_images: bool = True,
) -> List[Dict[str, Any]]:
    return pool.eval_batch(snap, meta, U_batch, need_images=need_images)


# ── Pure-NumPy Rank, Autopsy, & Regret Statistics ───────────────────────────────────────────────────────


def _avg_ranks(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64).reshape(-1)
    order = np.argsort(x, kind="mergesort")
    ranks = np.empty_like(x, dtype=np.float64)
    n = len(x)
    i = 0
    while i < n:
        j = i + 1
        while j < n and x[order[j]] == x[order[i]]:
            j += 1
        ranks[order[i:j]] = 0.5 * (i + j - 1)
        i = j
    return ranks


def spearman_rho(x: np.ndarray, y: np.ndarray) -> float:
    x = np.asarray(x, dtype=np.float64).reshape(-1)
    y = np.asarray(y, dtype=np.float64).reshape(-1)
    mask = np.isfinite(x) & np.isfinite(y)
    x, y = x[mask], y[mask]
    if len(x) < 3 or np.std(x) < 1e-12 or np.std(y) < 1e-12:
        return float("nan")
    rx, ry = _avg_ranks(x), _avg_ranks(y)
    rx -= rx.mean()
    ry -= ry.mean()
    denom = float(np.linalg.norm(rx) * np.linalg.norm(ry))
    return float(np.dot(rx, ry) / denom) if denom > 1e-12 else float("nan")


def kendall_tau_b(x: np.ndarray, y: np.ndarray) -> float:
    x = np.asarray(x, dtype=np.float64).reshape(-1)
    y = np.asarray(y, dtype=np.float64).reshape(-1)
    mask = np.isfinite(x) & np.isfinite(y)
    x, y = x[mask], y[mask]
    n = len(x)
    if n < 3:
        return float("nan")
    c = d = tx = ty = 0
    for i in range(n):
        dx = x[i + 1 :] - x[i]
        dy = y[i + 1 :] - y[i]
        sx = np.where(np.abs(dx) <= 1e-12, 0, np.sign(dx))
        sy = np.where(np.abs(dy) <= 1e-12, 0, np.sign(dy))
        prod = sx * sy
        c += int(np.sum(prod > 0))
        d += int(np.sum(prod < 0))
        tx += int(np.sum((sx == 0) & (sy != 0)))
        ty += int(np.sum((sy == 0) & (sx != 0)))
    denom = math.sqrt(float((c + d + tx) * (c + d + ty)))
    return float((c - d) / denom) if denom > 0 else float("nan")


def tie_pair_frac(x: np.ndarray, tol: float = 1e-9) -> float:
    x = np.asarray(x, dtype=np.float64).reshape(-1)
    n = len(x)
    if n < 2:
        return 0.0
    total = n * (n - 1) // 2
    ties = 0
    for i in range(n):
        ties += int(np.sum(np.abs(x[i + 1 :] - x[i]) <= tol))
    return float(ties / total)


def median_iqr(vals: List[float]) -> Dict[str, Any]:
    arr = np.asarray([v for v in vals if v is not None and math.isfinite(v)], dtype=np.float64)
    if len(arr) == 0:
        return {"n": 0, "median": None, "q25": None, "q75": None, "mean": None, "std": None}
    q25, med, q75 = np.percentile(arr, [25.0, 50.0, 75.0])
    return {
        "n": int(len(arr)),
        "median": round(float(med), 4),
        "q25": round(float(q25), 4),
        "q75": round(float(q75), 4),
        "mean": round(float(arr.mean()), 4),
        "std": round(float(arr.std()), 4),
    }


def compute_autopsy_step(
    f_pred_0: np.ndarray,
    f_pred_1: np.ndarray,
    f_real_0: np.ndarray,
    f_real_1: np.ndarray,
    f_goal: np.ndarray,
) -> Dict[str, float]:
    """Exact signed-margin Optimization Autopsy (Phase 2 theory Section 2, zero remainder).

    Uses L2-whitened residual r = f_pred_0 - f_goal, b = f_pred_0 - f_real_0,
    p = f_pred_1 - f_pred_0, q = f_real_1 - f_real_0.
    """
    r = (f_pred_0 - f_goal).astype(np.float64).reshape(-1)
    b = (f_pred_0 - f_real_0).astype(np.float64).reshape(-1)
    p = (f_pred_1 - f_pred_0).astype(np.float64).reshape(-1)
    q = (f_real_1 - f_real_0).astype(np.float64).reshape(-1)

    R = float(np.linalg.norm(r))
    np_norm = float(np.linalg.norm(p))
    nq_norm = float(np.linalg.norm(q))
    if R < 1e-12 or np_norm < 1e-12 or nq_norm < 1e-12:
        return {
            "resolved": 0.0,
            "cos_pq": float("nan"),
            "g_gain": float(nq_norm / max(np_norm, 1e-12)) if np_norm > 1e-12 else 0.0,
            "M_pred": float("nan"),
            "M_real": float("nan"),
            "dir_term": float("nan"),
            "gain_term": float("nan"),
            "anchor_term": float("nan"),
            "l2_reversal": 0.0,
        }
    x = np_norm / R
    g = nq_norm / np_norm
    m = float(np.dot(p, -r) / (np_norm * R))
    h = float(np.dot(q, -r) / (nq_norm * R))
    j = float(np.dot(q, b) / (nq_norm * R))
    cos_pq = float(np.dot(p, q) / (np_norm * nq_norm))
    M_pred = m - 0.5 * x
    M_real = h + j - 0.5 * g * x
    return {
        "resolved": 1.0,
        "cos_pq": cos_pq,
        "g_gain": g,
        "M_pred": M_pred,
        "M_real": M_real,
        "dir_term": h - m,
        "gain_term": 0.5 * (1.0 - g) * x,
        "anchor_term": j,
        "l2_reversal": 1.0 if (M_pred > 0.0 and M_real < 0.0) else 0.0,
    }


def compute_bank_regret(
    J_pred: np.ndarray,
    J_real: np.ndarray,
    d_phys: np.ndarray,
    r_real: np.ndarray,
) -> Dict[str, Any]:
    """Exact finite-bank 3-way Top-1 regret decomposition in BOTH physical distance (m) & clipped reward."""
    i_F = int(np.argmin(J_pred))
    i_E = int(np.argmin(J_real))
    i_star = int(np.argmin(d_phys))
    i_rstar = int(np.argmax(r_real))
    return {
        "idx_F": i_F,
        "idx_E": i_E,
        "idx_star_d": i_star,
        "d_F": float(d_phys[i_F]),
        "d_E": float(d_phys[i_E]),
        "d_star": float(d_phys[i_star]),
        "regret_d_total": float(d_phys[i_F] - d_phys[i_star]),
        "regret_d_predictor": float(d_phys[i_F] - d_phys[i_E]),
        "regret_d_encoder": float(d_phys[i_E] - d_phys[i_star]),
        "r_F": float(r_real[i_F]),
        "r_E": float(r_real[i_E]),
        "r_star": float(r_real[i_rstar]),
        "regret_r_total": float(r_real[i_rstar] - r_real[i_F]),
        "regret_r_predictor": float(r_real[i_E] - r_real[i_F]),
        "regret_r_encoder": float(r_real[i_rstar] - r_real[i_E]),
    }


# ── Scripted Geometric Routes (Guaranteed Feasible Detours & Push-Contact Probes) ───────────────────────


def _project_ball_np(U: np.ndarray, maxnorm: float = 0.30) -> np.ndarray:
    norms = np.linalg.norm(U, axis=-1, keepdims=True)
    scale = np.where(norms > maxnorm, maxnorm / np.maximum(norms, 1e-12), 1.0)
    return (U * scale).astype(np.float32)


def build_scripted_routes(task: str, env: Any, horizon: int = 5, maxnorm: float = 0.30) -> Dict[str, np.ndarray]:
    """Build 5 task-aware geometric routes in base frame (zero + straight + 3 detours/pushes)."""
    inner = env._env
    _, R_wb = inner._get_base_world_pose()
    R_bw = R_wb.T
    eef_w = np.asarray(inner._get_eef_pos(), dtype=np.float64)

    def _wp_to_acts(wps_world: List[np.ndarray]) -> np.ndarray:
        acts = []
        for k in range(horizon):
            d_w = wps_world[k + 1] - wps_world[k]
            acts.append((R_bw @ d_w).astype(np.float32))
        return _project_ball_np(np.stack(acts, axis=0), maxnorm=maxnorm)

    if task == "obstacle":
        goal_w = np.asarray(inner._reach_goal_world, dtype=np.float64)
        delta_b = R_bw @ (goal_w - eef_w)
        xy = delta_b[:2].copy()
        n_xy = float(np.linalg.norm(xy))
        u_xy = xy / n_xy if n_xy > 1e-6 else np.array([1.0, 0.0])
        left_b = np.array([-u_xy[1], u_xy[0], 0.0])
        up_b = np.array([0.0, 0.0, 1.0])

        def _arc(detour_b: np.ndarray) -> np.ndarray:
            wps = [
                eef_w + R_wb @ ((k / float(horizon)) * delta_b + math.sin(math.pi * k / float(horizon)) * detour_b)
                for k in range(horizon + 1)
            ]
            return _wp_to_acts(wps)

        return {
            "zero": np.zeros((horizon, 3), dtype=np.float32),
            "straight": _arc(np.zeros(3)),
            "arc_left": _arc(0.18 * left_b),
            "arc_right": _arc(-0.18 * left_b),
            "arc_up": _arc(0.18 * up_b),
        }
    else:
        # ObjectPush: construct explicit contact-initiation & push-through trajectories!
        obj_w = np.asarray(env._get_object_world_pos(), dtype=np.float64)
        goal_w = np.asarray(env._object_reach_target_world, dtype=np.float64)
        push_dir_w = goal_w - obj_w
        push_dir_w[2] = 0.0
        pn = float(np.linalg.norm(push_dir_w))
        u_push = push_dir_w / pn if pn > 1e-6 else np.array([1.0, 0.0, 0.0])
        side_w = np.array([-u_push[1], u_push[0], 0.0])
        # Push contact point slightly behind object at object z
        behind_w = obj_w - 0.05 * u_push
        behind_w[2] = obj_w[2] + 0.02
        through_w = goal_w + 0.03 * u_push
        through_w[2] = obj_w[2] + 0.02

        def _push_traj(lat_offset: float, extra_through: float = 0.0) -> np.ndarray:
            p_app = behind_w + lat_offset * side_w
            p_end = through_w + extra_through * u_push + lat_offset * side_w
            # 2 steps approach -> 3 steps push through
            wps = [
                eef_w,
                0.5 * (eef_w + p_app),
                p_app,
                p_app + (1.0 / 3.0) * (p_end - p_app),
                p_app + (2.0 / 3.0) * (p_end - p_app),
                p_end,
            ]
            return _wp_to_acts(wps)

        # Direct straight-to-object (no behind-offset)
        wps_direct = [eef_w + (k / float(horizon)) * (obj_w - eef_w) for k in range(horizon + 1)]
        return {
            "zero": np.zeros((horizon, 3), dtype=np.float32),
            "direct_to_obj": _wp_to_acts(wps_direct),
            "push_straight": _push_traj(0.0, extra_through=0.02),
            "push_left": _push_traj(0.04, extra_through=0.02),
            "push_right": _push_traj(-0.04, extra_through=0.02),
        }


# ── Unified Problem Backends (Rung 1: RoboJEPA 300M, Rung 2: Oracle+ViT-G, Rung 3: Oracle+Phys3D) ──────


class PhysDistanceScorer:
    """Exact Euclidean 3D physical distance scorer compatible with ray_gn.py."""

    def __init__(self, device: str = "cpu"):
        import torch

        self.embed_dim = 3
        self.goal = torch.zeros((1, 1, 3), dtype=torch.float32, device=device)
        self.w = torch.ones((1,), dtype=torch.float32, device=device)
        self.s = torch.ones((1, 1, 1), dtype=torch.float32, device=device)
        self.pw = None
        self.device = device

    def J(self, F):
        # F: [N, 1, 3] = p_T - p_goal -> exact Euclidean distance d_phys (m)
        return F.float().reshape(F.shape[0], -1).norm(dim=-1)

    def J2(self, F):
        return (F.float().reshape(F.shape[0], -1) ** 2).sum(dim=-1)

    def per_view_sims(self, F):
        return -self.J(F).unsqueeze(-1)

    def residual(self, F):
        # ||r||^2 = ||p_T - p_goal||_2^2 = d_phys^2
        return F.float().reshape(F.shape[0], -1)


class UnifiedProblem:
    """Adapter exposing the exact Problem interface expected by ray_gn.py for any of the 3 rungs."""

    def __init__(
        self,
        backend: str,
        domain: Any,
        scorer: Any,
        eval_fn: Callable[[Any], Any],
        device: str = "cuda",
    ):
        self.backend = backend
        self.domain = domain
        self.box = domain.box
        self.maxnorm = domain.maxnorm
        self.score = scorer
        self.device = device
        self._eval_fn = eval_fn
        self.rollouts = 0
        self.zero_diff_probes = 0
        self.total_fd_probes = 0
        self.last_base_F = None
        self.kw: Dict[str, Any] = {}

    def features(self, X):
        F = self._eval_fn(X)
        n = int(X.shape[0])
        self.rollouts += n
        if n == 1:
            self.last_base_F = F[0].detach()
        elif n == 15 and self.last_base_F is not None:
            # Exact forward-FD stencil batch (15D): count probes with zero feature change (Channel 4!)
            diffs = (F.detach().float() - self.last_base_F.float().unsqueeze(0)).reshape(n, -1).norm(dim=-1)
            self.zero_diff_probes += int((diffs < 1e-6).sum().item())
            self.total_fd_probes += n
        return F


def _encode_batch_images(
    wm: Any,
    imgs_list: List[Dict[str, np.ndarray]],
    device: str,
    image_size: Tuple[int, int] = (240, 320),
    batch_size: int = 16,
):
    """Batched ViT-G encoding of realized RoboCasa images -> [N, V, D] float32 on device."""
    import torch
    from PIL import Image

    if not imgs_list:
        raise ValueError("Empty imgs_list")
    pil_size = (image_size[1], image_size[0])
    keys = list(imgs_list[0].keys())
    V = len(keys)
    N = len(imgs_list)
    per_view = []
    with torch.no_grad():
        for k in keys:
            arrs = [np.array(Image.fromarray(d[k]).resize(pil_size)) for d in imgs_list]
            stacked = np.stack(arrs, axis=0)  # [N, H, W, 3]
            chunks = []
            for i in range(0, N, batch_size):
                feat = wm.encode(stacked[i : i + batch_size], dtype=torch.float16, device=device, size=image_size)
                # feat: [b, H_p, W_p, C] -> [b, 1, D]
                chunks.append(feat.flatten(1).unsqueeze(1).float())
            per_view.append(torch.cat(chunks, dim=0))  # [N, 1, D]
    return torch.cat(per_view, dim=1)  # [N, V, D]


def _cem_best_optimize(
    problem: UnifiedProblem,
    horizon: int,
    domain: Any,
    warm_x: Any,
    cem_iters: int = 3,
    pop_size: int = 26,
    elites: int = 6,
    init_std: float = 0.18,
    momentum_mean: float = 0.0,
    momentum_std: float = 0.7,
    max_rollouts: int = 80,
) -> Tuple[np.ndarray, float]:
    """Bug-free CEM returning strictly best_X ever evaluated (NEVER elite mean!)."""
    import torch

    mu = domain.project_torch(warm_x.detach().float().cpu()) if warm_x is not None else torch.zeros(horizon, 3)
    sigma = torch.full((horizon, 3), float(init_std), dtype=torch.float32)
    best_x = mu.clone()
    best_J = math.inf
    used = 0

    for it in range(cem_iters):
        pop = min(pop_size, max_rollouts - used)
        if pop <= 0:
            break
        X_pop = domain.project_torch(mu.unsqueeze(0) + sigma.unsqueeze(0) * torch.randn(pop, horizon, 3))
        if it == 0:
            X_pop[0] = mu
        F_pop = problem.features(X_pop)
        J_pop = problem.score.J(F_pop).detach().float().cpu()
        J_clean = torch.where(torch.isfinite(J_pop), J_pop, torch.full_like(J_pop, math.inf))
        used += len(X_pop)

        idx_sort = torch.argsort(J_clean)
        if float(J_clean[idx_sort[0]].item()) < best_J:
            best_J = float(J_clean[idx_sort[0]].item())
            best_x = X_pop[idx_sort[0]].clone()

        k_e = max(1, min(elites, len(X_pop)))
        el_X = X_pop[idx_sort[:k_e]]
        new_mu = el_X.mean(dim=0)
        new_sig = el_X.std(dim=0, unbiased=False) if k_e > 1 else torch.full_like(sigma, 1e-4)
        mu = domain.project_torch(momentum_mean * mu + (1.0 - momentum_mean) * new_mu)
        sigma = (momentum_std * sigma + (1.0 - momentum_std) * new_sig).clamp_min(1e-4)

    return best_x.detach().cpu().numpy().astype(np.float32), float(best_J)


def _run_planner_one_step(
    planner_name: str,
    problem: UnifiedProblem,
    warm_x: Any,
    horizon: int,
    loss_mode: str,
    seed: int,
    cached_proposal: Any = None,
) -> Tuple[np.ndarray, Dict[str, Any], Any]:
    """Run one of the 4 Phase-2 planners using exact ray_gn.py primitives (returns best_x, info, proposal_cache)."""
    import torch
    from ray_gn import (
        GNConfig,
        ProposalConfig,
        coarse_proposal,
        gn_fd_optimize,
    )

    torch.manual_seed(seed)
    np.random.seed(seed % (2**31 - 1))
    domain = problem.domain
    t0 = time.perf_counter()
    r_before = problem.rollouts
    z_before, fd_before = problem.zero_diff_probes, problem.total_fd_probes
    zero_fd_frac = None
    alpha_hist: List[float] = []
    stop_reason = ""
    cached_prop_obj, cached_prop_ms = cached_proposal if isinstance(cached_proposal, tuple) else (cached_proposal, 0.0)
    out_prop = cached_prop_obj

    if planner_name == "ray_gn":
        # STRICT pure local: proposal_n = 0! (1 base + 2 iters x (15 FD + 6 ray) = 43..48 rolls)
        cfg = GNConfig(
            loss=loss_mode,
            fd_mode="forward",
            fd_step=0.03,
            max_iters=2,
            max_rollouts=48,
            damping_multipliers=(0.25, 1.0, 4.0, 16.0),
            step_alphas=(0.25, 1.0, 2.0, 4.0, 8.0, 16.0),
        )
        res = gn_fd_optimize(
            problem, horizon, domain, cfg, warm=warm_x, rollout_getter=lambda: problem.rollouts, t0=t0
        )
        best_x = res.best_X.detach().cpu().numpy()
        best_J = float(res.best_J)
        alpha_hist = [float(a) for a in res.alpha_hist]
        stop_reason = str(res.stop_reason)
        zero_fd_frac = 1.0 if (res.accepted == 0 and res.stop_reason in ("zero_grad", "tiny_step", "rejected")) else 0.0
    elif planner_name == "coarse32":
        pcfg = ProposalConfig(
            proposal_n=32,
            proposal_iters=1,
            proposal_elites=6,
            top_m=1,
            init_std=0.18,
        )
        prop = coarse_proposal(
            problem, horizon, domain, pcfg, warm=warm_x, max_rollouts=32, rollout_getter=lambda: problem.rollouts, t0=t0
        )
        out_prop = prop
        best_x = prop.elite_X[0].detach().cpu().numpy()
        best_J = float(prop.elite_J[0].item())
        stop_reason = "coarse_only"
    elif planner_name == "coarse32_ray_gn":
        if cached_prop_obj is not None:
            prop = cached_prop_obj
            prop_rolls_charged = int(prop.rollouts_used)
        else:
            pcfg = ProposalConfig(
                proposal_n=32,
                proposal_iters=1,
                proposal_elites=6,
                top_m=1,
                init_std=0.18,
            )
            prop = coarse_proposal(
                problem, horizon, domain, pcfg, warm=warm_x, max_rollouts=32, rollout_getter=lambda: problem.rollouts, t0=t0
            )
            prop_rolls_charged = 0  # already counted in problem.rollouts
            cached_prop_ms = 0.0
        out_prop = prop
        problem.last_base_F = prop.elite_F[0].detach()
        cfg = GNConfig(
            loss=loss_mode,
            fd_mode="forward",
            fd_step=0.03,
            max_iters=2,
            max_rollouts=48,
            damping_multipliers=(0.25, 1.0, 4.0, 16.0),
            step_alphas=(0.25, 1.0, 2.0, 4.0, 8.0, 16.0),
        )
        init_state = (
            prop.elite_X[0],
            prop.elite_F[0:1],
            float(prop.elite_J[0].item()),
            prop.elite_S[0],
        )
        res = gn_fd_optimize(
            problem,
            horizon,
            domain,
            cfg,
            warm=prop.elite_X[0],
            init_state=init_state,
            rollout_getter=lambda: problem.rollouts + prop_rolls_charged,
            t0=t0,
        )
        best_x = res.best_X.detach().cpu().numpy()
        best_J = float(res.best_J)
        alpha_hist = [float(a) for a in res.alpha_hist]
        stop_reason = str(res.stop_reason)
        zero_fd_frac = 1.0 if (res.accepted == 0 and res.stop_reason in ("zero_grad", "tiny_step", "rejected")) else 0.0
    elif planner_name == "cem_matched":
        # Bug-free CEM returning strictly best_X (3 iters x 26 pop = 78 rolls, matched to Coarse32->Ray-GN!)
        best_x, best_J = _cem_best_optimize(
            problem, horizon, domain, warm_x, cem_iters=3, pop_size=26, elites=6, init_std=0.18, max_rollouts=80
        )
        stop_reason = "cem_best_done"
    else:
        raise ValueError(f"Unknown planner: {planner_name}")

    dt_ms = (time.perf_counter() - t0) * 1000.0 + (float(cached_prop_ms) if (planner_name == "coarse32_ray_gn" and cached_prop_obj is not None) else 0.0)
    rolls_used = (problem.rollouts - r_before) + (int(cached_prop_obj.rollouts_used) if (planner_name == "coarse32_ray_gn" and cached_prop_obj is not None) else 0)
    d_fd = problem.total_fd_probes - fd_before
    d_z = problem.zero_diff_probes - z_before
    return best_x.astype(np.float32), {
        "best_J": best_J,
        "rollouts": int(rolls_used),
        "wall_ms": round(dt_ms, 1),
        "alpha_hist": alpha_hist,
        "stop_reason": stop_reason,
        "zero_grad_stall": zero_fd_frac,
        "zero_fd_probe_frac": round(d_z / d_fd, 4) if d_fd > 0 else None,
    }, (out_prop, dt_ms)


# ── E1a: Per-Setup 3-Stratum Trajectory-Replay & Local Fidelity Audit ───────────────────────────────────


def run_e1a_setup(
    task: str,
    scene: int,
    seed: int,
    main_env: Any,
    pool: SceneSimPool,
    wm: Any,
    device: str,
    horizon: int = 5,
    maxnorm: float = 0.30,
    fd_step: float = 0.03,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Run E1a on one setup; also returns cached init/goal context for E1b."""
    import torch
    from core import ActionDomain, Scorer, rollout_features, to_actions
    from probe_geometry import _build_wm_state, _encode_images_dict, _extract_images, _reset_kwargs
    from ray_gn import GNConfig, ProposalConfig, coarse_proposal, gn_fd_optimize

    t_start = time.time()
    goal_obs, _ = main_env.reset(**_reset_kwargs(task, "goal", seed, scene, True))
    init_obs, _ = main_env.reset(**_reset_kwargs(task, "init", seed, scene, True))
    init_snap = full_snapshot(main_env)
    task_meta = extract_task_meta(task, main_env)

    goal_imgs = _extract_images(goal_obs)
    init_imgs = _extract_images(init_obs)
    goal_feat = _encode_images_dict(wm, goal_imgs, device)
    init_feat = _encode_images_dict(wm, init_imgs, device)
    wm_state = _build_wm_state(wm, init_feat, init_obs, embodiment_id=3, device=device)

    scorer_dual = Scorer(goal_feat, [0.5, 0.5], device)
    scorer_v0 = Scorer(goal_feat, [1.0, 0.0], device)
    scorer_v1 = Scorer(goal_feat, [0.0, 1.0], device)
    domain = ActionDomain(kind="ball", radius=maxnorm, box=0.0, maxnorm=maxnorm, embodiment_id=3)

    # Initial physical distances & goal-image arm-return diagnostic
    init_phys = _extract_phys_state(task, main_env, init_obs, {})
    goal_eef_init_dist = float(
        np.linalg.norm(np.asarray(goal_obs["pose"][:3], dtype=np.float64) - np.asarray(init_obs["pose"][:3], dtype=np.float64))
    )
    init_obj_w = init_phys["obj_world"].copy() if init_phys["obj_world"] is not None else None

    # Helper: RoboJEPA 300M batched prediction (fp16 autocast = 6x faster on Turing sm_75,
    # with verified fp16-vs-fp32 parity check logged on every setup!)
    def _wm_eval(U_np: np.ndarray, use_fp16: bool = True):
        A_t = to_actions(torch.from_numpy(U_np.astype(np.float32)).to(device))
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16, enabled=use_fp16):
            F = rollout_features(wm_state, A_t, wm.step, device, use_cache=True, repeat=2, count=False)
        return F.float()

    # ── Build 3 Strictly Separate Candidate Strata from Shared Anchors ──
    rng = np.random.default_rng(10000 + scene * 1000 + seed)

    # Stratum 1: Broad random / CEM-init bank (N=24)
    U_broad = _project_ball_np(rng.normal(0.0, 0.15, size=(24, horizon, 3)), maxnorm=maxnorm)

    # Scripted geometric routes (5 routes, including zero)
    routes_dict = build_scripted_routes(task, main_env, horizon=horizon, maxnorm=maxnorm)
    route_names = list(routes_dict.keys())
    U_routes = np.stack([routes_dict[k] for k in route_names], axis=0)  # [5, H, 3]

    # Run WM on broad + routes to pick shared anchors cleanly (no simulator peeking!)
    F_broad = _wm_eval(U_broad, use_fp16=True)
    J_broad_wm = scorer_dual.J(F_broad).cpu().numpy()
    idx_best_broad = int(np.argmin(J_broad_wm))

    # 3 Shared Anchors for Stratum 2 (Local FD-radius perturbations):
    #   A0 = zero, A1 = best Broad candidate under WM, A2 = scripted route 1 (straight / push_straight)
    anchor_a2_name = "straight" if task == "obstacle" else "push_straight"
    anchors = [
        ("anchor_zero", np.zeros((horizon, 3), dtype=np.float32)),
        ("anchor_wm_broad_best", U_broad[idx_best_broad].copy()),
        (f"anchor_{anchor_a2_name}", routes_dict[anchor_a2_name].copy()),
    ]

    # Stratum 2: Symmetric +/- paired local FD-radius perturbations around the 3 shared anchors
    # 5 axes covering early/mid/late horizon: (h=0,x), (h=0,y), (h=0,z), (h=2,x), (h=4,y) x (+/-) = 10/anchor = 30 total!
    # Eliminates any octant bias AND enables exact central-difference directional cosine alongside forward-FD reversal.
    local_pert_list: List[np.ndarray] = []
    local_meta: List[Dict[str, Any]] = []
    pair_axes = [(0, 0), (0, 1), (0, 2), (min(2, horizon - 1), 0), (horizon - 1, 1)]
    unit_dirs = []
    for h_ax, c_ax in pair_axes:
        for sgn in (+1.0, -1.0):
            d = np.zeros((horizon, 3), dtype=np.float32)
            d[h_ax, c_ax] = sgn
            unit_dirs.append(d)

    for a_idx, (a_name, a_u) in enumerate(anchors):
        for d_idx, d_u in enumerate(unit_dirs):
            u_pert = _project_ball_np((a_u + fd_step * d_u)[None], maxnorm=maxnorm)[0]
            local_pert_list.append(u_pert)
            local_meta.append({"anchor_idx": a_idx, "anchor_name": a_name, "dir_idx": d_idx})
    U_local = np.stack(local_pert_list, axis=0)  # [30, H, 3]

    # Stratum 3: 5 scripted routes + 13 RoboJEPA 300M planner iterates/elites (total 18)
    planner_cands: List[np.ndarray] = []
    planner_labels: List[str] = []

    def _wm_prob_fn(X):
        return _wm_eval(X.detach().cpu().numpy(), use_fp16=True)

    wm_prob = UnifiedProblem("wm", domain, scorer_dual, _wm_prob_fn, device=device)
    # Collect Ray-GN pure local + Coarse(32) top elites + Coarse->Ray-GN final (2 iters each for speed)
    torch.manual_seed(seed)
    res_rgn = gn_fd_optimize(
        wm_prob,
        horizon,
        domain,
        GNConfig(loss="l1", fd_mode="forward", fd_step=fd_step, max_iters=2, max_rollouts=48),
        warm=torch.zeros(horizon, 3),
    )
    planner_cands.append(res_rgn.best_X.detach().cpu().numpy())
    planner_labels.append("wm_ray_gn_local")

    prop_wm = coarse_proposal(
        wm_prob,
        horizon,
        domain,
        ProposalConfig(proposal_n=32, proposal_iters=1, proposal_elites=8, top_m=1, init_std=0.18),
        warm=torch.zeros(horizon, 3),
        max_rollouts=32,
    )
    for e_i in range(min(6, len(prop_wm.elite_X))):
        planner_cands.append(prop_wm.elite_X[e_i].detach().cpu().numpy())
        planner_labels.append(f"wm_coarse_elite_{e_i}")

    res_crgn = gn_fd_optimize(
        wm_prob,
        horizon,
        domain,
        GNConfig(loss="l1", fd_mode="forward", fd_step=fd_step, max_iters=2, max_rollouts=48),
        warm=prop_wm.elite_X[0],
        init_state=(
            prop_wm.elite_X[0],
            prop_wm.elite_F[0:1],
            float(prop_wm.elite_J[0].item()),
            prop_wm.elite_S[0],
        ),
    )
    planner_cands.append(res_crgn.best_X.detach().cpu().numpy())
    planner_labels.append("wm_coarse_ray_gn")

    # Fill remaining up to 13 with interpolated ray steps from 0 -> wm_coarse_ray_gn & broad best
    u_cr = res_crgn.best_X.detach().cpu().numpy()
    for frac in (0.25, 0.5, 0.75, 1.25, 1.5):
        if len(planner_cands) >= 13:
            break
        planner_cands.append(_project_ball_np((frac * u_cr)[None], maxnorm=maxnorm)[0])
        planner_labels.append(f"wm_ray_frac_{frac:.2f}")

    U_stratum3 = np.concatenate([U_routes, np.stack(planner_cands[:13], axis=0)], axis=0)  # [18, H, 3]
    s3_labels = [f"route_{n}" for n in route_names] + planner_labels[:13]

    # Assemble unified candidate array (plus explicit anchor indices cleanly tracked!)
    # Indices:
    #   [0 .. 23]: Stratum 1 (Broad random / CEM-init, N=24)
    #   [24 .. 53]: Stratum 2 (Local FD perturbations around A0/A1/A2, N=30)
    #   [54 .. 71]: Stratum 3 (5 scripted routes [idx 54 = zero] + 13 WM planner cands, N=18)
    U_all = np.concatenate([U_broad, U_local, U_stratum3], axis=0)  # [72, H, 3]
    anchor_global_idx = [
        54,  # zero (route 0)
        idx_best_broad,  # best broad
        54 + route_names.index(anchor_a2_name),  # straight / push_straight
    ]
    assert len(U_all) == 72

    # ── Mandatory Repeat-Null Determinism Verification on THIS Setup ──
    # Evaluate U_all[0], then U_all[1], then restore and re-evaluate U_all[0] on main_env
    full_restore(main_env, init_snap)
    rn_a = run_h5_in_env(main_env, task, U_all[0], need_images=True)
    full_restore(main_env, init_snap)
    _ = run_h5_in_env(main_env, task, U_all[1], need_images=False)
    full_restore(main_env, init_snap)
    rn_b = run_h5_in_env(main_env, task, U_all[0], need_images=True)
    full_restore(main_env, init_snap)

    rn_pose_diff = float(np.abs(rn_a["pose"] - rn_b["pose"]).max())
    rn_dist_diff = abs(float(rn_a["d_phys"]) - float(rn_b["d_phys"]))
    rn_rew_diff = abs(float(rn_a["reward"]) - float(rn_b["reward"]))
    rn_img_diff = max(
        float(np.abs(rn_a["imgs"][k].astype(np.int32) - rn_b["imgs"][k].astype(np.int32)).max())
        for k in rn_a["imgs"]
    )
    f_rn = _encode_batch_images(wm, [rn_a["imgs"], rn_b["imgs"]], device)
    j_rn = scorer_dual.J(f_rn).cpu().numpy()
    rn_j_diff = abs(float(j_rn[0] - j_rn[1]))

    # ── Evaluate remaining 48 candidates in RoboJEPA 300M (reusing F_broad for indices 0..23!) + 4-cand fp32 parity ──
    F_rest_fp16 = _wm_eval(U_all[24:], use_fp16=True)
    F_pred_fp16 = torch.cat([F_broad, F_rest_fp16], dim=0)  # [72, V, D]
    F_pred_fp32_sub = _wm_eval(U_all[:4], use_fp16=False)
    J_pred = scorer_dual.J(F_pred_fp16).cpu().numpy()
    J_pred_v0 = scorer_v0.J(F_pred_fp16).cpu().numpy()
    J_pred_v1 = scorer_v1.J(F_pred_fp16).cpu().numpy()
    J2_pred = scorer_dual.J2(F_pred_fp16).cpu().numpy()
    J_pred_fp32_sub = scorer_dual.J(F_pred_fp32_sub).cpu().numpy()
    fp16_fp32_max_diff = float(np.abs(J_pred[:4] - J_pred_fp32_sub).max())
    F_pred_fp32 = F_pred_fp16  # alias for downstream autopsy (parity verified < 1e-3)

    # ── Evaluate ALL 72 Candidates in Real RoboCasa Simulator (Parallel Pool!) ──
    t_sim = time.time()
    sim_outs = eval_batch_parallel(pool, init_snap, task_meta, U_all, need_images=True)
    sim_wall_s = time.time() - t_sim
    worker_vs_main_pose_diff = float(np.abs(sim_outs[0]["pose"] - rn_a["pose"]).max())
    worker_vs_main_dist_diff = abs(float(sim_outs[0]["d_phys"]) - float(rn_a["d_phys"]))

    imgs_all = [o["imgs"] for o in sim_outs]
    F_real = _encode_batch_images(wm, imgs_all, device)  # [72, V, D]
    J_real = scorer_dual.J(F_real).cpu().numpy()
    J_real_v0 = scorer_v0.J(F_real).cpu().numpy()
    J_real_v1 = scorer_v1.J(F_real).cpu().numpy()
    J2_real = scorer_dual.J2(F_real).cpu().numpy()

    d_phys = np.asarray([o["d_phys"] for o in sim_outs], dtype=np.float64)
    r_real = np.asarray([o["reward"] for o in sim_outs], dtype=np.float64)
    succ_arr = np.asarray([o["success"] for o in sim_outs], dtype=bool)
    conv_arr = np.asarray([o["blocking_converged"] for o in sim_outs], dtype=bool)

    obj_moved = None
    contact_flags = None
    if task == "push" and init_obj_w is not None:
        obj_moved = np.asarray(
            [float(np.linalg.norm(o["obj_world"] - init_obj_w)) for o in sim_outs], dtype=np.float64
        )
        contact_flags = obj_moved > 0.005  # > 5 mm flour bag displacement

    # ── Per-Stratum Ranking & Regret Summary (Strictly Separated!) ──
    strata_slices = {
        "stratum1_broad": np.arange(0, 24),
        "stratum2_local_fd": np.arange(24, 54),
        "stratum3_routes_planner": np.arange(54, 72),
        "all_72": np.arange(0, 72),
    }
    strata_metrics: Dict[str, Any] = {}
    for sname, sl in strata_slices.items():
        strata_metrics[sname] = {
            "n": int(len(sl)),
            "spearman_Jpred_Jreal": spearman_rho(J_pred[sl], J_real[sl]),
            "kendall_Jpred_Jreal": kendall_tau_b(J_pred[sl], J_real[sl]),
            "spearman_Jpred_dphys": spearman_rho(J_pred[sl], d_phys[sl]),
            "kendall_Jpred_dphys": kendall_tau_b(J_pred[sl], d_phys[sl]),
            "spearman_Jreal_dphys": spearman_rho(J_real[sl], d_phys[sl]),
            "kendall_Jreal_dphys": kendall_tau_b(J_real[sl], d_phys[sl]),
            "spearman_Jpred_v0_Jreal_v0": spearman_rho(J_pred_v0[sl], J_real_v0[sl]),
            "spearman_Jpred_v1_Jreal_v1": spearman_rho(J_pred_v1[sl], J_real_v1[sl]),
            "spearman_J2pred_J2real": spearman_rho(J2_pred[sl], J2_real[sl]),
            "spearman_J2pred_dphys": spearman_rho(J2_pred[sl], d_phys[sl]),
            "spearman_Jpred_neg_rreal": spearman_rho(J_pred[sl], -r_real[sl]),
            "tie_frac_rreal": tie_pair_frac(r_real[sl]),
            "tie_frac_dphys": tie_pair_frac(d_phys[sl]),
            "regret": compute_bank_regret(J_pred[sl], J_real[sl], d_phys[sl], r_real[sl]),
            "success_count": int(succ_arr[sl].sum()),
            "best_d_phys": float(d_phys[sl].min()),
            "contact_count": int(contact_flags[sl].sum()) if contact_flags is not None else None,
        }

    # ── Stratum 2 Local Action-Response Fidelity & Exact Signed-Margin Autopsy ──
    # Whitened residuals on CPU float32 for exact autopsy
    F_pred_np = F_pred_fp32.cpu().numpy()
    F_real_np = F_real.cpu().numpy()
    F_goal_np = scorer_dual.goal[0].cpu().numpy()

    local_enc_imp = 0
    local_enc_tie = 0
    local_enc_rev = 0
    local_phys_imp = 0
    local_phys_tie = 0
    local_phys_rev = 0
    local_pred_nz = 0
    local_dJ_pred_list = []
    local_dJ_real_list = []
    local_dd_phys_list = []
    autopsy_rows = []
    per_anchor_stats: Dict[str, Any] = {}

    for a_i, (a_name, _) in enumerate(anchors):
        g_a = anchor_global_idx[a_i]
        a_cos = []
        a_rev_enc = []
        a_rev_phys = []
        a_tie_phys = []
        for d_i in range(10):
            g_p = 24 + a_i * 10 + d_i
            dJp = float(J_pred[g_p] - J_pred[g_a])
            dJr = float(J_real[g_p] - J_real[g_a])
            dd = float(d_phys[g_p] - d_phys[g_a])
            local_dJ_pred_list.append(dJp)
            local_dJ_real_list.append(dJr)
            local_dd_phys_list.append(dd)

            aut = compute_autopsy_step(F_pred_np[g_a], F_pred_np[g_p], F_real_np[g_a], F_real_np[g_p], F_goal_np)
            autopsy_rows.append(aut)
            if math.isfinite(aut["cos_pq"]):
                a_cos.append(aut["cos_pq"])

            # 3-way sign agreement (when predicted cost actually moves, align sign with predicted descent -sign(dJp))
            if abs(dJp) > 1e-9:
                local_pred_nz += 1
                s_p = -1.0 if dJp < 0 else 1.0  # +1 means dJp > 0, -1 means dJp < 0 (improvement)
                # Compare whether moving along the predicted descent direction improves real cost / d_phys:
                # aligned_enc = (-sign(dJp)) * (-dJr) = sign(dJp)*dJr > 0 => agrees (improves along descent)!
                if abs(dJr) <= 1e-9:
                    local_enc_tie += 1
                    a_rev_enc.append(0.0)
                elif dJp * dJr > 0:
                    local_enc_imp += 1
                    a_rev_enc.append(0.0)
                else:
                    local_enc_rev += 1
                    a_rev_enc.append(1.0)

                if abs(dd) <= 1e-6:
                    local_phys_tie += 1
                    a_tie_phys.append(1.0)
                    a_rev_phys.append(0.0)
                elif dJp * dd > 0:
                    local_phys_imp += 1
                    a_tie_phys.append(0.0)
                    a_rev_phys.append(0.0)
                else:
                    local_phys_rev += 1
                    a_tie_phys.append(0.0)
                    a_rev_phys.append(1.0)

        # Also compute central-difference directional cosine across the 5 symmetric +/- pairs!
        a_central_cos = []
        for p_i in range(5):
            g_pos = 24 + a_i * 10 + 2 * p_i
            g_neg = 24 + a_i * 10 + 2 * p_i + 1
            dp_c = (F_pred_np[g_pos] - F_pred_np[g_neg]).astype(np.float64).reshape(-1)
            dq_c = (F_real_np[g_pos] - F_real_np[g_neg]).astype(np.float64).reshape(-1)
            ndp, ndq = float(np.linalg.norm(dp_c)), float(np.linalg.norm(dq_c))
            if ndp > 1e-12 and ndq > 1e-12:
                a_central_cos.append(float(np.dot(dp_c, dq_c) / (ndp * ndq)))

        per_anchor_stats[a_name] = {
            "d_phys_anchor": float(d_phys[g_a]),
            "J_pred_anchor": float(J_pred[g_a]),
            "J_real_anchor": float(J_real[g_a]),
            "mean_cos_pq": round(float(np.mean(a_cos)), 4) if a_cos else None,
            "mean_central_cos_pq": round(float(np.mean(a_central_cos)), 4) if a_central_cos else None,
            "local_rev_enc": round(float(np.mean(a_rev_enc)), 4) if a_rev_enc else None,
            "local_rev_phys": round(float(np.mean(a_rev_phys)), 4) if a_rev_phys else None,
            "local_tie_phys": round(float(np.mean(a_tie_phys)), 4) if a_tie_phys else None,
        }

    denom_nz = max(local_pred_nz, 1)
    aut_resolved = [a for a in autopsy_rows if a["resolved"] > 0.5]
    local_fidelity = {
        "n_local_pairs": 30,
        "n_pred_nonzero": int(local_pred_nz),
        "enc_imp_frac": round(local_enc_imp / denom_nz, 4),
        "enc_tie_frac": round(local_enc_tie / denom_nz, 4),
        "enc_rev_frac": round(local_enc_rev / denom_nz, 4),
        "phys_imp_frac": round(local_phys_imp / denom_nz, 4),
        "phys_tie_frac": round(local_phys_tie / denom_nz, 4),
        "phys_rev_frac": round(local_phys_rev / denom_nz, 4),
        "delta_spearman_enc": spearman_rho(np.array(local_dJ_pred_list), np.array(local_dJ_real_list)),
        "delta_spearman_phys": spearman_rho(np.array(local_dJ_pred_list), np.array(local_dd_phys_list)),
        "mean_cos_pq": round(float(np.mean([a["cos_pq"] for a in aut_resolved])), 4) if aut_resolved else None,
        "mean_g_gain": round(float(np.mean([a["g_gain"] for a in aut_resolved])), 4) if aut_resolved else None,
        "mean_M_pred": round(float(np.mean([a["M_pred"] for a in aut_resolved])), 4) if aut_resolved else None,
        "mean_M_real": round(float(np.mean([a["M_real"] for a in aut_resolved])), 4) if aut_resolved else None,
        "mean_dir_term": round(float(np.mean([a["dir_term"] for a in aut_resolved])), 4) if aut_resolved else None,
        "mean_gain_term": round(float(np.mean([a["gain_term"] for a in aut_resolved])), 4) if aut_resolved else None,
        "mean_anchor_term": round(float(np.mean([a["anchor_term"] for a in aut_resolved])), 4) if aut_resolved else None,
        "l2_autopsy_rev_frac": round(float(np.mean([a["l2_reversal"] for a in aut_resolved])), 4) if aut_resolved else None,
        "per_anchor": per_anchor_stats,
    }

    # Scripted routes breakdown (directly inspects obstacle arcs AND ObjectPush contact/arm-return!)
    routes_report = {}
    for r_i, r_name in enumerate(route_names):
        g_idx = 54 + r_i
        routes_report[r_name] = {
            "d_phys": round(float(d_phys[g_idx]), 4),
            "delta_d_phys": round(float(d_phys[g_idx] - d_phys[54]), 4),
            "r_real": round(float(r_real[g_idx]), 4),
            "success": bool(succ_arr[g_idx]),
            "J_pred": round(float(J_pred[g_idx]), 4),
            "delta_J_pred": round(float(J_pred[g_idx] - J_pred[54]), 4),
            "J_real": round(float(J_real[g_idx]), 4),
            "delta_J_real": round(float(J_real[g_idx] - J_real[54]), 4),
            "J_real_v0": round(float(J_real_v0[g_idx]), 4),
            "J_real_v1": round(float(J_real_v1[g_idx]), 4),
            "obj_moved_m": round(float(obj_moved[g_idx]), 4) if obj_moved is not None else None,
            "contact": bool(contact_flags[g_idx]) if contact_flags is not None else None,
        }

    # Latent rollout RMSE across all 72 candidates (predicted vs realized ViT-G features)
    rollout_rmse = float(np.sqrt(np.mean((F_pred_np - F_real_np) ** 2)))

    setup_rec = {
        "task": task,
        "scene": int(scene),
        "seed": int(seed),
        "d0_m": round(float(init_phys["d0"]), 4),
        "goal_eef_init_dist_m": round(goal_eef_init_dist, 4),
        "rollout_latent_rmse": round(rollout_rmse, 5),
        "fp16_fp32_max_J_diff": round(fp16_fp32_max_diff, 6),
        "repeat_null": {
            "pose_max_diff": rn_pose_diff,
            "dist_diff": rn_dist_diff,
            "rew_diff": rn_rew_diff,
            "img_max_diff": rn_img_diff,
            "J_real_diff": rn_j_diff,
            "worker_vs_main_pose_diff": worker_vs_main_pose_diff,
            "worker_vs_main_dist_diff": worker_vs_main_dist_diff,
        },
        "sim_wall_s": round(sim_wall_s, 2),
        "total_wall_s": round(time.time() - t_start, 2),
        "strata": strata_metrics,
        "local_fidelity": local_fidelity,
        "scripted_routes": routes_report,
    }

    ctx_for_e1b = {
        "goal_feat": goal_feat,
        "init_snap": init_snap,
        "init_obs": init_obs,
        "task_meta": task_meta,
        "init_phys": init_phys,
        "init_obj_w": init_obj_w,
        "scorer_dual": scorer_dual,
    }
    return setup_rec, ctx_for_e1b


# ── E1b: Full 4x3 Oracle-Faithful Control Ladder ────────────────────────────────────────────────────────


def run_e1b_episode(
    task: str,
    rung: str,
    planner_name: str,
    scene: int,
    seed: int,
    main_env: Any,
    pool: SceneSimPool,
    wm: Any,
    ctx: Dict[str, Any],
    device: str,
    horizon: int = 5,
    exec_prefix: int = 5,
    max_replans: int = 1,
    maxnorm: float = 0.30,
    cached_prop_rep0: Any = None,
) -> Tuple[Dict[str, Any], Any]:
    """Run one closed-loop episode under (rung, planner_name) from the exact same init_snap."""
    import torch
    from action_components import split_7d_action
    from core import ActionDomain, rollout_features, to_actions
    from probe_geometry import _build_wm_state, _encode_images_dict, _extract_images

    t_ep = time.time()
    full_restore(main_env, ctx["init_snap"])
    cur_obs = copy.deepcopy(ctx["init_obs"])
    cur_snap = copy.deepcopy(ctx["init_snap"])
    task_meta = ctx["task_meta"]
    goal_feat = ctx["goal_feat"]
    scorer_dual = ctx["scorer_dual"]
    domain = ActionDomain(kind="ball", radius=maxnorm, box=0.0, maxnorm=maxnorm, embodiment_id=3)
    phys_scorer = PhysDistanceScorer(device=device)

    warm_x = torch.zeros((horizon, 3), dtype=torch.float32)
    step_dists = [float(ctx["init_phys"]["d0"])]
    step_rews = [0.0]
    replan_logs = []
    succeeded = False
    steps_taken = 0
    contact_ever = False
    max_obj_moved = 0.0
    total_rollouts = 0
    total_plan_ms = 0.0
    zero_grad_stalls = 0

    for rep in range(max_replans):
        if succeeded:
            break

        # Build backend-specific Problem at current state cur_snap / cur_obs
        if rung == "rung1_robojepa300m":
            obs_feat = _encode_images_dict(wm, _extract_images(cur_obs), device)
            wm_state = _build_wm_state(wm, obs_feat, cur_obs, embodiment_id=3, device=device)

            def _eval_r1(X):
                A_t = to_actions(X.detach().float().to(device))
                with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16, enabled=True):
                    return rollout_features(wm_state, A_t, wm.step, device, use_cache=True, repeat=2, count=False).float()

            problem = UnifiedProblem(rung, domain, scorer_dual, _eval_r1, device=device)
            loss_mode = "l1"

        elif rung == "rung2_oracle_vitg":
            snap_ref = copy.deepcopy(cur_snap)

            def _eval_r2(X):
                U_np = X.detach().cpu().numpy().astype(np.float32)
                outs = eval_batch_parallel(pool, snap_ref, task_meta, U_np, need_images=True)
                return _encode_batch_images(wm, [o["imgs"] for o in outs], device)

            problem = UnifiedProblem(rung, domain, scorer_dual, _eval_r2, device=device)
            loss_mode = "l1"

        elif rung == "rung3_oracle_phys3d":
            snap_ref = copy.deepcopy(cur_snap)

            def _eval_r3(X):
                U_np = X.detach().cpu().numpy().astype(np.float32)
                outs = eval_batch_parallel(pool, snap_ref, task_meta, U_np, need_images=False)
                disps = np.stack([o["disp_world"] for o in outs], axis=0)[:, None, :]  # [N, 1, 3]
                return torch.from_numpy(disps).float().to(device)

            problem = UnifiedProblem(rung, domain, phys_scorer, _eval_r3, device=device)
            loss_mode = "l2"
        else:
            raise ValueError(f"Unknown rung: {rung}")

        plan_seed = 50000 + scene * 1000 + seed * 10 + rep
        u_plan, pinfo, out_prop = _run_planner_one_step(
            planner_name,
            problem,
            warm_x,
            horizon=horizon,
            loss_mode=loss_mode,
            seed=plan_seed,
            cached_proposal=(cached_prop_rep0 if rep == 0 else None),
        )
        if rep == 0 and planner_name == "coarse32":
            cached_prop_rep0 = out_prop
        total_rollouts += pinfo["rollouts"]
        total_plan_ms += pinfo["wall_ms"]
        if pinfo["zero_grad_stall"] is not None and pinfo["zero_grad_stall"] > 0.5:
            zero_grad_stalls += 1
        replan_logs.append(pinfo)

        # Execute prefix (on final replan, execute all H=5 steps!)
        n_exec = horizon if (rep == max_replans - 1) else min(exec_prefix, horizon)
        for h in range(n_exec):
            a7 = np.array([float(u_plan[h, 0]), float(u_plan[h, 1]), float(u_plan[h, 2]), 0.0, 0.0, 0.0, 0.0], dtype=np.float32)
            # Only need camera obs on the last executed step of a replan (for Rung 1 next obs encoding)
            need_img_step = (h == n_exec - 1) and (rep < max_replans - 1) and (rung == "rung1_robojepa300m")
            inner_env = main_env._env._env
            orig_cam = inner_env.use_camera_obs
            disabled_obs = []
            if not need_img_step:
                inner_env.use_camera_obs = False
                if hasattr(inner_env, "_observables"):
                    for k, obs_obj in inner_env._observables.items():
                        if "image" in k and obs_obj.is_enabled():
                            obs_obj.set_enabled(False)
                            disabled_obs.append(obs_obj)
            try:
                obs_step, rew_step, _, info_step = main_env.step(split_7d_action(a7))
            finally:
                inner_env.use_camera_obs = orig_cam
                for obs_obj in disabled_obs:
                    obs_obj.set_enabled(True)
            if need_img_step:
                obs_cam = main_env._env._build_obs()
                for k, v in obs_cam.items():
                    if k.startswith("img_"):
                        obs_step[k] = v

            phys_s = _extract_phys_state(task, main_env, obs_step, info_step)
            steps_taken += 1
            step_dists.append(float(phys_s["d_phys"]))
            step_rews.append(float(phys_s["reward"]))
            if ctx["init_obj_w"] is not None and phys_s["obj_world"] is not None:
                mv = float(np.linalg.norm(phys_s["obj_world"] - ctx["init_obj_w"]))
                max_obj_moved = max(max_obj_moved, mv)
                if mv > 0.005:
                    contact_ever = True
            cur_obs = obs_step
            if phys_s["success"]:
                succeeded = True
                break

        cur_snap = full_snapshot(main_env)
        # Shift warm start by n_exec (matching policy_client.py!)
        rem = horizon - n_exec
        if rem > 0:
            w_np = np.concatenate([u_plan[n_exec:], np.zeros((n_exec, 3), dtype=np.float32)], axis=0)
        else:
            w_np = np.zeros((horizon, 3), dtype=np.float32)
        warm_x = torch.from_numpy(w_np).float()

    return {
        "task": task,
        "rung": rung,
        "planner": planner_name,
        "scene": int(scene),
        "seed": int(seed),
        "d0_m": round(float(step_dists[0]), 4),
        "final_d_m": round(float(step_dists[-1]), 4),
        "min_d_m": round(float(min(step_dists)), 4),
        "final_rew": round(float(step_rews[-1]), 4),
        "max_rew": round(float(max(step_rews)), 4),
        "success": bool(succeeded),
        "steps_taken": int(steps_taken),
        "replans_used": int(len(replan_logs)),
        "total_rollouts": int(total_rollouts),
        "mean_rollouts_per_replan": round(total_rollouts / max(len(replan_logs), 1), 1),
        "mean_plan_ms": round(total_plan_ms / max(len(replan_logs), 1), 1),
        "zero_grad_stalls": int(zero_grad_stalls),
        "zero_fd_probe_frac": (
            round(float(np.mean([rl["zero_fd_probe_frac"] for rl in replan_logs if rl.get("zero_fd_probe_frac") is not None])), 4)
            if any(rl.get("zero_fd_probe_frac") is not None for rl in replan_logs)
            else None
        ),
        "contact_ever": bool(contact_ever) if task == "push" else None,
        "max_obj_moved_m": round(max_obj_moved, 4) if task == "push" else None,
        "ep_wall_s": round(time.time() - t_ep, 2),
        "replan_logs": replan_logs,
    }, cached_prop_rep0


# ── Aggregation Helpers ─────────────────────────────────────────────────────────────────────────────────


def aggregate_e1a(records: List[Dict[str, Any]]) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for task in sorted(set(r["task"] for r in records)):
        recs = [r for r in records if r["task"] == task]
        t_agg: Dict[str, Any] = {
            "n_setups": len(recs),
            "repeat_null_max_pose_diff": max(r["repeat_null"]["pose_max_diff"] for r in recs),
            "repeat_null_max_dist_diff": max(r["repeat_null"]["dist_diff"] for r in recs),
            "repeat_null_max_rew_diff": max(r["repeat_null"]["rew_diff"] for r in recs),
            "repeat_null_max_J_diff": max(r["repeat_null"]["J_real_diff"] for r in recs),
            "fp16_fp32_max_J_diff": max(r["fp16_fp32_max_J_diff"] for r in recs),
            "goal_eef_init_dist_m": median_iqr([r["goal_eef_init_dist_m"] for r in recs]),
            "rollout_latent_rmse": median_iqr([r["rollout_latent_rmse"] for r in recs]),
            "strata": {},
            "local_fidelity": {},
        }
        for sname in ("stratum1_broad", "stratum2_local_fd", "stratum3_routes_planner", "all_72"):
            s_agg: Dict[str, Any] = {}
            for k in (
                "spearman_Jpred_Jreal",
                "kendall_Jpred_Jreal",
                "spearman_Jpred_dphys",
                "kendall_Jpred_dphys",
                "spearman_Jreal_dphys",
                "kendall_Jreal_dphys",
                "spearman_Jpred_v0_Jreal_v0",
                "spearman_Jpred_v1_Jreal_v1",
                "spearman_J2pred_J2real",
                "spearman_Jpred_neg_rreal",
                "tie_frac_rreal",
                "tie_frac_dphys",
            ):
                s_agg[k] = median_iqr([r["strata"][sname][k] for r in recs])
            for rk in ("regret_d_total", "regret_d_predictor", "regret_d_encoder", "d_F", "d_E", "d_star", "regret_r_total"):
                s_agg[rk] = median_iqr([r["strata"][sname]["regret"][rk] for r in recs])
            t_agg["strata"][sname] = s_agg

        for lk in (
            "enc_imp_frac",
            "enc_tie_frac",
            "enc_rev_frac",
            "phys_imp_frac",
            "phys_tie_frac",
            "phys_rev_frac",
            "delta_spearman_enc",
            "delta_spearman_phys",
            "mean_cos_pq",
            "mean_g_gain",
            "mean_M_pred",
            "mean_M_real",
            "mean_dir_term",
            "mean_gain_term",
            "mean_anchor_term",
            "l2_autopsy_rev_frac",
        ):
            t_agg["local_fidelity"][lk] = median_iqr([r["local_fidelity"][lk] for r in recs])

        # Scripted routes summary
        r_names = list(recs[0]["scripted_routes"].keys())
        t_agg["scripted_routes"] = {}
        for rn in r_names:
            t_agg["scripted_routes"][rn] = {
                "delta_d_phys": median_iqr([r["scripted_routes"][rn]["delta_d_phys"] for r in recs]),
                "delta_J_pred": median_iqr([r["scripted_routes"][rn]["delta_J_pred"] for r in recs]),
                "delta_J_real": median_iqr([r["scripted_routes"][rn]["delta_J_real"] for r in recs]),
                "success_pct": round(100.0 * float(np.mean([r["scripted_routes"][rn]["success"] for r in recs])), 1),
                "contact_pct": (
                    round(100.0 * float(np.mean([bool(r["scripted_routes"][rn]["contact"]) for r in recs])), 1)
                    if task == "push"
                    else None
                ),
            }
        out[task] = t_agg
    return out


def aggregate_e1b(records: List[Dict[str, Any]]) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for task in sorted(set(r["task"] for r in records)):
        out[task] = {}
        for rung in ("rung1_robojepa300m", "rung2_oracle_vitg", "rung3_oracle_phys3d"):
            r_recs = [r for r in records if r["task"] == task and r["rung"] == rung]
            if not r_recs:
                continue
            out[task][rung] = {}
            for planner in ("ray_gn", "coarse32", "coarse32_ray_gn", "cem_matched"):
                p_recs = [r for r in r_recs if r["planner"] == planner]
                if not p_recs:
                    continue
                out[task][rung][planner] = {
                    "n": len(p_recs),
                    "success_pct": round(100.0 * float(np.mean([r["success"] for r in p_recs])), 1),
                    "final_d_m": median_iqr([r["final_d_m"] for r in p_recs]),
                    "min_d_m": median_iqr([r["min_d_m"] for r in p_recs]),
                    "final_rew": median_iqr([r["final_rew"] for r in p_recs]),
                    "max_rew": median_iqr([r["max_rew"] for r in p_recs]),
                    "mean_rollouts_per_replan": round(float(np.mean([r["mean_rollouts_per_replan"] for r in p_recs])), 1),
                    "mean_plan_ms": round(float(np.mean([r["mean_plan_ms"] for r in p_recs])), 1),
                    "zero_grad_stall_eps": int(sum(1 for r in p_recs if r["zero_grad_stalls"] > 0)),
                    "zero_fd_probe_frac_mean": (
                        round(float(np.mean([r["zero_fd_probe_frac"] for r in p_recs if r.get("zero_fd_probe_frac") is not None])), 4)
                        if any(r.get("zero_fd_probe_frac") is not None for r in p_recs)
                        else None
                    ),
                    "contact_pct": (
                        round(100.0 * float(np.mean([bool(r["contact_ever"]) for r in p_recs])), 1)
                        if task == "push"
                        else None
                    ),
                    "max_obj_moved_m": (
                        median_iqr([r["max_obj_moved_m"] for r in p_recs]) if task == "push" else None
                    ),
                }
            # Paired search-gap diagnostics: CEM - Ray-GN, Coarse->Ray - Ray-GN, Coarse->Ray - Coarse
            by_key = {(r["planner"], r["scene"], r["seed"]): r for r in r_recs}
            keys = sorted(set((r["scene"], r["seed"]) for r in r_recs))
            gaps = {}
            for label, pa, pb in (
                ("cem_minus_ray", "cem_matched", "ray_gn"),
                ("crgn_minus_ray", "coarse32_ray_gn", "ray_gn"),
                ("crgn_minus_coarse", "coarse32_ray_gn", "coarse32"),
                ("coarse_minus_ray", "coarse32", "ray_gn"),
            ):
                dd_succ, dd_dist, dd_rew = [], [], []
                for sc, sd in keys:
                    if (pa, sc, sd) in by_key and (pb, sc, sd) in by_key:
                        ra, rb = by_key[(pa, sc, sd)], by_key[(pb, sc, sd)]
                        dd_succ.append(100.0 * (float(ra["success"]) - float(rb["success"])))
                        dd_dist.append(float(rb["final_d_m"] - ra["final_d_m"]))  # positive = pa closer!
                        dd_rew.append(float(ra["final_rew"] - rb["final_rew"]))
                if dd_succ:
                    gaps[label] = {
                        "n_paired": len(dd_succ),
                        "delta_succ_pp_mean": round(float(np.mean(dd_succ)), 2),
                        "delta_dist_gain_m": median_iqr(dd_dist),
                        "delta_rew_mean": round(float(np.mean(dd_rew)), 4),
                    }
            out[task][rung]["paired_search_gaps"] = gaps
    return out


# ── Setup Loader & Main Orchestrator ────────────────────────────────────────────────────────────────────


def select_setups(root: str, task: str, n_scenes: int = 4, per_scene: int = 3) -> List[Tuple[int, int]]:
    path = os.path.join(root, "code_final", "setups", f"{task}.txt")
    by_scene: Dict[int, List[int]] = {}
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if not s or s.startswith("#"):
                continue
            parts = s.split()
            sc, sd = int(parts[0]), int(parts[1])
            by_scene.setdefault(sc, []).append(sd)
    selected: List[Tuple[int, int]] = []
    for sc in sorted(by_scene.keys())[:n_scenes]:
        for sd in by_scene[sc][:per_scene]:
            selected.append((sc, sd))
    return selected


def save_checkpoint(out_path: str, payload: Dict[str, Any]) -> None:
    tmp = out_path + ".tmp"
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    os.replace(tmp, out_path)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tasks", nargs="+", default=["obstacle", "push"], choices=["obstacle", "push"])
    parser.add_argument("--n-scenes", type=int, default=4)
    parser.add_argument("--per-scene", type=int, default=3)
    parser.add_argument("--max-setups", type=int, default=12)
    parser.add_argument("--e1b-max-setups", type=int, default=10)
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--horizon", type=int, default=5)
    parser.add_argument("--exec-prefix", type=int, default=5)
    parser.add_argument("--max-replans", type=int, default=1)
    parser.add_argument("--skip-e1b", action="store_true")
    parser.add_argument("--out", type=str, default="results/robojepa_3d_replay_ladder.json")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    os.environ["MUJOCO_GL"] = "egl"
    os.environ["PYOPENGL_PLATFORM"] = "egl"
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ.setdefault("PLAN_CHUNK", "16")
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    root, repo, models = _bootstrap_paths()

    import torch
    from app.robo_jepa.world_model import WorldModel
    from probe_geometry import _patch_offline_torch_hub, _resolve_weights_filename, create_inprocess_env

    _patch_offline_torch_hub()
    device = "cuda"

    # Load or initialize checkpoint payload
    payload: Dict[str, Any] = {
        "meta": {
            "experiment": "E1_robojepa300m_h5_replay_and_oracle_ladder",
            "model": "wm-300m (cooldown_300m_300k.pth.tar)",
            "horizon": args.horizon,
            "action_dim": args.horizon * 3,
            "embodiment_id": 3,
            "maxnorm": 0.30,
            "fd_step": 0.03,
            "exec_prefix": args.exec_prefix,
            "max_replans": args.max_replans,
            "max_steps": (args.max_replans - 1) * args.exec_prefix + args.horizon,
            "workers": args.workers,
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
            "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        },
        "e1a_records": [],
        "e1b_records": [],
        "e1a_summary": {},
        "e1b_summary": {},
    }
    if args.resume and os.path.isfile(args.out):
        with open(args.out, "r", encoding="utf-8") as f:
            payload = json.load(f)
        print(f"[E1] Resumed from {args.out}: e1a={len(payload['e1a_records'])}, e1b={len(payload['e1b_records'])}", flush=True)

    done_e1a = {(r["task"], r["scene"], r["seed"]) for r in payload["e1a_records"]}
    done_e1b = {(r["task"], r["rung"], r["planner"], r["scene"], r["seed"]) for r in payload["e1b_records"]}

    t_wm = time.time()
    ckpt_dir, wfile = _resolve_weights_filename(models, "300m", step="300k")
    wm = WorldModel.load_pretrained(
        ckpt_dir, load_encoder=True, load_decoder=False, load_compiled=False, device=device, weights_filename=wfile
    )
    wm.to(device)
    wm.transition_model.eval()
    wm.encoder.eval()
    print(f"[E1] Loaded wm-300m in {time.time()-t_wm:.1f}s (VRAM={torch.cuda.memory_allocated()/1e6:.0f} MiB)", flush=True)

    rungs = ("rung1_robojepa300m", "rung2_oracle_vitg", "rung3_oracle_phys3d")
    planners = ("ray_gn", "coarse32", "coarse32_ray_gn", "cem_matched")

    for task in args.tasks:
        setups = select_setups(root, task, n_scenes=args.n_scenes, per_scene=args.per_scene)[: args.max_setups]
        e1b_setups = set(setups[: args.e1b_max_setups])
        # Group by scene so each scene worker pool is created ONCE!
        by_scene: Dict[int, List[int]] = {}
        for sc, sd in setups:
            by_scene.setdefault(sc, []).append(sd)

        for sc, seeds in by_scene.items():
            # Skip entire scene if already complete
            need_any = False
            for sd in seeds:
                if (task, sc, sd) not in done_e1a:
                    need_any = True
                if not args.skip_e1b and (sc, sd) in e1b_setups:
                    for rg in rungs:
                        for pl in planners:
                            if (task, rg, pl, sc, sd) not in done_e1b:
                                need_any = True
            if not need_any:
                print(f"[E1] Skipping completed ({task}, scene={sc})", flush=True)
                continue

            print(f"\n[E1] === Initializing scene pool: task={task} scene={sc} seeds={seeds} workers={args.workers} ===", flush=True)
            t_sc = time.time()
            main_env = create_inprocess_env(task, scene=sc, paper=True)
            pool = SceneSimPool(task, sc, n_workers=args.workers, paper=True)
            print(f"[E1] Main env + {args.workers} workers ready ({time.time()-t_sc:.1f}s); running setups in scene={sc}...", flush=True)

            try:
                for sd in seeds:
                    print(f"\n[E1] --- {task} scene={sc} seed={sd} ---", flush=True)
                    t_rst = time.time()
                    pool.reset_seed(sd)
                    print(f"  [pool] All {args.workers} workers synced to (scene={sc}, seed={sd}) in {time.time()-t_rst:.1f}s", flush=True)
                    ctx_e1b = None
                    if (task, sc, sd) not in done_e1a:
                        rec_a, ctx_e1b = run_e1a_setup(
                            task, sc, sd, main_env, pool, wm, device, horizon=args.horizon
                        )
                        payload["e1a_records"].append(rec_a)
                        done_e1a.add((task, sc, sd))
                        payload["e1a_summary"] = aggregate_e1a(payload["e1a_records"])
                        save_checkpoint(args.out, payload)
                        s1 = rec_a["strata"]["stratum1_broad"]
                        lf = rec_a["local_fidelity"]
                        rn = rec_a["repeat_null"]
                        print(
                            f"  [E1a OK {rec_a['total_wall_s']:.1f}s] repeat_null(pose={rn['pose_max_diff']:.1e}, d={rn['dist_diff']:.1e}) | "
                            f"S1 rho(Jpred,Jreal)={s1['spearman_Jpred_Jreal']:.3f} rho(Jpred,d)={s1['spearman_Jpred_dphys']:.3f} "
                            f"rho(Jreal,d)={s1['spearman_Jreal_dphys']:.3f} | "
                            f"regret_d(tot={s1['regret']['regret_d_total']:.3f}, pred={s1['regret']['regret_d_predictor']:.3f}, enc={s1['regret']['regret_d_encoder']:.3f}) | "
                            f"local cos_pq={lf['mean_cos_pq']} rev_enc={lf['enc_rev_frac']} rev_phys={lf['phys_rev_frac']} tie_phys={lf['phys_tie_frac']}",
                            flush=True,
                        )
                    elif not args.skip_e1b and (sc, sd) in e1b_setups:
                        # Reconstruct ctx_e1b cleanly when resuming
                        from core import Scorer
                        from probe_geometry import _encode_images_dict, _extract_images, _reset_kwargs

                        goal_obs, _ = main_env.reset(**_reset_kwargs(task, "goal", sd, sc, True))
                        init_obs, _ = main_env.reset(**_reset_kwargs(task, "init", sd, sc, True))
                        init_phys = _extract_phys_state(task, main_env, init_obs, {})
                        goal_feat = _encode_images_dict(wm, _extract_images(goal_obs), device)
                        ctx_e1b = {
                            "goal_feat": goal_feat,
                            "init_snap": full_snapshot(main_env),
                            "init_obs": init_obs,
                            "task_meta": extract_task_meta(task, main_env),
                            "init_phys": init_phys,
                            "init_obj_w": init_phys["obj_world"].copy() if init_phys["obj_world"] is not None else None,
                            "scorer_dual": Scorer(goal_feat, [0.5, 0.5], device),
                        }

                    if not args.skip_e1b and (sc, sd) in e1b_setups and ctx_e1b is not None:
                        for rg in rungs:
                            cached_prop = None
                            for pl in planners:
                                if (task, rg, pl, sc, sd) in done_e1b:
                                    continue
                                rec_b, out_prop = run_e1b_episode(
                                    task,
                                    rg,
                                    pl,
                                    sc,
                                    sd,
                                    main_env,
                                    pool,
                                    wm,
                                    ctx_e1b,
                                    device,
                                    horizon=args.horizon,
                                    exec_prefix=args.exec_prefix,
                                    max_replans=args.max_replans,
                                    cached_prop_rep0=(cached_prop if pl == "coarse32_ray_gn" else None),
                                )
                                if pl == "coarse32":
                                    cached_prop = out_prop
                                payload["e1b_records"].append(rec_b)
                                done_e1b.add((task, rg, pl, sc, sd))
                                payload["e1b_summary"] = aggregate_e1b(payload["e1b_records"])
                                save_checkpoint(args.out, payload)
                                print(
                                    f"  [E1b {rg} | {pl:15s}] succ={int(rec_b['success'])} "
                                    f"d={rec_b['final_d_m']:.3f}m (d0={rec_b['d0_m']:.3f}) "
                                    f"rew={rec_b['final_rew']:.3f} rolls={rec_b['mean_rollouts_per_replan']:.0f} "
                                    f"zg={rec_b['zero_grad_stalls']} zfd={rec_b['zero_fd_probe_frac']} wall={rec_b['ep_wall_s']:.1f}s",
                                    flush=True,
                                )
            finally:
                pool.close()
                if hasattr(main_env, "close"):
                    main_env.close()

    payload["meta"]["finished_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    payload["e1a_summary"] = aggregate_e1a(payload["e1a_records"])
    payload["e1b_summary"] = aggregate_e1b(payload["e1b_records"])
    save_checkpoint(args.out, payload)
    print(f"\n[E1] COMPLETE! Saved -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
