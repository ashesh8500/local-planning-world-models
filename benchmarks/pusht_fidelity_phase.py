#!/usr/bin/env python3
"""Controlled 2D Fidelity Phase Diagram (PushT): When Do Better World Models Need Less Search?

Tests whether LOCAL action-response fidelity governs the gap between narrow local planning
(proposal_n=0 GN-1x / Ray-GN) and broad search (Coarse->Ray-GN / CEM) BEYOND aggregate
5-step rollout RMS and global candidate ranking agreement — while separating:
  1. Predictor dynamics unfaithfulness (value magnitude vs. local spatial correlation length),
  2. Structured real neural predictor error in the SAME frozen encoder space:
       F_t(U) = (1 - t) F_oracle(U) + t F_learned(U),  t in {0.0, 0.25, 0.50, 0.75, 1.0},
  3. Visual encoder objective distortion (Oracle+Encoder vs. Pure Physical Oracle),
  4. Physical zero-gradient non-contact plateaus (Block-Only Physical Oracle vs. Full-State).

Strict methodological controls (locking #183, #187, #188):
  - All 6 planners optimize the EXACT same action parameterization and bounds ([p025, p975]):
      gn_1x           : pure local (proposal_n=0, top_m=1, step_alphas=(1.0,))
      ray_gn          : pure local (proposal_n=0, top_m=1, step_alphas=(0.25,1,2,4,8,16))
      coarse16_only   : proposal-only baseline (u=0 + 16 proposals, 0 local refinement)
      coarse16_ray_gn : exact same 16 proposals + Ray-GN refinement from best start (top_m=1)
      cem_matched     : CEM matched to coarse16_ray_gn rollout budget (bug-free best_act)
      cem_high        : high-budget CEM (128 x 8 = 1,024 rollouts, upper sampling reference)
  - Bit-exact deterministic PushT-v1 simulation via env.reset(seed=ep_seed) + _set_state
    verified at startup (repeat_null_max_state_diff == 0.0, img_diff == 0).
  - Strictly fresh, disjoint confirmation episodes from pusht_lewm_val50_test100.h5
    (orig_ep_id >= 17750 > 16815, 0 overlap with train, test or validation splits; 100% unique ep IDs).
  - Primary PushT physical metrics: block_xy_dist (px), block_angle_deg, blk_succ (d_blk<20 & |dth|<20deg),
    PLUS official swm/PushT-v1 eval_state metrics (swm_succ, d_pos4, d_agent_xy, d_state_7d).
  - Separate encoder-specific real checkpoints (Arm A, lewm_official) logged in their own
    section — never plotted on the same sigma axis as the primary frozen encoder.
"""

from __future__ import annotations

import argparse
import json
import math
import multiprocessing as mp
import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")

import numpy as np
from scipy.stats import kendalltau, spearmanr, wilcoxon
import torch
import torch.nn as nn


# ── Multiprocessing PushT Simulation Worker Pool ───────────────────────────────────────────────────────

_WORKER_ENV = None


def _init_sim_worker() -> None:
    os.environ["SDL_VIDEODRIVER"] = "dummy"
    import warnings

    warnings.filterwarnings("ignore")
    import gymnasium as gym
    import stable_worldmodel as swm  # noqa: F401

    global _WORKER_ENV
    _WORKER_ENV = gym.make("swm/PushT-v1", max_episode_steps=200, render_mode="rgb_array")


def _sim_worker_chunk(
    args: Tuple[int, np.ndarray, np.ndarray, np.ndarray, bool],
) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    """Run deterministic 25-step PushT rollouts without early termination (exact H=5 forward map)."""
    ep_seed, start_state, goal_state, acts_raw_chunk, need_img = args
    env = _WORKER_ENV
    unw = env.unwrapped
    S = acts_raw_chunk.shape[0]
    states = np.empty((S, len(start_state)), dtype=np.float64)
    imgs = np.empty((S, 224, 224, 3), dtype=np.uint8) if need_img else None
    for s in range(S):
        env.reset(seed=ep_seed)
        unw._set_state(start_state)
        unw._set_goal_state(goal_state)
        for a in acts_raw_chunk[s]:
            unw.step(a)
        states[s] = np.asarray(unw._get_obs(), dtype=np.float64)
        if need_img:
            imgs[s] = unw.render()
    return states, imgs


class ParallelPushTSim:
    """Persistent CPU worker pool for bit-exact deterministic PushT forward rollouts."""

    def __init__(self, n_workers: int, a_mean: np.ndarray, a_std: np.ndarray):
        self.n_workers = max(1, int(n_workers))
        self.a_mean = np.asarray(a_mean, dtype=np.float64)
        self.a_std = np.asarray(a_std, dtype=np.float64)
        self.pool = None
        self.local_env = None
        if self.n_workers > 1:
            ctx = mp.get_context("spawn")
            self.pool = ctx.Pool(self.n_workers, initializer=_init_sim_worker)
        else:
            import gymnasium as gym
            import stable_worldmodel as swm  # noqa: F401

            self.local_env = gym.make("swm/PushT-v1", max_episode_steps=200, render_mode="rgb_array")

    def close(self) -> None:
        if self.pool is not None:
            self.pool.close()
            self.pool.join()
            self.pool = None
        if self.local_env is not None:
            self.local_env.close()
            self.local_env = None

    def rollout_batch(
        self,
        ep_seed: int,
        start_state: np.ndarray,
        goal_state: np.ndarray,
        A_norm_batch: np.ndarray,  # [S, 5, 10]
        need_img: bool = True,
        a_mean: Optional[np.ndarray] = None,
        a_std: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, Optional[np.ndarray]]:
        S = int(A_norm_batch.shape[0])
        am = self.a_mean if a_mean is None else np.asarray(a_mean, dtype=np.float64)
        ast = self.a_std if a_std is None else np.asarray(a_std, dtype=np.float64)
        acts_raw = (A_norm_batch.reshape(S, 25, 2) * ast + am).astype(np.float32)
        if self.pool is None or S <= 2:
            if self.local_env is None:
                import gymnasium as gym
                import stable_worldmodel as swm  # noqa: F401

                self.local_env = gym.make("swm/PushT-v1", max_episode_steps=200, render_mode="rgb_array")
            env = self.local_env
            unw = env.unwrapped
            states = np.empty((S, len(start_state)), dtype=np.float64)
            imgs = np.empty((S, 224, 224, 3), dtype=np.uint8) if need_img else None
            for s in range(S):
                env.reset(seed=ep_seed)
                unw._set_state(start_state)
                unw._set_goal_state(goal_state)
                for a in acts_raw[s]:
                    unw.step(a)
                states[s] = np.asarray(unw._get_obs(), dtype=np.float64)
                if need_img:
                    imgs[s] = unw.render()
            return states, imgs

        n_chunks = min(self.n_workers, S)
        idx_splits = np.array_split(np.arange(S), n_chunks)
        tasks = [
            (ep_seed, start_state, goal_state, acts_raw[idxs], need_img)
            for idxs in idx_splits
            if len(idxs) > 0
        ]
        res = self.pool.map(_sim_worker_chunk, tasks)
        states = np.concatenate([r[0] for r in res], axis=0)
        imgs = np.concatenate([r[1] for r in res], axis=0) if need_img else None
        return states, imgs


# ── Fast Batched MPS/GPU ImageNet ViT Encoder ──────────────────────────────────────────────────────────


class FastEncoder:
    def __init__(self, model: nn.Module, device: torch.device, batch_size: int = 64):
        self.model = model
        self.device = device
        self.batch_size = batch_size
        self.im_mean = torch.tensor([0.485, 0.456, 0.406], device=device, dtype=torch.float32).view(1, 1, 3, 1, 1)
        self.im_std = torch.tensor([0.229, 0.224, 0.225], device=device, dtype=torch.float32).view(1, 1, 3, 1, 1)

    def sync(self) -> None:
        if self.device.type == "mps":
            torch.mps.synchronize()
        elif self.device.type == "cuda":
            torch.cuda.synchronize()

    def encode_np(self, imgs_u8: np.ndarray) -> np.ndarray:
        """imgs_u8: [N, 224, 224, 3] uint8 -> [N, D] float64."""
        N = imgs_u8.shape[0]
        outs = []
        with torch.no_grad():
            for i0 in range(0, N, self.batch_size):
                px = torch.from_numpy(imgs_u8[i0 : i0 + self.batch_size]).to(self.device)
                px = px.permute(0, 3, 1, 2).float().div_(255.0)
                if px.shape[-1] != 224 or px.shape[-2] != 224:
                    px = torch.nn.functional.interpolate(px, size=(224, 224), mode="bilinear", align_corners=False)
                px = px.unsqueeze(1).sub_(self.im_mean).div_(self.im_std)
                emb = self.model.encode({"pixels": px})["emb"][:, 0].float().cpu().numpy().astype(np.float64)
                outs.append(emb)
        return np.concatenate(outs, axis=0)


# ── Deterministic Smooth Random-Fourier Bias Field (Magnitude × Correlation Length) ───────────────────


@dataclass
class FourierBiasField:
    """Episode-fixed deterministic zero-mean random-Fourier bias field b_ep(U) normalized to unit relative RMS.

    b_raw(U) = sqrt(2/K) * cos(U @ Omega.T + phi) @ W.T
    b_ep(U)  = scale * (b_raw(U) - mean_norm)
    where Omega_kj ~ N(0, omega^2 / dim), so ||grad_U b||_F / ||b||_2 scales linearly with omega
    while value RMS on the independent normalization bank equals delta_ref exactly for ANY omega,
    with zero DC-offset confounding between smooth and rough fields.
    """

    omega_mat: np.ndarray  # [K, dim]
    phi: np.ndarray        # [K]
    W: np.ndarray          # [D, K]
    mean_vec: np.ndarray   # [D] empirical mean on U_norm (subtracted so E[b_ep]=0)
    scale: float           # scalar normalization so RMS(||b_ep(U_norm)||_2) == delta_ref
    freq_omega: float

    def __call__(self, U: np.ndarray) -> np.ndarray:
        U = np.asarray(U, dtype=np.float64)
        if U.ndim == 1:
            U = U[None, :]
        K = self.omega_mat.shape[0]
        feat = math.sqrt(2.0 / float(K)) * np.cos(U @ self.omega_mat.T + self.phi[None, :])  # [S, K]
        return ((feat @ self.W.T) - self.mean_vec[None, :]) * self.scale  # [S, D]


def build_fourier_bias_field(
    dim: int,
    latent_dim: int,
    freq_omega: float,
    U_norm: np.ndarray,
    delta_ref_norm: float,
    seed: int,
    n_features: int = 128,
) -> FourierBiasField:
    rng = np.random.default_rng(seed)
    omega_mat = rng.normal(0.0, float(freq_omega) / math.sqrt(float(dim)), size=(n_features, dim))
    phi = rng.uniform(0.0, 2.0 * math.pi, size=(n_features,))
    W = rng.standard_normal((latent_dim, n_features)) / math.sqrt(float(latent_dim))
    raw = FourierBiasField(
        omega_mat=omega_mat, phi=phi, W=W,
        mean_vec=np.zeros(latent_dim, dtype=np.float64), scale=1.0, freq_omega=float(freq_omega),
    )
    b_norm_raw = raw(U_norm)
    mean_vec = np.mean(b_norm_raw, axis=0)
    b_centered = b_norm_raw - mean_vec[None, :]
    rms_b = float(np.sqrt(np.mean(np.sum(b_centered * b_centered, axis=-1))))
    scale = float(delta_ref_norm) / max(rms_b, 1e-12)
    return FourierBiasField(
        omega_mat=omega_mat, phi=phi, W=W, mean_vec=mean_vec, scale=scale, freq_omega=float(freq_omega)
    )


# ── Instrumented Pure-Local / Coarse->Local / Proposal-Only / CEM Planners ─────────────────────────────


def solve_instrumented_gn(
    eval_residuals_fn: Callable[[np.ndarray], np.ndarray],
    dim: int,
    lo: np.ndarray,
    hi: np.ndarray,
    sc_mod: Any,
    *,
    max_iters: int = 6,
    fd_step: float = 0.12,
    step_alphas: Tuple[float, ...] = (0.25, 1.0, 2.0, 4.0, 8.0, 16.0),
    damping_mults: Tuple[float, ...] = (0.25, 1.0, 4.0),
    proposal_n: int = 0,
    top_m: int = 1,
    saddle_guard: bool = True,
    seed: int = 0,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Exact solvers_core.solve_ray_gn logic with dead/zero-FD telemetry and strict proposal_n=0 support."""
    rollouts = 0
    fd_lin = 0
    fd_coords_total = 0
    fd_coords_zero = 0
    fd_grad_zero = 0
    saddle_adoptions = 0
    alphas_all: List[float] = []

    def eval_batch(U_np: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        nonlocal rollouts
        U_np = np.asarray(U_np, dtype=np.float64)
        R = np.asarray(eval_residuals_fn(U_np), dtype=np.float64)
        C = np.sum(R * R, axis=-1)
        rollouts += int(U_np.shape[0])
        return R, C

    def build_fd(u: np.ndarray, s: float) -> Tuple[np.ndarray, np.ndarray]:
        pts = np.repeat(u[None, :], 2 * dim, axis=0)
        denoms = np.empty(dim, dtype=np.float64)
        for j in range(dim):
            half_span = 0.5 * (hi[j] - lo[j])
            s_eff = min(s, half_span)
            c = min(max(float(u[j]), lo[j] + s_eff), hi[j] - s_eff)
            a, b = max(c - s_eff, lo[j]), min(c + s_eff, hi[j])
            pts[2 * j, j] = a
            pts[2 * j + 1, j] = b
            denoms[j] = max(b - a, 1e-12)
        return pts, denoms

    def gn_from(u0: np.ndarray, r0: np.ndarray, c0: float) -> Tuple[np.ndarray, float]:
        nonlocal fd_lin, fd_coords_total, fd_coords_zero, fd_grad_zero, saddle_adoptions
        u_cur = np.clip(u0.copy(), lo, hi)
        r_cur = r0.copy()
        c_cur = float(c0)
        lam: Optional[float] = None
        lam_min, lam_max = 1e-10, 1e6
        H_gn = g_gn = eigvals = eigvecs = None
        need_lin = True
        accepted_iters = 0
        retries = 0
        st_c, st_u, st_r = math.inf, None, None

        while accepted_iters < max_iters:
            if need_lin:
                U_st, denoms = build_fd(u_cur, fd_step)
                R_st, C_st = eval_batch(U_st)
                J_T = (R_st[1::2] - R_st[0::2]) / denoms[:, None]  # [dim, D]
                col_norms = np.linalg.norm(J_T, axis=-1)
                fd_coords_total += dim
                fd_coords_zero += int(np.sum(col_norms < 1e-6))
                fd_lin += 1

                st_idx = int(np.argmin(C_st))
                st_c, st_u, st_r = float(C_st[st_idx]), U_st[st_idx], R_st[st_idx]

                H_t = 0.5 * ((J_T @ J_T.T) + (J_T @ J_T.T).T)
                g_t = J_T @ r_cur
                if not (np.all(np.isfinite(H_t)) and np.all(np.isfinite(g_t))) or float(np.linalg.norm(g_t)) <= 1e-8:
                    fd_grad_zero += 1
                    if saddle_guard and st_c < c_cur:
                        u_cur, r_cur, c_cur = st_u.copy(), st_r.copy(), st_c
                        alphas_all.append(0.0)
                        saddle_adoptions += 1
                        accepted_iters += 1
                        need_lin, retries = True, 0
                        continue
                    break
                H_gn, g_gn = H_t, g_t
                ev, evec = np.linalg.eigh(H_gn)
                eigvals, eigvecs = np.maximum(ev, 0.0), evec
                e_max = max(float(eigvals[-1]), 1e-12)
                e_mean = max(float(eigvals.mean()), 1e-12)
                lam_min, lam_max = max(1e-8 * e_max, 1e-10), max(1e6 * e_max, 1e6)
                lam = min(max(1e-2 * e_mean if lam is None else lam, lam_min), lam_max)
                need_lin, retries = False, 0

            cand_u: List[np.ndarray] = []
            cand_meta: List[Tuple[float, float]] = []

            def add_c(ut: np.ndarray, m: float, a: float) -> None:
                if float(np.linalg.norm(ut - u_cur)) < 1e-4:
                    return
                if any(float(np.linalg.norm(ut - p)) < 1e-4 for p in cand_u):
                    return
                cand_u.append(ut)
                cand_meta.append((m, a))

            d_base = sc_mod.solve_box_lm(H_gn, g_gn, u_cur, lam, lo, hi, eigvals, eigvecs)
            for a in step_alphas:
                add_c(np.clip(u_cur + float(a) * d_base, lo, hi), 1.0, float(a))
            for m in damping_mults:
                if abs(float(m) - 1.0) < 1e-12:
                    continue
                lam_t = min(max(lam * float(m), lam_min), lam_max)
                dt = sc_mod.solve_box_lm(H_gn, g_gn, u_cur, lam_t, lo, hi, eigvals, eigvecs)
                add_c(np.clip(u_cur + dt, lo, hi), float(m), 1.0)

            if not cand_u:
                if saddle_guard and st_u is not None and st_r is not None and st_c < c_cur:
                    u_cur, r_cur, c_cur = st_u.copy(), st_r.copy(), st_c
                    alphas_all.append(0.0)
                    saddle_adoptions += 1
                    accepted_iters += 1
                    need_lin, retries = True, 0
                    continue
                break

            U_cand = np.stack(cand_u, axis=0)
            R_cand, C_cand = eval_batch(U_cand)
            bi = int(np.argmin(C_cand))
            bc = float(C_cand[bi])
            if bc < c_cur:
                u_cur, r_cur, c_cur = U_cand[bi].copy(), R_cand[bi].copy(), bc
                mb, ab = cand_meta[bi]
                alphas_all.append(ab)
                accepted_iters += 1
                lam = min(max(lam * (0.5 if ab > 1.0 else (2.0 if ab < 1.0 else mb)), lam_min), lam_max)
                need_lin, retries = True, 0
            else:
                retries += 1
                if retries > 1 or lam >= lam_max * 0.5:
                    if saddle_guard and st_u is not None and st_r is not None and st_c < c_cur:
                        u_cur, r_cur, c_cur = st_u.copy(), st_r.copy(), st_c
                        alphas_all.append(0.0)
                        saddle_adoptions += 1
                        accepted_iters += 1
                        need_lin, retries = True, 0
                        continue
                    break
                lam = min(lam * 32.0, lam_max)

        return u_cur, c_cur

    rng = np.random.default_rng(seed)
    u_zero = np.clip(np.zeros(dim, dtype=np.float64), lo, hi)
    if proposal_n > 0:
        rand_u = np.clip(rng.standard_normal((proposal_n, dim)), lo, hi)
        U_prop = np.concatenate([u_zero[None, :], rand_u], axis=0)
        R_prop, C_prop = eval_batch(U_prop)
        c_init = float(C_prop[0])
        order = np.argsort(C_prop)
        pool = order[: min(8, len(order))].tolist()
        chosen = [pool[0]]
        while len(chosen) < top_m and len(pool) > len(chosen):
            rem = [idx for idx in pool if idx not in chosen]
            chosen.append(max(rem, key=lambda idx: min(float(np.linalg.norm(U_prop[idx] - U_prop[c])) for c in chosen)))
        best_u = U_prop[chosen[0]].copy()
        best_c = float(C_prop[chosen[0]])
        for idx in chosen:
            ur, cr = gn_from(U_prop[idx], R_prop[idx], float(C_prop[idx]))
            if cr < best_c:
                best_u, best_c = ur, cr
    else:
        R0, C0 = eval_batch(u_zero[None, :])
        c_init = float(C0[0])
        best_u, best_c = gn_from(u_zero, R0[0], c_init)

    return best_u, {
        "rollouts": rollouts,
        "c_pred_init": c_init,
        "c_pred_final": best_c,
        "fd_lin": fd_lin,
        "fd_zero_coord_frac": float(fd_coords_zero / max(fd_coords_total, 1)),
        "fd_zero_grad_frac": float(fd_grad_zero / max(fd_lin, 1)),
        "saddle_adoptions": saddle_adoptions,
        "alphas": alphas_all,
    }


def solve_coarse_only(
    eval_residuals_fn: Callable[[np.ndarray], np.ndarray],
    dim: int,
    lo: np.ndarray,
    hi: np.ndarray,
    proposal_n: int = 16,
    seed: int = 0,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Exact same proposal set as coarse16_ray_gn, with ZERO local refinement."""
    rng = np.random.default_rng(seed)
    u_zero = np.clip(np.zeros(dim, dtype=np.float64), lo, hi)
    rand_u = np.clip(rng.standard_normal((proposal_n, dim)), lo, hi)
    U_prop = np.concatenate([u_zero[None, :], rand_u], axis=0)
    R_prop = np.asarray(eval_residuals_fn(U_prop), dtype=np.float64)
    C_prop = np.sum(R_prop * R_prop, axis=-1)
    bi = int(np.argmin(C_prop))
    return U_prop[bi].copy(), {
        "rollouts": int(U_prop.shape[0]),
        "c_pred_init": float(C_prop[0]),
        "c_pred_final": float(C_prop[bi]),
        "fd_lin": 0,
        "fd_zero_coord_frac": 0.0,
        "fd_zero_grad_frac": 0.0,
        "saddle_adoptions": 0,
    }


# ── Physical Metrics & Paired Statistical Summaries ────────────────────────────────────────────────────


def eval_physical_openloop(
    env: Any,
    t_item: Dict[str, Any],
    ep_seed: int,
    acts_norm_5x10: np.ndarray,
    a_mean: np.ndarray,
    a_std: np.ndarray,
) -> Dict[str, Any]:
    unw = env.unwrapped
    env.reset(seed=ep_seed)
    unw._set_state(t_item["init_state"])
    unw._set_goal_state(t_item["goal_state"])
    acts_raw = (acts_norm_5x10.reshape(25, 2) * a_std + a_mean).astype(np.float32)

    # Also track early termination for exact swm parity, AND terminal 25-step state
    term_f = False
    state_at_term = None
    for a in acts_raw:
        _, _, tm, _, _ = env.step(a)
        if bool(tm) and not term_f:
            term_f = True
            state_at_term = np.asarray(unw._get_obs(), dtype=np.float64).copy()
    cs_end = np.asarray(unw._get_obs(), dtype=np.float64)
    img_end = unw.render()

    # Exact swm eval_state (evaluated at termination if triggered, matching prelim_palm_mac_exp_a2)
    cs_swm = state_at_term if state_at_term is not None else cs_end
    ok_swm, state_d_7d = unw.eval_state(t_item["goal_state"], cs_swm)

    # Primary PushT block manipulation metrics (evaluated at exact terminal 25-step state AND at term)
    g = np.asarray(t_item["goal_state"], dtype=np.float64)
    d_blk_xy = float(np.linalg.norm(g[2:4] - cs_swm[2:4]))
    d_agent_xy = float(np.linalg.norm(g[:2] - cs_swm[:2]))
    d_pos4 = float(np.linalg.norm(g[:4] - cs_swm[:4]))
    ang_rad = abs(float(g[4] - cs_swm[4]))
    ang_rad = float(min(ang_rad, 2.0 * math.pi - ang_rad))
    ang_deg = float(math.degrees(ang_rad))
    blk_succ = bool((d_blk_xy < 20.0) and (ang_rad < math.pi / 9.0))
    d_blk_comp = float(math.sqrt((d_blk_xy / 20.0) ** 2 + (ang_rad / (math.pi / 9.0)) ** 2))

    # Also check whether the block actually moved during the rollout (contact detection!)
    blk_disp = float(np.linalg.norm(cs_end[2:4] - np.asarray(t_item["init_state"], dtype=np.float64)[2:4]))
    return {
        "blk_succ": blk_succ,
        "swm_succ": bool(term_f or ok_swm),
        "d_blk_xy": d_blk_xy,
        "d_blk_ang_deg": ang_deg,
        "d_blk_comp": d_blk_comp,
        "d_pos4": d_pos4,
        "d_agent_xy": d_agent_xy,
        "d_state_7d": float(state_d_7d),
        "blk_moved": bool(blk_disp > 1.0),
        "blk_disp": blk_disp,
        "img_end": img_end,
    }


def phys_residual_full(states: np.ndarray, goal_state: np.ndarray) -> np.ndarray:
    """6D physical residual aligned with PushT eval_state thresholds (20px pos, pi/9 rad angle)."""
    g = np.asarray(goal_state, dtype=np.float64)
    r = np.empty((states.shape[0], 6), dtype=np.float64)
    r[:, :4] = (states[:, :4] - g[:4]) / 20.0
    r[:, 4] = (np.cos(states[:, 4]) - math.cos(g[4])) / 0.35
    r[:, 5] = (np.sin(states[:, 4]) - math.sin(g[4])) / 0.35
    return r


def phys_residual_block_only(states: np.ndarray, goal_state: np.ndarray) -> np.ndarray:
    """4D block-only physical residual (zero agent shaping -> exposes exact non-contact plateau!)."""
    g = np.asarray(goal_state, dtype=np.float64)
    r = np.empty((states.shape[0], 4), dtype=np.float64)
    r[:, :2] = (states[:, 2:4] - g[2:4]) / 20.0
    r[:, 2] = (np.cos(states[:, 4]) - math.cos(g[4])) / 0.35
    r[:, 3] = (np.sin(states[:, 4]) - math.sin(g[4])) / 0.35
    return r


# ── Fidelity Probe Diagnostics (RMS, Global Ranking, Local Cosine, Local Reversal Rate, Jacobian) ─────


def measure_model_fidelity_on_banks(
    eval_pred_z: Callable[[np.ndarray], np.ndarray],
    U_cal: np.ndarray,         # [M, dim]
    Z_ora_cal: np.ndarray,     # [M, D]
    z0: np.ndarray,            # [D]
    zg: np.ndarray,            # [D]
    U_loc_a: np.ndarray,       # [L, dim]
    U_loc_b: np.ndarray,       # [L, dim]
    Z_ora_a: np.ndarray,       # [L, D]
    Z_ora_b: np.ndarray,       # [L, D]
    d_blk_a: np.ndarray,       # [L]
    d_blk_b: np.ndarray,       # [L]
    U_fd_pts: np.ndarray,      # [2*dim, dim] central FD around anchor
    fd_denoms: np.ndarray,     # [dim]
    J_ora_T: np.ndarray,       # [dim, D]
) -> Dict[str, float]:
    """Compute matched-bank value RMS, global ranking, local action-response cosine, reversal rate, & Jacobian ratio."""
    # 1. Global calibration bank (value RMS + global ranking)
    Z_pred = eval_pred_z(U_cal)
    delta_ref = float(np.sqrt(np.mean(np.sum((Z_ora_cal - z0[None, :]) ** 2, axis=-1))))
    err_rms = float(np.sqrt(np.mean(np.sum((Z_pred - Z_ora_cal) ** 2, axis=-1))))
    sigma_hat = err_rms / max(delta_ref, 1e-12)

    J_ora = np.sum((Z_ora_cal - zg[None, :]) ** 2, axis=-1)
    J_pred = np.sum((Z_pred - zg[None, :]) ** 2, axis=-1)
    rho_g = float(spearmanr(J_pred, J_ora).statistic) if (np.std(J_pred) > 1e-12 and np.std(J_ora) > 1e-12) else 0.0
    tau_g = float(kendalltau(J_pred, J_ora).statistic) if (np.std(J_pred) > 1e-12 and np.std(J_ora) > 1e-12) else 0.0

    # 2. Local action-response bank (cosine + local reversal rate!)
    Z_pa = eval_pred_z(U_loc_a)
    Z_pb = eval_pred_z(U_loc_b)
    dz_ora = Z_ora_b - Z_ora_a
    dz_pred = Z_pb - Z_pa
    no = np.linalg.norm(dz_ora, axis=-1)
    np_ = np.linalg.norm(dz_pred, axis=-1)
    valid = (no > 1e-8) & (np_ > 1e-8)
    if np.any(valid):
        cos_vals = np.sum(dz_ora[valid] * dz_pred[valid], axis=-1) / (no[valid] * np_[valid])
        local_cos_mean = float(np.mean(cos_vals))
        local_cos_med = float(np.median(cos_vals))
    else:
        local_cos_mean = 0.0
        local_cos_med = 0.0

    # Orient every pair so predicted cost strictly decreases: pred(b) < pred(a)
    j_pa = np.sum((Z_pa - zg[None, :]) ** 2, axis=-1)
    j_pb = np.sum((Z_pb - zg[None, :]) ** 2, axis=-1)
    j_oa = np.sum((Z_ora_a - zg[None, :]) ** 2, axis=-1)
    j_ob = np.sum((Z_ora_b - zg[None, :]) ** 2, axis=-1)

    d_jp = j_pb - j_pa
    d_jo = j_ob - j_oa
    d_db = d_blk_b - d_blk_a
    nz = np.abs(d_jp) > 1e-12
    if np.any(nz):
        sign_p = np.sign(d_jp[nz])
        # If sign_p < 0, b is predicted better; improvement iff sign_p * delta > 0, reversal iff < 0
        s_enc = sign_p * d_jo[nz]
        s_phys = sign_p * d_db[nz]
        rev_enc = float(np.mean(s_enc < -1e-12))
        tie_enc = float(np.mean(np.abs(d_jo[nz]) <= 1e-12))
        imp_enc = float(np.mean(s_enc > 1e-12))
        rev_phys = float(np.mean(s_phys < -1e-9))
        tie_phys = float(np.mean(np.abs(d_db[nz]) <= 1e-9))
        imp_phys = float(np.mean(s_phys > 1e-9))
    else:
        rev_enc = 0.5
        tie_enc = 0.0
        imp_enc = 0.5
        rev_phys = 0.5
        tie_phys = 0.0
        imp_phys = 0.5

    # 3. Local Jacobian error ratio & Jacobian Frobenius cosine
    Z_fd = eval_pred_z(U_fd_pts)
    J_pred_T = (Z_fd[1::2] - Z_fd[0::2]) / fd_denoms[:, None]
    J_err_T = J_pred_T - J_ora_T
    norm_ora = float(np.linalg.norm(J_ora_T))
    norm_pred = float(np.linalg.norm(J_pred_T))
    jac_err_ratio = float(np.linalg.norm(J_err_T) / max(norm_ora, 1e-12))
    jac_cos = float(np.sum(J_pred_T * J_ora_T) / max(norm_ora * norm_pred, 1e-12))

    return {
        "sigma_hat": sigma_hat,
        "delta_ref": delta_ref,
        "global_spearman": rho_g,
        "global_kendall": tau_g,
        "local_action_cos_mean": local_cos_mean,
        "local_action_cos_med": local_cos_med,
        "local_rev_enc": rev_enc,
        "local_enc_tie_frac": tie_enc,
        "local_enc_imp_frac": imp_enc,
        "local_rev_phys": rev_phys,
        "local_phys_tie_frac": tie_phys,
        "local_phys_imp_frac": imp_phys,
        "jac_err_ratio": jac_err_ratio,
        "jac_cos": jac_cos,
    }


# ── Aggregation & Paired Statistics ────────────────────────────────────────────────────────────────────


def wilson_ci_pct(k: int, n: int, z: float = 1.959963984540054) -> Tuple[float, float]:
    if n <= 0:
        return 0.0, 0.0
    p = k / n
    den = 1.0 + z * z / n
    cen = (p + z * z / (2.0 * n)) / den
    rad = z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n) / den
    return round(100.0 * max(0.0, cen - rad), 2), round(100.0 * min(1.0, cen + rad), 2)


def paired_bootstrap_ci(
    a: Sequence[float],
    b: Sequence[float],
    n_boot: int = 2000,
    seed: int = 0,
) -> Dict[str, float]:
    """Paired difference (a - b) mean, median, 95% bootstrap CI, and Wilcoxon p-value."""
    diff = np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    n = len(diff)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    means = diff[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    if np.all(np.abs(diff) < 1e-12):
        p_val = 1.0
    else:
        try:
            p_val = float(wilcoxon(diff).pvalue)
        except Exception:
            p_val = 1.0
    return {
        "diff_mean": round(float(np.mean(diff)), 3),
        "diff_median": round(float(np.median(diff)), 3),
        "ci95_lo": round(float(lo), 3),
        "ci95_hi": round(float(hi), 3),
        "wilcoxon_p": round(p_val, 5),
    }


def summarize_planner_runs(
    ep_rows: List[Dict[str, Any]],
    active_mask: Optional[Sequence[bool]] = None,
) -> Dict[str, Any]:
    n = len(ep_rows)
    blk_s = [bool(r["blk_succ"]) for r in ep_rows]
    swm_s = [bool(r["swm_succ"]) for r in ep_rows]
    d_blk = [float(r["d_blk_xy"]) for r in ep_rows]
    d_ang = [float(r["d_blk_ang_deg"]) for r in ep_rows]
    d_comp = [float(r["d_blk_comp"]) for r in ep_rows]
    d_pos4 = [float(r["d_pos4"]) for r in ep_rows]
    rolls = [int(r["rollouts"]) for r in ep_rows]
    sim_ms = [float(r["sim_ms"]) for r in ep_rows]
    enc_ms = [float(r["enc_ms"]) for r in ep_rows]
    pred_ms = [float(r["pred_ms"]) for r in ep_rows]
    opt_ms = [float(r["opt_ms"]) for r in ep_rows]
    tot_ms = [float(r["total_ms"]) for r in ep_rows]
    zero_fd_c = [float(r["fd_zero_coord_frac"]) for r in ep_rows]
    zero_fd_g = [float(r["fd_zero_grad_frac"]) for r in ep_rows]
    moved = [bool(r["blk_moved"]) for r in ep_rows]
    c_pred_fin = [float(r["c_pred_final"]) for r in ep_rows]
    c_ora_fin = [float(r["c_oracle_enc_final"]) for r in ep_rows if r.get("c_oracle_enc_final") is not None]

    k_blk = int(sum(blk_s))
    k_swm = int(sum(swm_s))
    out: Dict[str, Any] = {
        "n_eps": n,
        "blk_succ_pct": round(100.0 * k_blk / max(n, 1), 2),
        "blk_succ_k": k_blk,
        "blk_succ_ci95": list(wilson_ci_pct(k_blk, n)),
        "swm_succ_pct": round(100.0 * k_swm / max(n, 1), 2),
        "swm_succ_k": k_swm,
        "swm_succ_ci95": list(wilson_ci_pct(k_swm, n)),
        "d_blk_xy_mean": round(float(np.mean(d_blk)), 2),
        "d_blk_xy_median": round(float(np.median(d_blk)), 2),
        "d_blk_xy_iqr": [round(float(np.percentile(d_blk, 25)), 2), round(float(np.percentile(d_blk, 75)), 2)],
        "d_blk_ang_deg_mean": round(float(np.mean(d_ang)), 2),
        "d_blk_ang_deg_median": round(float(np.median(d_ang)), 2),
        "d_blk_comp_mean": round(float(np.mean(d_comp)), 3),
        "d_blk_comp_median": round(float(np.median(d_comp)), 3),
        "d_pos4_mean": round(float(np.mean(d_pos4)), 2),
        "d_pos4_median": round(float(np.median(d_pos4)), 2),
        "blk_moved_pct": round(100.0 * float(np.mean(moved)), 1),
        "rollouts_mean": round(float(np.mean(rolls)), 1),
        "total_ms_mean": round(float(np.mean(tot_ms)), 1),
        "sim_ms_mean": round(float(np.mean(sim_ms)), 1),
        "enc_ms_mean": round(float(np.mean(enc_ms)), 1),
        "pred_ms_mean": round(float(np.mean(pred_ms)), 1),
        "opt_ms_mean": round(float(np.mean(opt_ms)), 1),
        "fd_zero_coord_pct": round(100.0 * float(np.mean(zero_fd_c)), 2),
        "fd_zero_grad_pct": round(100.0 * float(np.mean(zero_fd_g)), 2),
        "c_pred_final_mean": round(float(np.mean(c_pred_fin)), 4),
        "c_oracle_enc_step25_mean": round(float(np.mean(c_ora_fin)), 4) if c_ora_fin else None,
        "per_ep_blk_succ": blk_s,
        "per_ep_swm_succ": swm_s,
        "per_ep_d_blk_xy": [round(x, 2) for x in d_blk],
        "per_ep_d_blk_ang_deg": [round(x, 2) for x in d_ang],
        "per_ep_d_blk_comp": [round(x, 3) for x in d_comp],
        "per_ep_d_pos4": [round(x, 2) for x in d_pos4],
        "per_ep_rollouts": rolls,
    }
    if active_mask is not None and len(active_mask) == n:
        act_idx = [j for j, flag in enumerate(active_mask) if flag]
        stat_idx = [j for j, flag in enumerate(active_mask) if not flag]
        if act_idx:
            ka_b = sum(blk_s[j] for j in act_idx)
            ka_s = sum(swm_s[j] for j in act_idx)
            out["active_block_stratum"] = {
                "n": len(act_idx),
                "blk_succ_pct": round(100.0 * ka_b / len(act_idx), 2),
                "blk_succ_ci95": list(wilson_ci_pct(ka_b, len(act_idx))),
                "swm_succ_pct": round(100.0 * ka_s / len(act_idx), 2),
                "d_blk_xy_mean": round(float(np.mean([d_blk[j] for j in act_idx])), 2),
                "d_blk_xy_median": round(float(np.median([d_blk[j] for j in act_idx])), 2),
                "d_blk_ang_deg_mean": round(float(np.mean([d_ang[j] for j in act_idx])), 2),
                "d_pos4_mean": round(float(np.mean([d_pos4[j] for j in act_idx])), 2),
                "blk_moved_pct": round(100.0 * float(np.mean([moved[j] for j in act_idx])), 1),
            }
        if stat_idx:
            ks_b = sum(blk_s[j] for j in stat_idx)
            ks_s = sum(swm_s[j] for j in stat_idx)
            out["stationary_block_stratum"] = {
                "n": len(stat_idx),
                "blk_succ_pct": round(100.0 * ks_b / len(stat_idx), 2),
                "swm_succ_pct": round(100.0 * ks_s / len(stat_idx), 2),
                "d_blk_xy_mean": round(float(np.mean([d_blk[j] for j in stat_idx])), 2),
                "d_pos4_mean": round(float(np.mean([d_pos4[j] for j in stat_idx])), 2),
            }
    return out


def atomic_write_json(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2))
    os.replace(tmp, path)


def summarize_fidelity_rows(rows: List[Dict[str, float]]) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    if not rows:
        return out
    for k in rows[0].keys():
        vals = [float(r[k]) for r in rows if math.isfinite(float(r[k]))]
        if not vals:
            continue
        out[f"{k}_mean"] = round(float(np.mean(vals)), 4)
        out[f"{k}_median"] = round(float(np.median(vals)), 4)
        out[f"{k}_iqr"] = [round(float(np.percentile(vals, 25)), 4), round(float(np.percentile(vals, 75)), 4)]
    out["per_ep"] = [{k: round(float(v), 4) for k, v in r.items()} for r in rows]
    return out


# ── Core Condition Evaluator ───────────────────────────────────────────────────────────────────────────


def run_condition_over_episodes(
    cond_name: str,
    tasks: List[Dict[str, Any]],
    ep_seeds: List[int],
    ep_cache: List[Dict[str, Any]],
    subspace: str,
    dim: int,
    lo: np.ndarray,
    hi: np.ndarray,
    sim_pool: ParallelPushTSim,
    eval_env: Any,
    fast_enc: FastEncoder,
    model_learned: Optional[nn.Module],
    a_mean: np.ndarray,
    a_std: np.ndarray,
    sc_mod: Any,
    isp_mod: Any,
    device: torch.device,
    *,
    mode: str,  # "phys_full", "phys_block", "fourier", "interp", "learned_only"
    sigma: float = 0.0,
    freq_omega: float = 0.0,
    interp_t: float = 0.0,
    planners: Sequence[str] = ("gn_1x", "ray_gn", "coarse16_only", "coarse16_ray_gn", "cem_matched", "cem_high"),
    cem_matched_samples: int = 32,
    cem_matched_steps: int = 6,
    cem_high_samples: int = 128,
    cem_high_steps: int = 8,
    fd_step: float = 0.12,
    field_seed_offset: int = 0,
    measure_fidelity: bool = True,
    active_mask: Optional[Sequence[bool]] = None,
) -> Dict[str, Any]:
    """Evaluate all planners + fidelity probes for one condition across all episodes."""
    t_cond_start = time.perf_counter()
    H, fs, raw_d = 5, 5, 2
    planner_ep_rows: Dict[str, List[Dict[str, Any]]] = {p: [] for p in planners}
    fidelity_rows: List[Dict[str, float]] = []

    for i, t_item in enumerate(tasks):
        ep_seed = ep_seeds[i]
        ec = ep_cache[i]
        z0_np = ec["z0_np"]
        zg_np = ec["zg_np"]
        z0_t = ec["z0_t"]

        bias_field: Optional[FourierBiasField] = None
        if mode == "fourier" and sigma > 0.0:
            bias_field = build_fourier_bias_field(
                dim=dim,
                latent_dim=len(z0_np),
                freq_omega=freq_omega,
                U_norm=ec["U_norm"],
                delta_ref_norm=ec["delta_ref_norm"],
                seed=900000 + field_seed_offset * 10000 + i * 31 + int(round(freq_omega * 100)),
                n_features=128,
            )

        # Build timing-instrumented forward predictor Z(U) and residual R(U)
        timers = {"sim_s": 0.0, "enc_s": 0.0, "pred_s": 0.0}

        def eval_pred_z(U_np: np.ndarray) -> np.ndarray:
            U_np = np.asarray(U_np, dtype=np.float64)
            if U_np.ndim == 1:
                U_np = U_np[None, :]
            A = sc_mod.expand_subspace_np(U_np, H, fs, raw_d, subspace)  # [S, 5, 10]
            if mode == "learned_only":
                fast_enc.sync()
                tp0 = time.perf_counter()
                A_t = torch.from_numpy(A.astype(np.float32)).to(device)
                z_p = isp_mod.fast_rollout_from_emb(model_learned, z0_t, A_t)[:, -1, :].cpu().numpy().astype(np.float64)
                fast_enc.sync()
                timers["pred_s"] += time.perf_counter() - tp0
                return z_p

            # Need simulator + encoder
            ts0 = time.perf_counter()
            _, imgs = sim_pool.rollout_batch(
                ep_seed, t_item["init_state"], t_item["goal_state"], A, need_img=True, a_mean=a_mean, a_std=a_std
            )
            timers["sim_s"] += time.perf_counter() - ts0

            fast_enc.sync()
            te0 = time.perf_counter()
            z_ora = fast_enc.encode_np(imgs)
            fast_enc.sync()
            timers["enc_s"] += time.perf_counter() - te0

            if mode == "fourier":
                if bias_field is not None and sigma > 0.0:
                    return z_ora + sigma * bias_field(U_np)
                return z_ora
            elif mode == "interp":
                if interp_t <= 0.0:
                    return z_ora
                fast_enc.sync()
                tp0 = time.perf_counter()
                A_t = torch.from_numpy(A.astype(np.float32)).to(device)
                z_lrn = isp_mod.fast_rollout_from_emb(model_learned, z0_t, A_t)[:, -1, :].cpu().numpy().astype(np.float64)
                fast_enc.sync()
                timers["pred_s"] += time.perf_counter() - tp0
                return (1.0 - interp_t) * z_ora + interp_t * z_lrn
            raise ValueError(f"eval_pred_z called for mode={mode}")

        def eval_residuals(U_np: np.ndarray) -> np.ndarray:
            U_np = np.asarray(U_np, dtype=np.float64)
            if U_np.ndim == 1:
                U_np = U_np[None, :]
            if mode in ("phys_full", "phys_block"):
                A = sc_mod.expand_subspace_np(U_np, H, fs, raw_d, subspace)
                ts0 = time.perf_counter()
                states, _ = sim_pool.rollout_batch(
                    ep_seed, t_item["init_state"], t_item["goal_state"], A, need_img=False, a_mean=a_mean, a_std=a_std
                )
                timers["sim_s"] += time.perf_counter() - ts0
                return phys_residual_full(states, t_item["goal_state"]) if mode == "phys_full" else phys_residual_block_only(states, t_item["goal_state"])
            return eval_pred_z(U_np) - zg_np[None, :]

        # Measure fidelity diagnostics on shared episode banks (for all latent conditions!)
        if measure_fidelity and mode not in ("phys_full", "phys_block"):
            # Fast path for fourier/interp using cached oracle bank embeddings (zero extra sim!)
            def eval_pred_z_bank(U_np: np.ndarray, Z_ora_cached: np.ndarray) -> np.ndarray:
                if mode == "fourier":
                    return Z_ora_cached + (sigma * bias_field(U_np) if (bias_field is not None and sigma > 0.0) else 0.0)
                if mode == "interp" and interp_t <= 0.0:
                    return Z_ora_cached
                A = sc_mod.expand_subspace_np(U_np, H, fs, raw_d, subspace)
                A_t = torch.from_numpy(A.astype(np.float32)).to(device)
                z_lrn = isp_mod.fast_rollout_from_emb(model_learned, z0_t, A_t)[:, -1, :].cpu().numpy().astype(np.float64)
                if mode == "learned_only":
                    return z_lrn
                return (1.0 - interp_t) * Z_ora_cached + interp_t * z_lrn

            # Wrap bank lookup so measure_model_fidelity_on_banks uses zero redundant physics!
            bank_map = {
                ec["U_cal"].tobytes(): ec["Z_ora_cal"],
                ec["U_loc_a"].tobytes(): ec["Z_ora_a"],
                ec["U_loc_b"].tobytes(): ec["Z_ora_b"],
                ec["U_fd_pts"].tobytes(): ec["Z_ora_fd"],
            }

            def eval_z_cached(U_q: np.ndarray) -> np.ndarray:
                return eval_pred_z_bank(U_q, bank_map[U_q.tobytes()])

            fid = measure_model_fidelity_on_banks(
                eval_pred_z=eval_z_cached,
                U_cal=ec["U_cal"],
                Z_ora_cal=ec["Z_ora_cal"],
                z0=z0_np,
                zg=zg_np,
                U_loc_a=ec["U_loc_a"],
                U_loc_b=ec["U_loc_b"],
                Z_ora_a=ec["Z_ora_a"],
                Z_ora_b=ec["Z_ora_b"],
                d_blk_a=ec["d_blk_a"],
                d_blk_b=ec["d_blk_b"],
                U_fd_pts=ec["U_fd_pts"],
                fd_denoms=ec["fd_denoms"],
                J_ora_T=ec["J_ora_T"],
            )
            fidelity_rows.append(fid)

        # Run each planner identically from deterministic per-episode seed
        for pname in planners:
            timers["sim_s"] = timers["enc_s"] = timers["pred_s"] = 0.0
            cseed = ep_seed * 100 + 7
            t0 = time.perf_counter()
            if pname == "gn_1x":
                bu, info = solve_instrumented_gn(
                    eval_residuals, dim, lo, hi, sc_mod,
                    max_iters=6, fd_step=fd_step, step_alphas=(1.0,),
                    damping_mults=(0.25, 1.0, 4.0), proposal_n=0, top_m=1, seed=cseed,
                )
            elif pname == "ray_gn":
                bu, info = solve_instrumented_gn(
                    eval_residuals, dim, lo, hi, sc_mod,
                    max_iters=6, fd_step=fd_step, step_alphas=(0.25, 1.0, 2.0, 4.0, 8.0, 16.0),
                    damping_mults=(0.25, 1.0, 4.0), proposal_n=0, top_m=1, seed=cseed,
                )
            elif pname == "coarse16_only":
                bu, info = solve_coarse_only(eval_residuals, dim, lo, hi, proposal_n=16, seed=cseed)
            elif pname == "coarse16_ray_gn":
                bu, info = solve_instrumented_gn(
                    eval_residuals, dim, lo, hi, sc_mod,
                    max_iters=6, fd_step=fd_step, step_alphas=(0.25, 1.0, 2.0, 4.0, 8.0, 16.0),
                    damping_mults=(0.25, 1.0, 4.0), proposal_n=16, top_m=1, seed=cseed,
                )
            elif pname == "cem_matched":
                bu, cinfo = sc_mod.solve_cem_or_icem(
                    lambda U: np.sum(eval_residuals(U) ** 2, axis=-1),
                    dim=dim,
                    num_samples=cem_matched_samples,
                    opt_steps=cem_matched_steps,
                    topk=max(4, cem_matched_samples // 5),
                    var_scale=1.0,
                    bound_lo=lo,
                    bound_hi=hi,
                    seed=cseed,
                )
                info = {
                    "rollouts": int(cinfo["rollouts"]),
                    "c_pred_init": float("nan"),
                    "c_pred_final": float(cinfo["C_pred"]),
                    "fd_lin": 0,
                    "fd_zero_coord_frac": 0.0,
                    "fd_zero_grad_frac": 0.0,
                    "saddle_adoptions": 0,
                }
            elif pname == "cem_high":
                bu, cinfo = sc_mod.solve_cem_or_icem(
                    lambda U: np.sum(eval_residuals(U) ** 2, axis=-1),
                    dim=dim,
                    num_samples=cem_high_samples,
                    opt_steps=cem_high_steps,
                    topk=16,
                    var_scale=1.0,
                    bound_lo=lo,
                    bound_hi=hi,
                    seed=cseed,
                )
                info = {
                    "rollouts": int(cinfo["rollouts"]),
                    "c_pred_init": float("nan"),
                    "c_pred_final": float(cinfo["C_pred"]),
                    "fd_lin": 0,
                    "fd_zero_coord_frac": 0.0,
                    "fd_zero_grad_frac": 0.0,
                    "saddle_adoptions": 0,
                }
            else:
                raise ValueError(f"Unknown planner {pname}")

            tot_s = time.perf_counter() - t0
            opt_s = max(0.0, tot_s - timers["sim_s"] - timers["enc_s"] - timers["pred_s"])

            best_a = sc_mod.expand_subspace_np(bu, H, fs, raw_d, subspace)[0]  # [5, 10]
            phys = eval_physical_openloop(eval_env, t_item, ep_seed, best_a, a_mean, a_std)
            # True oracle-encoded latent cost at executed terminal RGB frame
            z_end = fast_enc.encode_np(phys["img_end"][None, ...])[0]
            c_ora_end = float(np.sum((z_end - zg_np) ** 2))

            row = {
                "ep_idx": int(t_item["ep_idx"]),
                "orig_ep_id": int(t_item["orig_ep_id"]),
                "blk_succ": phys["blk_succ"],
                "swm_succ": phys["swm_succ"],
                "d_blk_xy": phys["d_blk_xy"],
                "d_blk_ang_deg": phys["d_blk_ang_deg"],
                "d_blk_comp": phys["d_blk_comp"],
                "d_pos4": phys["d_pos4"],
                "d_agent_xy": phys["d_agent_xy"],
                "d_state_7d": phys["d_state_7d"],
                "blk_moved": phys["blk_moved"],
                "rollouts": int(info["rollouts"]),
                "total_ms": tot_s * 1000.0,
                "sim_ms": timers["sim_s"] * 1000.0,
                "enc_ms": timers["enc_s"] * 1000.0,
                "pred_ms": timers["pred_s"] * 1000.0,
                "opt_ms": opt_s * 1000.0,
                "fd_zero_coord_frac": float(info["fd_zero_coord_frac"]),
                "fd_zero_grad_frac": float(info["fd_zero_grad_frac"]),
                "c_pred_final": float(info["c_pred_final"]),
                "c_oracle_enc_final": c_ora_end,
            }
            planner_ep_rows[pname].append(row)

    # Summarize condition & key paired search-gap contrasts
    pl_sum = {p: summarize_planner_runs(planner_ep_rows[p], active_mask=active_mask) for p in planners}
    contrasts: Dict[str, Any] = {}
    for lhs, rhs, tag, sd in [
        ("cem_high", "gn_1x", "cem_high_minus_gn_1x", 10),
        ("cem_high", "ray_gn", "cem_high_minus_ray_gn", 12),
        ("coarse16_ray_gn", "coarse16_only", "coarse16_ray_minus_coarse16_only", 14),
        ("coarse16_ray_gn", "cem_matched", "coarse16_ray_minus_cem_matched", 16),
        ("ray_gn", "gn_1x", "ray_gn_minus_gn_1x", 18),
    ]:
        if lhs in pl_sum and rhs in pl_sum:
            contrasts[f"{tag}_d_blk_xy"] = paired_bootstrap_ci(
                pl_sum[lhs]["per_ep_d_blk_xy"], pl_sum[rhs]["per_ep_d_blk_xy"], seed=sd
            )
            contrasts[f"{tag}_d_pos4"] = paired_bootstrap_ci(
                pl_sum[lhs]["per_ep_d_pos4"], pl_sum[rhs]["per_ep_d_pos4"], seed=sd + 100
            )
            contrasts[f"{tag}_blk_succ_pp"] = paired_bootstrap_ci(
                [100.0 * float(x) for x in pl_sum[lhs]["per_ep_blk_succ"]],
                [100.0 * float(x) for x in pl_sum[rhs]["per_ep_blk_succ"]],
                seed=sd + 1,
            )
            contrasts[f"{tag}_swm_succ_pp"] = paired_bootstrap_ci(
                [100.0 * float(x) for x in pl_sum[lhs]["per_ep_swm_succ"]],
                [100.0 * float(x) for x in pl_sum[rhs]["per_ep_swm_succ"]],
                seed=sd + 200,
            )

    fid_sum = summarize_fidelity_rows(fidelity_rows)
    elapsed_s = time.perf_counter() - t_cond_start
    print(
        f"[{cond_name:20s}] ({elapsed_s:5.1f}s) "
        + (
            f"sig={fid_sum.get('sigma_hat_mean', 0):.3f} rhoG={fid_sum.get('global_spearman_mean', 0):.3f} "
            f"cosL={fid_sum.get('local_action_cos_mean_mean', 0):.3f} revE={100*fid_sum.get('local_rev_enc_mean', 0):.1f}% "
            f"Jrat={fid_sum.get('jac_err_ratio_mean', 0):.2f} | "
            if fid_sum
            else "PHYSICAL_ORACLE | "
        )
        + " | ".join(
            f"{p[:7]}=swm{pl_sum[p]['swm_succ_pct']:4.1f}%/blk{pl_sum[p]['blk_succ_pct']:4.1f}%/{pl_sum[p]['d_pos4_mean']:5.1f}"
            for p in planners
        ),
        flush=True,
    )
    return {
        "name": cond_name,
        "mode": mode,
        "sigma": sigma,
        "freq_omega": freq_omega,
        "interp_t": interp_t,
        "wall_clock_s": round(elapsed_s, 2),
        "fidelity": fid_sum,
        "planners": pl_sum,
        "contrasts": contrasts,
    }


def precompute_episode_oracle_cache(
    tasks: List[Dict[str, Any]],
    ep_seeds: List[int],
    subspace: str,
    dim: int,
    lo: np.ndarray,
    hi: np.ndarray,
    sim_pool: ParallelPushTSim,
    eval_env: Any,
    fast_enc: FastEncoder,
    sc_mod: Any,
    device: torch.device,
    a_mean: Optional[np.ndarray] = None,
    a_std: Optional[np.ndarray] = None,
    fd_step: float = 0.12,
    n_norm: int = 64,
    n_cal: int = 32,
    n_loc_pairs: int = 24,
) -> List[Dict[str, Any]]:
    """Precompute oracle bank embeddings ONCE per episode for unbiased fidelity calibration."""
    H, fs, raw_d = 5, 5, 2
    unw = eval_env.unwrapped
    cache: List[Dict[str, Any]] = []
    for i, t_item in enumerate(tasks):
        ep_seed = ep_seeds[i]
        eval_env.reset(seed=ep_seed)
        unw._set_state(t_item["goal_state"])
        unw._set_goal_state(t_item["goal_state"])
        g_img = unw.render()
        eval_env.reset(seed=ep_seed)
        unw._set_state(t_item["init_state"])
        unw._set_goal_state(t_item["goal_state"])
        c_img = unw.render()

        z_pair = fast_enc.encode_np(np.stack([c_img, g_img], axis=0))
        z0_np, zg_np = z_pair[0], z_pair[1]
        z0_t = torch.from_numpy(z0_np.astype(np.float32)).to(device)

        # Independent normalization bank (separate seed from evaluation calibration bank!)
        rng_n = np.random.default_rng(700000 + i)
        U_norm = np.clip(rng_n.standard_normal((n_norm, dim)), lo, hi)
        A_norm = sc_mod.expand_subspace_np(U_norm, H, fs, raw_d, subspace)
        _, imgs_norm = sim_pool.rollout_batch(
            ep_seed, t_item["init_state"], t_item["goal_state"], A_norm, need_img=True, a_mean=a_mean, a_std=a_std
        )
        Z_norm = fast_enc.encode_np(imgs_norm)
        delta_ref_norm = float(np.sqrt(np.mean(np.sum((Z_norm - z0_np[None, :]) ** 2, axis=-1))))

        # Calibration bank (independent seed!)
        rng_c = np.random.default_rng(800000 + i)
        U_cal = np.clip(rng_c.standard_normal((n_cal, dim)), lo, hi)
        U_cal[0] = np.clip(np.zeros(dim, dtype=np.float64), lo, hi)
        A_cal = sc_mod.expand_subspace_np(U_cal, H, fs, raw_d, subspace)
        _, imgs_cal = sim_pool.rollout_batch(
            ep_seed, t_item["init_state"], t_item["goal_state"], A_cal, need_img=True, a_mean=a_mean, a_std=a_std
        )
        Z_ora_cal = fast_enc.encode_np(imgs_cal)

        # Local perturbation bank: 8 anchors × 3 perturbations at FD-scale radius ||du|| = 2*fd_step
        n_anchors = 8
        per_anchor = max(1, n_loc_pairs // n_anchors)
        U_anc = np.clip(rng_c.standard_normal((n_anchors, dim)) * 0.8, lo, hi)
        U_anc[0] = np.clip(np.zeros(dim, dtype=np.float64), lo, hi)
        loc_a_list, loc_b_list = [], []
        step_rad = 2.0 * fd_step
        for a_idx in range(n_anchors):
            for _ in range(per_anchor):
                d = rng_c.standard_normal(dim)
                d = d / max(float(np.linalg.norm(d)), 1e-12) * step_rad
                ua = U_anc[a_idx]
                ub = np.clip(ua + d, lo, hi)
                loc_a_list.append(ua)
                loc_b_list.append(ub)
        U_loc_a = np.stack(loc_a_list, axis=0)
        U_loc_b = np.stack(loc_b_list, axis=0)
        st_a, imgs_a = sim_pool.rollout_batch(
            ep_seed, t_item["init_state"], t_item["goal_state"],
            sc_mod.expand_subspace_np(U_loc_a, H, fs, raw_d, subspace), need_img=True, a_mean=a_mean, a_std=a_std,
        )
        st_b, imgs_b = sim_pool.rollout_batch(
            ep_seed, t_item["init_state"], t_item["goal_state"],
            sc_mod.expand_subspace_np(U_loc_b, H, fs, raw_d, subspace), need_img=True, a_mean=a_mean, a_std=a_std,
        )
        Z_ora_a = fast_enc.encode_np(imgs_a)
        Z_ora_b = fast_enc.encode_np(imgs_b)
        g_xy = np.asarray(t_item["goal_state"][2:4], dtype=np.float64)
        d_blk_a = np.linalg.norm(st_a[:, 2:4] - g_xy[None, :], axis=-1)
        d_blk_b = np.linalg.norm(st_b[:, 2:4] - g_xy[None, :], axis=-1)

        # Central FD points around a non-zero mid-box anchor (to measure Jacobian distortion cleanly)
        u_jac = U_anc[1]
        U_fd_pts = np.repeat(u_jac[None, :], 2 * dim, axis=0)
        fd_denoms = np.empty(dim, dtype=np.float64)
        for j in range(dim):
            s_eff = min(fd_step, 0.5 * (hi[j] - lo[j]))
            c = min(max(float(u_jac[j]), lo[j] + s_eff), hi[j] - s_eff)
            a_v, b_v = max(c - s_eff, lo[j]), min(c + s_eff, hi[j])
            U_fd_pts[2 * j, j] = a_v
            U_fd_pts[2 * j + 1, j] = b_v
            fd_denoms[j] = max(b_v - a_v, 1e-12)
        _, imgs_fd = sim_pool.rollout_batch(
            ep_seed, t_item["init_state"], t_item["goal_state"],
            sc_mod.expand_subspace_np(U_fd_pts, H, fs, raw_d, subspace), need_img=True, a_mean=a_mean, a_std=a_std,
        )
        Z_ora_fd = fast_enc.encode_np(imgs_fd)
        J_ora_T = (Z_ora_fd[1::2] - Z_ora_fd[0::2]) / fd_denoms[:, None]

        cache.append({
            "z0_np": z0_np,
            "zg_np": zg_np,
            "z0_t": z0_t,
            "U_norm": U_norm,
            "delta_ref_norm": delta_ref_norm,
            "U_cal": U_cal,
            "Z_ora_cal": Z_ora_cal,
            "U_loc_a": U_loc_a,
            "U_loc_b": U_loc_b,
            "Z_ora_a": Z_ora_a,
            "Z_ora_b": Z_ora_b,
            "d_blk_a": d_blk_a,
            "d_blk_b": d_blk_b,
            "U_fd_pts": U_fd_pts,
            "fd_denoms": fd_denoms,
            "Z_ora_fd": Z_ora_fd,
            "J_ora_T": J_ora_T,
        })
    return cache


# ── Main Entrypoint ────────────────────────────────────────────────────────────────────────────────────


def main() -> None:
    p = argparse.ArgumentParser(description="E2: PushT Local vs. Global Fidelity Phase Diagram")
    p.add_argument("--data_root", default="./data_root")
    p.add_argument("--device", default="mps")
    p.add_argument("--split", choices=["dev", "confirm", "confirm_stratified"], default="confirm_stratified")
    p.add_argument("--n_eps", type=int, default=40)
    p.add_argument("--ep_offset", type=int, default=50, help="Start offset inside pusht_lewm_val50_test100.h5 (default 50 -> test100 half)")
    p.add_argument("--subspace", choices=["block_const", "linear_ramp", "full"], default="block_const")
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--sigma_low", type=float, default=0.25)
    p.add_argument("--sigma_high", type=float, default=0.55)
    p.add_argument("--omega_smooth", type=float, default=0.70)
    p.add_argument("--omega_rough", type=float, default=16.0)
    p.add_argument("--fd_step", type=float, default=0.12)
    p.add_argument("--run_mode", choices=["calibrate_freq", "smoke", "full"], default="full")
    p.add_argument("--run_dim20_slice", action="store_true", help="Also run 20D linear_ramp sensitivity slice (n=15)")
    p.add_argument("--resume", action="store_true", help="Resume from existing out_json, skipping completed conditions")
    p.add_argument("--out_json", required=True)
    args = p.parse_args()

    t_global_start = time.perf_counter()
    data_root = Path(args.data_root)
    sys.path.insert(0, str(data_root))

    import gymnasium as gym
    import stable_worldmodel as swm  # noqa: F401
    import intact_sadl_probe as isp
    import solvers_core as sc

    device, dev_info = isp.get_device(args.device)
    reg = isp.build_checkpoint_registry(data_root)

    # Load primary frozen encoder + predictor: seed101_armB_sadl_local_idm (highest verified R2_block_xy = 0.8471!)
    model_primary, a_stats = isp.load_checkpoint(reg["lewm_sadl_4t_pusht"], device)
    ck_armB = torch.load(
        data_root / "checkpoints_exp_a2_adapt_v2/seed101_armB_sadl_local_idm.pt",
        map_location="cpu",
        weights_only=False,
    )
    model_primary.load_state_dict(
        {k: (v.float() if v.is_floating_point() else v) for k, v in ck_armB["state_dict_fp16"].items()},
        strict=True,
    )
    model_primary.eval()
    for prm in model_primary.parameters():
        prm.requires_grad_(False)
    a_mean, a_std = a_stats["mean"], a_stats["std"]
    fast_enc = FastEncoder(model_primary, device=device, batch_size=64)

    # Bounds strictly matched to the matched PushT evaluation bounds ([p025, p975])
    ds_val = isp.SlicedH5Episodes(data_root / "data/pusht_test40.h5", "pusht")
    bound_lo_2d = (ds_val.train_action_p025 - a_mean) / np.maximum(a_std, 1e-6)
    bound_hi_2d = (ds_val.train_action_p975 - a_mean) / np.maximum(a_std, 1e-6)

    # Load episode split with strict anti-leakage assertions
    if args.split == "dev":
        h5_path = data_root / "data/pusht_dev40.h5"
        ds_eval = isp.SlicedH5Episodes(h5_path, "pusht")
        ep_indices = list(range(min(args.n_eps, ds_eval.n_episodes)))
        ep_seed_base = 5000
    else:
        h5_path = data_root / "data/pusht_lewm_val50_test100.h5"
        ds_eval = isp.SlicedH5Episodes(h5_path, "pusht")
        # Verify strictly 0 overlap with held-out calibration splits
        ds_p40 = isp.SlicedH5Episodes(data_root / "data/pusht_dev40.h5", "pusht")
        forbidden_ids = set(ds_val.orig_ep_id.tolist()) | set(ds_p40.orig_ep_id.tolist())
        if args.split == "confirm":
            ep_indices = list(range(args.ep_offset, min(args.ep_offset + args.n_eps, ds_eval.n_episodes)))
        else:
            # confirm_stratified: balanced 50/50 active-block (u=0 blk_succ=False) + stationary-block from test100 half
            cand_indices = list(range(args.ep_offset, ds_eval.n_episodes))
            cand_tasks = isp.make_eval_windows(ds_eval, cand_indices, start_step=5, goal_offset=25)
            act_ids, stat_ids = [], []
            for idx_i, t_c in zip(cand_indices, cand_tasks):
                db = float(np.linalg.norm(t_c["goal_state"][2:4] - t_c["init_state"][2:4]))
                da = abs(float(t_c["goal_state"][4] - t_c["init_state"][4]))
                da = min(da, 2.0 * math.pi - da)
                if not (db < 20.0 and da < math.pi / 9.0):
                    act_ids.append(idx_i)
                else:
                    stat_ids.append(idx_i)
            n_half = args.n_eps // 2
            assert len(act_ids) >= n_half and len(stat_ids) >= (args.n_eps - n_half), (
                f"Not enough stratified eps: active={len(act_ids)}, stat={len(stat_ids)}, need={n_half}"
            )
            ep_indices = act_ids[:n_half] + stat_ids[: args.n_eps - n_half]
        chosen_orig = [int(ds_eval.orig_ep_id[idx]) for idx in ep_indices]
        assert len(set(chosen_orig)) == len(chosen_orig), "Duplicate source trajectory in confirmation split!"
        assert min(chosen_orig) > 16815, f"Train leakage detected: min orig_ep_id={min(chosen_orig)}"
        assert len(set(chosen_orig) & forbidden_ids) == 0, "Overlap with held-out calibration splits detected!"
        ep_seed_base = 6000 + args.ep_offset

    tasks = isp.make_eval_windows(ds_eval, ep_indices, start_step=5, goal_offset=25)
    ep_seeds = [ep_seed_base + i for i in range(len(tasks))]
    orig_ep_ids = [int(t["orig_ep_id"]) for t in tasks]
    active_mask = []
    for t_c in tasks:
        db = float(np.linalg.norm(t_c["goal_state"][2:4] - t_c["init_state"][2:4]))
        da = abs(float(t_c["goal_state"][4] - t_c["init_state"][4]))
        da = min(da, 2.0 * math.pi - da)
        active_mask.append(bool(not (db < 20.0 and da < math.pi / 9.0)))

    dim = sc.subspace_dim(5, 5, 2, args.subspace)
    lo = np.tile(bound_lo_2d, dim // 2)
    hi = np.tile(bound_hi_2d, dim // 2)

    print(
        f"=== E2 Start | mode={args.run_mode} split={args.split} ({h5_path.name}) n_eps={len(tasks)} "
        f"subspace={args.subspace} ({dim}D) workers={args.workers} device={dev_info['device']} ===",
        flush=True,
    )

    sim_pool = ParallelPushTSim(args.workers, a_mean, a_std)
    eval_env = gym.make("swm/PushT-v1", max_episode_steps=200, render_mode="rgb_array")

    try:
        # 1. Mandatory Determinism Audit
        rng_det = np.random.default_rng(12345)
        u_det = np.clip(rng_det.standard_normal((8, dim)), lo, hi)
        A_det = sc.expand_subspace_np(u_det, 5, 5, 2, args.subspace)
        st_1, im_1 = sim_pool.rollout_batch(ep_seeds[0], tasks[0]["init_state"], tasks[0]["goal_state"], A_det, need_img=True)
        st_2, im_2 = sim_pool.rollout_batch(ep_seeds[0], tasks[0]["init_state"], tasks[0]["goal_state"], A_det, need_img=True)
        z_1 = fast_enc.encode_np(im_1)
        z_2 = fast_enc.encode_np(im_2)
        det_audit = {
            "repeat_null_max_state_diff": float(np.max(np.abs(st_1 - st_2))),
            "repeat_null_max_img_diff": int(np.max(np.abs(im_1.astype(np.int32) - im_2.astype(np.int32)))),
            "repeat_null_max_emb_diff": float(np.max(np.abs(z_1 - z_2))),
        }
        assert det_audit["repeat_null_max_state_diff"] == 0.0, f"Sim nondeterminism: {det_audit}"
        assert det_audit["repeat_null_max_img_diff"] == 0, f"Render nondeterminism: {det_audit}"
        print(f"Determinism Audit PASSED: {det_audit}", flush=True)

        # 2. GT Expressivity Audit on exact evaluation split
        gt_blk_succs, gt_swm_succs, gt_d_blk = [], [], []
        for i, t_item in enumerate(tasks):
            gt_n = ((t_item["gt_raw_actions"] - a_mean) / np.maximum(a_std, 1e-6)).reshape(5, 10)
            u_proj = np.clip(sc.project_to_subspace_np(gt_n, 5, 5, 2, args.subspace), lo, hi)
            a_proj = sc.expand_subspace_np(u_proj, 5, 5, 2, args.subspace)[0]
            ph = eval_physical_openloop(eval_env, t_item, ep_seeds[i], a_proj, a_mean, a_std)
            gt_blk_succs.append(ph["blk_succ"])
            gt_swm_succs.append(ph["swm_succ"])
            gt_d_blk.append(ph["d_blk_xy"])
        gt_ceiling = {
            "subspace": args.subspace,
            "dim": dim,
            "blk_succ_pct": round(100.0 * float(np.mean(gt_blk_succs)), 1),
            "swm_succ_pct": round(100.0 * float(np.mean(gt_swm_succs)), 1),
            "d_blk_xy_mean": round(float(np.mean(gt_d_blk)), 2),
        }
        print(f"GT Projected Ceiling ({args.subspace} {dim}D, clipped): {gt_ceiling}", flush=True)

        # 3. Precompute episode oracle banks ONCE
        t_c0 = time.perf_counter()
        ep_cache = precompute_episode_oracle_cache(
            tasks, ep_seeds, args.subspace, dim, lo, hi, sim_pool, eval_env, fast_enc, sc, device, fd_step=args.fd_step
        )
        print(f"Precomputed oracle banks for {len(tasks)} eps in {time.perf_counter()-t_c0:.1f}s", flush=True)

        # Optional fast frequency-calibration mode (zero planning, ~5 seconds!)
        if args.run_mode == "calibrate_freq":
            cal_grid = {}
            for sig in (0.15, 0.20, 0.30, 0.45):
                for om in (0.35, 0.50, 0.70, 1.0, 2.0, 4.0, 6.0, 8.0, 12.0, 16.0, 24.0):
                    rows = []
                    for i, ec in enumerate(ep_cache):
                        bf = build_fourier_bias_field(dim, len(ec["z0_np"]), om, ec["U_norm"], ec["delta_ref_norm"], seed=910000 + i * 31 + int(om * 100))
                        bmap = {
                            ec["U_cal"].tobytes(): ec["Z_ora_cal"],
                            ec["U_loc_a"].tobytes(): ec["Z_ora_a"],
                            ec["U_loc_b"].tobytes(): ec["Z_ora_b"],
                            ec["U_fd_pts"].tobytes(): ec["Z_ora_fd"],
                        }
                        rows.append(
                            measure_model_fidelity_on_banks(
                                lambda Uq, bf_=bf, sig_=sig, bm_=bmap: bm_[Uq.tobytes()] + sig_ * bf_(Uq),
                                ec["U_cal"], ec["Z_ora_cal"], ec["z0_np"], ec["zg_np"],
                                ec["U_loc_a"], ec["U_loc_b"], ec["Z_ora_a"], ec["Z_ora_b"],
                                ec["d_blk_a"], ec["d_blk_b"], ec["U_fd_pts"], ec["fd_denoms"], ec["J_ora_T"],
                            )
                        )
                    sm = summarize_fidelity_rows(rows)
                    key = f"sig{sig:.2f}_om{om:.2f}"
                    cal_grid[key] = sm
                    print(
                        f"  {key}: sig_hat={sm['sigma_hat_mean']:.3f} rhoG={sm['global_spearman_mean']:.3f} "
                        f"tauG={sm['global_kendall_mean']:.3f} cosL={sm['local_action_cos_mean_mean']:.3f} "
                        f"revE={100*sm['local_rev_enc_mean']:4.1f}% Jrat={sm['jac_err_ratio_mean']:.2f}",
                        flush=True,
                    )
            # Also calibrate real seed101_armB interpolation t in {0.25, 0.50, 0.75, 1.0}
            for tv in (0.25, 0.50, 0.75, 1.0):
                rows = []
                for i, ec in enumerate(ep_cache):
                    bmap = {
                        ec["U_cal"].tobytes(): ec["Z_ora_cal"],
                        ec["U_loc_a"].tobytes(): ec["Z_ora_a"],
                        ec["U_loc_b"].tobytes(): ec["Z_ora_b"],
                        ec["U_fd_pts"].tobytes(): ec["Z_ora_fd"],
                    }

                    def _ez(Uq, bm_=bmap, z0t_=ec["z0_t"], t_=tv):
                        A = sc.expand_subspace_np(Uq, 5, 5, 2, args.subspace)
                        zl = isp.fast_rollout_from_emb(model_primary, z0t_, torch.from_numpy(A.astype(np.float32)).to(device))[:, -1, :].cpu().numpy().astype(np.float64)
                        return (1.0 - t_) * bm_[Uq.tobytes()] + t_ * zl

                    rows.append(
                        measure_model_fidelity_on_banks(
                            _ez, ec["U_cal"], ec["Z_ora_cal"], ec["z0_np"], ec["zg_np"],
                            ec["U_loc_a"], ec["U_loc_b"], ec["Z_ora_a"], ec["Z_ora_b"],
                            ec["d_blk_a"], ec["d_blk_b"], ec["U_fd_pts"], ec["fd_denoms"], ec["J_ora_T"],
                        )
                    )
                sm = summarize_fidelity_rows(rows)
                print(
                    f"  interp_t={tv:.2f} (armB): sig_hat={sm['sigma_hat_mean']:.3f} rhoG={sm['global_spearman_mean']:.3f} "
                    f"tauG={sm['global_kendall_mean']:.3f} cosL={sm['local_action_cos_mean_mean']:.3f} "
                    f"revE={100*sm['local_rev_enc_mean']:4.1f}% Jrat={sm['jac_err_ratio_mean']:.2f}",
                    flush=True,
                )
            out_p = Path(args.out_json)
            out_p.parent.mkdir(parents=True, exist_ok=True)
            out_p.write_text(json.dumps({"calibration_grid": cal_grid, "det_audit": det_audit, "gt_ceiling": gt_ceiling}, indent=2))
            return

        # Planner rollout budget matching:
        # In 10D block_const: coarse16_ray_gn takes ~17 + 6*(20+8) = ~185 rollouts -> cem_matched = 32*6 = 192 rollouts
        # In 20D linear_ramp: coarse16_ray_gn takes ~17 + 6*(40+8) = ~305 rollouts -> cem_matched = 52*6 = 312 rollouts
        cem_m_samples = 32 if dim == 10 else (52 if dim == 20 else 104)
        cem_m_steps = 6
        planners = ("gn_1x", "ray_gn", "coarse16_only", "coarse16_ray_gn", "cem_matched", "cem_high")

        out_p = Path(args.out_json)
        if args.resume and out_p.exists():
            results = json.loads(out_p.read_text())
            assert results.get("orig_ep_ids") == orig_ep_ids, "Resume mismatch: orig_ep_ids differ!"
            print(f"Resuming from existing receipt: {out_p}", flush=True)
        else:
            results = {
                "schema": "icwm_phase2_e2_pusht_fidelity/v2",
                "device": dev_info,
                "primary_encoder": "seed101_armB_sadl_local_idm",
                "primary_encoder_r2_ref": {"r2_block_xy": 0.8471, "r2_agent_xy": 0.9186},
                "split": args.split,
                "h5_file": h5_path.name,
                "n_eps": len(tasks),
                "n_active_block_eps": int(sum(active_mask)),
                "ep_is_active_block": active_mask,
                "orig_ep_ids": orig_ep_ids,
                "subspace": args.subspace,
                "action_dim": dim,
                "action_bounds_2d_norm": {"lo": bound_lo_2d.tolist(), "hi": bound_hi_2d.tolist()},
                "fd_step": args.fd_step,
                "fourier_params": {
                    "sigma_low": args.sigma_low,
                    "sigma_high": args.sigma_high,
                    "omega_smooth": args.omega_smooth,
                    "omega_rough": args.omega_rough,
                },
                "planner_budgets": {
                    "gn_1x": "proposal_n=0, top_m=1, step_alphas=(1.0,), max_iters=6",
                    "ray_gn": "proposal_n=0, top_m=1, step_alphas=(0.25,1,2,4,8,16), max_iters=6",
                    "coarse16_only": "u=0 + 16 proposals (17 rollouts), zero refinement",
                    "coarse16_ray_gn": "u=0 + 16 proposals + Ray-GN from best start (top_m=1)",
                    "cem_matched": f"{cem_m_samples}x{cem_m_steps}={cem_m_samples*cem_m_steps} rollouts (matched to coarse16_ray_gn)",
                    "cem_high": "128x8=1024 rollouts",
                },
                "determinism_audit": det_audit,
                "gt_projected_ceiling": gt_ceiling,
                "physical_oracles": {},
                "arm1_crossed_magnitude_x_roughness": {},
                "arm2_same_encoder_interpolation": {},
                "other_learned_checkpoints_separate_encoder": {},
                "dim20_sensitivity_slice": {},
            }

        common_kw = dict(
            tasks=tasks,
            ep_seeds=ep_seeds,
            ep_cache=ep_cache,
            subspace=args.subspace,
            dim=dim,
            lo=lo,
            hi=hi,
            sim_pool=sim_pool,
            eval_env=eval_env,
            fast_enc=fast_enc,
            model_learned=model_primary,
            a_mean=a_mean,
            a_std=a_std,
            sc_mod=sc,
            isp_mod=isp,
            device=device,
            planners=planners,
            cem_matched_samples=cem_m_samples,
            cem_matched_steps=cem_m_steps,
            fd_step=args.fd_step,
            active_mask=active_mask,
        )

        # ── 0. Pure Physical Oracles (Full-State vs Block-Only Non-Contact Plateau) ──
        print("\n--- 0. Pure Physical Oracles ---", flush=True)
        for pkey, pmode in [("phys_oracle_full", "phys_full"), ("phys_oracle_block", "phys_block")]:
            if pkey not in results["physical_oracles"]:
                results["physical_oracles"][pkey] = run_condition_over_episodes(pkey, mode=pmode, **common_kw)
                atomic_write_json(out_p, results)

        # ── 1. Arm 1: Clean + Crossed (Magnitude × Correlation Length) ──
        print("\n--- 1. Arm 1: Crossed Error Magnitude × Correlation Length (Same Encoder) ---", flush=True)
        if "clean" not in results["arm1_crossed_magnitude_x_roughness"]:
            res_clean = run_condition_over_episodes("clean_oracle_enc", mode="fourier", sigma=0.0, freq_omega=0.0, **common_kw)
            results["arm1_crossed_magnitude_x_roughness"]["clean"] = res_clean
            results["arm2_same_encoder_interpolation"]["t_0.00"] = res_clean
            atomic_write_json(out_p, results)
        else:
            results["arm2_same_encoder_interpolation"]["t_0.00"] = results["arm1_crossed_magnitude_x_roughness"]["clean"]

        arm1_specs = [
            ("low_smooth", args.sigma_low, args.omega_smooth),
            ("low_rough", args.sigma_low, args.omega_rough),
            ("high_smooth", args.sigma_high, args.omega_smooth),
            ("high_rough", args.sigma_high, args.omega_rough),
        ]
        if args.run_mode == "smoke":
            arm1_specs = [
                ("high_smooth", args.sigma_high, args.omega_smooth),
                ("high_rough", args.sigma_high, args.omega_rough),
            ]
        for cname, sig, om in arm1_specs:
            if cname not in results["arm1_crossed_magnitude_x_roughness"]:
                results["arm1_crossed_magnitude_x_roughness"][cname] = run_condition_over_episodes(
                    cname, mode="fourier", sigma=sig, freq_omega=om, **common_kw
                )
                atomic_write_json(out_p, results)

        # Paired Difference-in-Differences (DiD) Interaction Tests for Arm 1!
        did_tests: Dict[str, Any] = {}
        arm1 = results["arm1_crossed_magnitude_x_roughness"]
        for lvl in ("low", "high"):
            if f"{lvl}_smooth" in arm1 and f"{lvl}_rough" in arm1:
                sm_c, rg_c = arm1[f"{lvl}_smooth"]["planners"], arm1[f"{lvl}_rough"]["planners"]
                for loc_p in ("gn_1x", "ray_gn"):
                    # Positive search gap = CEM beats local (lower error / higher SR)
                    gap_sm_blk = np.asarray(sm_c[loc_p]["per_ep_d_blk_xy"]) - np.asarray(sm_c["cem_high"]["per_ep_d_blk_xy"])
                    gap_rg_blk = np.asarray(rg_c[loc_p]["per_ep_d_blk_xy"]) - np.asarray(rg_c["cem_high"]["per_ep_d_blk_xy"])
                    did_tests[f"{lvl}_{loc_p}_rough_minus_smooth_search_gap_d_blk_xy"] = paired_bootstrap_ci(gap_rg_blk, gap_sm_blk, seed=101)

                    gap_sm_p4 = np.asarray(sm_c[loc_p]["per_ep_d_pos4"]) - np.asarray(sm_c["cem_high"]["per_ep_d_pos4"])
                    gap_rg_p4 = np.asarray(rg_c[loc_p]["per_ep_d_pos4"]) - np.asarray(rg_c["cem_high"]["per_ep_d_pos4"])
                    did_tests[f"{lvl}_{loc_p}_rough_minus_smooth_search_gap_d_pos4"] = paired_bootstrap_ci(gap_rg_p4, gap_sm_p4, seed=105)

                    srg_sm_swm = 100.0 * (np.asarray(sm_c["cem_high"]["per_ep_swm_succ"], float) - np.asarray(sm_c[loc_p]["per_ep_swm_succ"], float))
                    srg_rg_swm = 100.0 * (np.asarray(rg_c["cem_high"]["per_ep_swm_succ"], float) - np.asarray(rg_c[loc_p]["per_ep_swm_succ"], float))
                    did_tests[f"{lvl}_{loc_p}_rough_minus_smooth_search_gap_swm_succ_pp"] = paired_bootstrap_ci(srg_rg_swm, srg_sm_swm, seed=106)

                    srg_sm_blk = 100.0 * (np.asarray(sm_c["cem_high"]["per_ep_blk_succ"], float) - np.asarray(sm_c[loc_p]["per_ep_blk_succ"], float))
                    srg_rg_blk = 100.0 * (np.asarray(rg_c["cem_high"]["per_ep_blk_succ"], float) - np.asarray(rg_c[loc_p]["per_ep_blk_succ"], float))
                    did_tests[f"{lvl}_{loc_p}_rough_minus_smooth_search_gap_blk_succ_pp"] = paired_bootstrap_ci(srg_rg_blk, srg_sm_blk, seed=102)

                    did_tests[f"{lvl}_{loc_p}_rough_minus_smooth_swm_succ_pp"] = paired_bootstrap_ci(
                        100.0 * np.asarray(rg_c[loc_p]["per_ep_swm_succ"], float),
                        100.0 * np.asarray(sm_c[loc_p]["per_ep_swm_succ"], float),
                        seed=107,
                    )
                    did_tests[f"{lvl}_{loc_p}_rough_minus_smooth_d_pos4"] = paired_bootstrap_ci(
                        rg_c[loc_p]["per_ep_d_pos4"], sm_c[loc_p]["per_ep_d_pos4"], seed=108
                    )
                did_tests[f"{lvl}_cem_high_rough_minus_smooth_swm_succ_pp"] = paired_bootstrap_ci(
                    100.0 * np.asarray(rg_c["cem_high"]["per_ep_swm_succ"], float),
                    100.0 * np.asarray(sm_c["cem_high"]["per_ep_swm_succ"], float),
                    seed=109,
                )
                did_tests[f"{lvl}_cem_high_rough_minus_smooth_d_pos4"] = paired_bootstrap_ci(
                    rg_c["cem_high"]["per_ep_d_pos4"], sm_c["cem_high"]["per_ep_d_pos4"], seed=110
                )
        results["arm1_interaction_did"] = did_tests
        atomic_write_json(out_p, results)

        # ── 2. Arm 2: Same-Encoder Real Learned-Error Interpolation ──
        print("\n--- 2. Arm 2: Same-Encoder Structured Interpolation F_t = (1-t)F_ora + t F_armB ---", flush=True)
        t_vals = (0.50, 1.00) if args.run_mode == "smoke" else (0.25, 0.50, 0.75, 1.00)
        for tv in t_vals:
            tkey = f"t_{tv:.2f}"
            if tkey not in results["arm2_same_encoder_interpolation"]:
                m_use = "learned_only" if tv >= 1.0 else "interp"
                results["arm2_same_encoder_interpolation"][tkey] = run_condition_over_episodes(
                    f"interp_{tkey}", mode=m_use, interp_t=tv, **common_kw
                )
                atomic_write_json(out_p, results)

        # ── 3. Separate-Encoder Learned Checkpoints (NEVER plotted on Arm 1/2 sigma axis!) ──
        if args.run_mode == "full":
            print("\n--- 3. Separate-Encoder Real Learned Checkpoints (Own Encoder Space) ---", flush=True)
            sep_specs = [
                ("seed101_armA_sadl_fwd_ctrl", "armA"),
                ("lewm_official_1t_pusht", "lewm_official"),
            ]
            for ck_label, kind in sep_specs:
                if ck_label in results["other_learned_checkpoints_separate_encoder"]:
                    continue
                if kind == "armA":
                    mdl_s, a_stats_s = isp.load_checkpoint(reg["lewm_sadl_4t_pusht"], device)
                    ckA = torch.load(
                        data_root / "checkpoints_exp_a2_adapt_v2/seed101_armA_sadl_fwd_ctrl.pt",
                        map_location="cpu",
                        weights_only=False,
                    )
                    mdl_s.load_state_dict(
                        {k: (v.float() if v.is_floating_point() else v) for k, v in ckA["state_dict_fp16"].items()},
                        strict=True,
                    )
                else:
                    mdl_s, a_stats_s = isp.load_checkpoint(reg["lewm_official_1t_pusht"], device)
                mdl_s.eval()
                for prm in mdl_s.parameters():
                    prm.requires_grad_(False)
                a_mean_s, a_std_s = a_stats_s["mean"], a_stats_s["std"]
                bound_lo_2d_s = (ds_val.train_action_p025 - a_mean_s) / np.maximum(a_std_s, 1e-6)
                bound_hi_2d_s = (ds_val.train_action_p975 - a_mean_s) / np.maximum(a_std_s, 1e-6)
                lo_s = np.tile(bound_lo_2d_s, dim // 2)
                hi_s = np.tile(bound_hi_2d_s, dim // 2)
                enc_s = FastEncoder(mdl_s, device=device, batch_size=64)
                cache_s = precompute_episode_oracle_cache(
                    tasks, ep_seeds, args.subspace, dim, lo_s, hi_s, sim_pool, eval_env, enc_s, sc, device,
                    a_mean=a_mean_s, a_std=a_std_s, fd_step=args.fd_step, n_norm=16, n_cal=32, n_loc_pairs=24,
                )
                results["other_learned_checkpoints_separate_encoder"][ck_label] = run_condition_over_episodes(
                    ck_label,
                    tasks=tasks,
                    ep_seeds=ep_seeds,
                    ep_cache=cache_s,
                    subspace=args.subspace,
                    dim=dim,
                    lo=lo_s,
                    hi=hi_s,
                    sim_pool=sim_pool,
                    eval_env=eval_env,
                    fast_enc=enc_s,
                    model_learned=mdl_s,
                    a_mean=a_mean_s,
                    a_std=a_std_s,
                    sc_mod=sc,
                    isp_mod=isp,
                    device=device,
                    mode="learned_only",
                    planners=planners,
                    cem_matched_samples=cem_m_samples,
                    cem_matched_steps=cem_m_steps,
                    fd_step=args.fd_step,
                    active_mask=active_mask,
                )
                atomic_write_json(out_p, results)

            # ── 4. Optional 20D linear_ramp Sensitivity Slice (first 16 confirm eps: 8 active + 8 stat) ──
            if args.run_dim20_slice and args.subspace == "block_const":
                print("\n--- 4. 20D linear_ramp Action-Dim Sensitivity Slice (n=16 balanced) ---", flush=True)
                n_half20 = min(8, sum(active_mask), len(tasks) - sum(active_mask))
                act_i20 = [j for j, f in enumerate(active_mask) if f][:n_half20]
                stat_i20 = [j for j, f in enumerate(active_mask) if not f][:n_half20]
                sel20 = act_i20 + stat_i20 if n_half20 > 0 else list(range(min(16, len(tasks))))
                t20 = [tasks[j] for j in sel20]
                s20 = [ep_seeds[j] for j in sel20]
                m20 = [active_mask[j] for j in sel20]
                d20 = sc.subspace_dim(5, 5, 2, "linear_ramp")
                lo20, hi20 = np.tile(bound_lo_2d, d20 // 2), np.tile(bound_hi_2d, d20 // 2)
                c20 = precompute_episode_oracle_cache(
                    t20, s20, "linear_ramp", d20, lo20, hi20, sim_pool, eval_env, fast_enc, sc, device, fd_step=args.fd_step
                )
                kw20 = dict(
                    tasks=t20, ep_seeds=s20, ep_cache=c20, subspace="linear_ramp", dim=d20, lo=lo20, hi=hi20,
                    sim_pool=sim_pool, eval_env=eval_env, fast_enc=fast_enc, model_learned=model_primary,
                    a_mean=a_mean, a_std=a_std, sc_mod=sc, isp_mod=isp, device=device,
                    planners=planners, cem_matched_samples=52, cem_matched_steps=6, fd_step=args.fd_step,
                    active_mask=m20,
                )
                for lbl, md, sg, om, tv in [
                    ("clean_20d", "fourier", 0.0, 0.0, 0.0),
                    ("high_smooth_20d", "fourier", args.sigma_high, args.omega_smooth, 0.0),
                    ("high_rough_20d", "fourier", args.sigma_high, args.omega_rough, 0.0),
                    ("learned_armB_20d", "learned_only", 0.0, 0.0, 1.0),
                ]:
                    if lbl not in results["dim20_sensitivity_slice"]:
                        results["dim20_sensitivity_slice"][lbl] = run_condition_over_episodes(
                            lbl, mode=md, sigma=sg, freq_omega=om, interp_t=tv, **kw20
                        )
                        atomic_write_json(out_p, results)

        results["total_wall_clock_s"] = round(time.perf_counter() - t_global_start, 2)
        atomic_write_json(out_p, results)
        print(f"\n=== E2 DONE in {results['total_wall_clock_s']:.1f}s | SAVED -> {out_p} ===", flush=True)

    finally:
        sim_pool.close()
        eval_env.close()


if __name__ == "__main__":
    main()
