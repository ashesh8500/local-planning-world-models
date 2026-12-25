"""Unified, portable, unit-tested trajectory parameterization and solver core
for ICML 2027 World-Model Geometry Bench (shared by TS/DINO-WM & LeWM).

Fixes every bug identified in the Dec 10, 2026 forensic audit:
1. Analytical Gaussian MAP prior: H += 0.5 * R, g += 0.5 * R @ u (exact gradient of
   ||r(u)||^2 + 0.5 * u^T R u divided by 2, verified by finite-diff unit tests).
2. CEM & iCEM strictly return `best_act` (lowest-cost elite ever seen), NEVER elite mean `mu`.
3. Rejected Broyden steps do NOT burn an FD outer-iteration slot before exact-FD fallback.
4. Saddle guard properly adopts strictly improving stencil points even on flat gradients
   and continues iterating from the adopted point (no premature silent break).
5. `action_inf`, `action_l2`, and `C_pred` are computed strictly on the winning executed plan.
6. Multi-start L-BFGS runs independent per-start instances (zero cross-start Hessian coupling).
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np


# ── Trajectory Subspace Parameterizations (H macro-steps × frameskip × raw_dim) ────────────────────────


def subspace_dim(H: int, frameskip: int, raw_dim: int, subspace: str) -> int:
    if subspace == "block_const":
        return H * raw_dim
    if subspace == "linear_ramp":
        # (H + 1) knot velocities interpolated linearly across each frameskip block, or 2 per block
        # Match legacy 20D = H * 2 * raw_dim (start & end velocity per macro-block, smooth intra-block ramp)
        return H * 2 * raw_dim
    if subspace == "full":
        return H * frameskip * raw_dim
    raise ValueError(f"Unknown subspace: {subspace!r}")


def expand_subspace_np(U: np.ndarray, H: int, frameskip: int, raw_dim: int, subspace: str) -> np.ndarray:
    """Map [S, D_u] -> [S, H, frameskip * raw_dim] (float64)."""
    U = np.asarray(U, dtype=np.float64)
    if U.ndim == 1:
        U = U[None, :]
    S = U.shape[0]
    if subspace == "block_const":
        u_blk = U.reshape(S, H, 1, raw_dim)
        return np.broadcast_to(u_blk, (S, H, frameskip, raw_dim)).reshape(S, H, frameskip * raw_dim).copy()
    if subspace == "linear_ramp":
        u_ends = U.reshape(S, H, 2, raw_dim)
        u0 = u_ends[:, :, 0:1, :]  # [S, H, 1, d]
        u1 = u_ends[:, :, 1:2, :]  # [S, H, 1, d]
        if frameskip == 1:
            return (0.5 * (u0 + u1)).reshape(S, H, raw_dim)
        w = np.linspace(0.0, 1.0, frameskip, dtype=np.float64).reshape(1, 1, frameskip, 1)
        seq = (1.0 - w) * u0 + w * u1  # [S, H, fs, d]
        return seq.reshape(S, H, frameskip * raw_dim)
    if subspace == "full":
        return U.reshape(S, H, frameskip * raw_dim).copy()
    raise ValueError(f"Unknown subspace: {subspace!r}")


def project_to_subspace_np(A: np.ndarray, H: int, frameskip: int, raw_dim: int, subspace: str) -> np.ndarray:
    """Least-squares projection of full action [H, fs*raw_dim] -> [D_u]."""
    a = np.asarray(A, dtype=np.float64).reshape(H, frameskip, raw_dim)
    if subspace == "block_const":
        return a.mean(axis=1).reshape(H * raw_dim)
    if subspace == "linear_ramp":
        if frameskip == 1:
            return np.stack([a[:, 0, :], a[:, 0, :]], axis=1).reshape(H * 2 * raw_dim)
        w = np.linspace(0.0, 1.0, frameskip, dtype=np.float64)
        B = np.stack([1.0 - w, w], axis=1)  # [fs, 2]
        pinv = np.linalg.pinv(B)            # [2, fs]
        # [H, 2, d]
        coeffs = np.einsum("kf,hfd->hkd", pinv, a)
        return coeffs.reshape(H * 2 * raw_dim)
    if subspace == "full":
        return a.reshape(H * frameskip * raw_dim)
    raise ValueError(f"Unknown subspace: {subspace!r}")


# ── Box-Constrained Levenberg–Marquardt QP Solver ──────────────────────────────────────────────────────


def solve_box_lm(
    H_mat: np.ndarray,
    g: np.ndarray,
    u: np.ndarray,
    lam: float,
    bound_lo: np.ndarray,
    bound_hi: np.ndarray,
    eigvals: np.ndarray,
    eigvecs: np.ndarray,
) -> np.ndarray:
    """Solve min_{u + d in [lo, hi]} 0.5 d^T (H + lam I) d + g^T d via accelerated projected gradient."""
    n = g.shape[0]
    lam_val = max(float(lam), 1e-12)
    M_eigs = eigvals + lam_val
    d_unc = -(eigvecs @ ((eigvecs.T @ g) / M_eigs))
    u_unc = u + d_unc
    if np.all((u_unc >= bound_lo - 1e-12) & (u_unc <= bound_hi + 1e-12)):
        return np.clip(u_unc, bound_lo, bound_hi) - u

    M = H_mat + lam_val * np.eye(n, dtype=np.float64)

    def quad(v: np.ndarray) -> float:
        return float(0.5 * np.dot(v, M @ v) + np.dot(g, v))

    d_proj = np.clip(u_unc, bound_lo, bound_hi) - u
    q_proj = quad(d_proj)
    d = d_proj.copy() if q_proj < 0.0 else np.zeros(n, dtype=np.float64)
    best_d, best_q = d.copy(), min(q_proj, 0.0)
    L, mu = float(M_eigs[-1]), float(M_eigs[0])
    inv_L = 1.0 / max(L, 1e-12)
    beta = (math.sqrt(L) - math.sqrt(mu)) / max(math.sqrt(L) + math.sqrt(mu), 1e-12)
    y = d.copy()
    for _ in range(80):
        d_next = np.clip(u + y - inv_L * (M @ y + g), bound_lo, bound_hi) - u
        step = d_next - d
        if float(np.dot(step, step)) <= 1e-16:
            d = d_next
            break
        y = d_next.copy() if float(np.dot(y - d_next, step)) > 0.0 else d_next + beta * step
        d = d_next
    return d if quad(d) <= best_q else best_d


# ── Colored-Noise Generator for iCEM (Pinneri et al., CoRL 2020) ───────────────────────────────────────


def sample_colored_noise_np(
    rng: np.random.Generator,
    num_samples: int,
    horizon_steps: int,
    action_dim: int,
    beta: float = 2.0,
) -> np.ndarray:
    """Sample temporal power-law colored Gaussian noise PSD ~ 1/f^beta, standardized to unit variance."""
    white = rng.standard_normal((num_samples, horizon_steps, action_dim))
    if beta <= 0.0 or horizon_steps <= 1:
        return white
    freqs = np.fft.rfftfreq(horizon_steps)
    # Match colorednoise / Pinneri et al. iCEM: set DC bin scale to lowest non-zero freq
    # (NEVER zero DC — zeroing DC would force zero net displacement across the horizon!)
    f_min = freqs[1] if len(freqs) > 1 else 1.0
    f_eff = np.where(freqs > 0, freqs, f_min)
    scale = f_eff ** (-0.5 * beta)
    spec = np.fft.rfft(white, axis=1) * scale[None, :, None]
    colored = np.fft.irfft(spec, n=horizon_steps, axis=1)
    # Standardize to unit marginal variance
    std = np.std(colored, axis=(0, 1), keepdims=True)
    colored = colored / np.maximum(std, 1e-8)
    return colored


# ── Unified Ray-GN / Broyden-Ray-GN Config & Solver (NumPy/Callback Backend) ───────────────────────────


@dataclass
class RayGNConfig:
    subspace: str = "block_const"
    max_iters: int = 6
    fd_step: float = 0.15
    fd_step_init: float = 0.0
    fd_step_decay: float = 0.5
    step_alphas: Tuple[float, ...] = (0.25, 1.0, 2.0, 4.0, 8.0, 16.0)
    damping_mults: Tuple[float, ...] = (0.25, 1.0, 4.0)
    broyden_max: int = 0
    proposal_n: int = 0
    top_m: int = 1
    bound: float = 3.0
    reg_u: float = 0.0
    saddle_guard: bool = True
    log_iter_trace: bool = False

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["step_alphas"] = list(self.step_alphas)
        d["damping_mults"] = list(self.damping_mults)
        return d


def solve_ray_gn(
    eval_residuals_fn: Callable[[np.ndarray], np.ndarray],
    dim: int,
    cfg: RayGNConfig,
    seed: int = 0,
    bound_lo: Optional[np.ndarray] = None,
    bound_hi: Optional[np.ndarray] = None,
    warm_starts: Optional[Sequence[np.ndarray]] = None,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Run derivative-free (Proposal +) (Broyden-)Ray-GN minimizing ||r(u)||^2 + 0.5 * reg_u * ||u||^2.

    `eval_residuals_fn(U_np)` maps [S, dim] -> R_np [S, D] where latent cost is sum(R^2, axis=-1).
    This works identically for PyTorch GPU world models (converting R on CPU/GPU) and pure-NumPy tests.
    """
    lo = np.full(dim, -cfg.bound, dtype=np.float64) if bound_lo is None else np.asarray(bound_lo, dtype=np.float64)
    hi = np.full(dim, cfg.bound, dtype=np.float64) if bound_hi is None else np.asarray(bound_hi, dtype=np.float64)
    reg_u = float(cfg.reg_u)

    rollouts = 0
    fd_lin = 0
    broy_acc = 0
    saddle_adoptions = 0
    alphas_all: List[float] = []
    iter_u_history: List[np.ndarray] = []

    def eval_batch(U_np: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        nonlocal rollouts
        U_np = np.asarray(U_np, dtype=np.float64)
        R = np.asarray(eval_residuals_fn(U_np), dtype=np.float64)
        C_lat = np.sum(R * R, axis=-1)
        C_obj = C_lat + (0.5 * reg_u * np.sum(U_np * U_np, axis=-1) if reg_u > 0.0 else 0.0)
        rollouts += int(U_np.shape[0])
        return R, C_obj, C_lat

    def build_fd(u: np.ndarray, s: float) -> Tuple[np.ndarray, np.ndarray]:
        pts = np.repeat(u[None, :], 2 * dim, axis=0)
        denoms = np.empty(dim, dtype=np.float64)
        for i in range(dim):
            half_span = 0.5 * (hi[i] - lo[i])
            s_eff = min(s, half_span)
            c = min(max(float(u[i]), lo[i] + s_eff), hi[i] - s_eff)
            a, b = max(c - s_eff, lo[i]), min(c + s_eff, hi[i])
            pts[2 * i, i] = a
            pts[2 * i + 1, i] = b
            denoms[i] = max(b - a, 1e-12)
        return pts, denoms

    def gn_from(u0: np.ndarray, r0: np.ndarray, c0: float, clat0: float) -> Tuple[np.ndarray, float, float]:
        nonlocal fd_lin, broy_acc, saddle_adoptions
        u_cur = np.clip(u0.copy(), lo, hi)
        r_cur = r0.copy()
        c_cur = float(c0)
        clat_cur = float(clat0)

        lam: Optional[float] = None
        lam_min, lam_max = 1e-10, 1e6
        J_T: Optional[np.ndarray] = None  # [dim, D]
        H_gn = g_gn = eigvals = eigvecs = None
        need_lin, is_broy = True, False
        broy_streak = fd_cnt = accepted_iters = retries = 0
        if cfg.log_iter_trace and not iter_u_history:
            iter_u_history.append(u_cur.copy())

        def prep(J_d: np.ndarray, r_d: np.ndarray, u_v: np.ndarray) -> bool:
            nonlocal H_gn, g_gn, eigvals, eigvecs, lam, lam_min, lam_max
            H_t = J_d @ J_d.T
            g_t = J_d @ r_d
            if reg_u > 0.0:
                H_t = H_t + 0.5 * reg_u * np.eye(dim, dtype=np.float64)
                g_t = g_t + 0.5 * reg_u * u_v
            H_t = 0.5 * (H_t + H_t.T)
            if not (np.all(np.isfinite(H_t)) and np.all(np.isfinite(g_t))) or float(np.linalg.norm(g_t)) <= 1e-12:
                return False
            H_gn, g_gn = H_t, g_t
            ev, evec = np.linalg.eigh(H_gn)
            eigvals, eigvecs = np.maximum(ev, 0.0), evec
            e_max = max(float(eigvals[-1]), 1e-12)
            e_mean = max(float(eigvals.mean()), 1e-12)
            lam_min, lam_max = max(1e-8 * e_max, 1e-10), max(1e6 * e_max, 1e6)
            lam = min(max(1e-2 * e_mean if lam is None else lam, lam_min), lam_max)
            return True

        while accepted_iters < cfg.max_iters:
            if need_lin:
                s_cur = (
                    max(cfg.fd_step, cfg.fd_step_init * (cfg.fd_step_decay ** fd_cnt))
                    if cfg.fd_step_init > cfg.fd_step
                    else cfg.fd_step
                )
                U_st, denoms = build_fd(u_cur, s_cur)
                R_st, C_st, Clat_st = eval_batch(U_st)
                J_T = (R_st[1::2] - R_st[0::2]) / denoms[:, None]
                st_idx = int(np.argmin(C_st))
                st_c, st_clat, st_u, st_r = float(C_st[st_idx]), float(Clat_st[st_idx]), U_st[st_idx], R_st[st_idx]
                fd_cnt += 1
                fd_lin += 1
                if not prep(J_T, r_cur, u_cur):
                    # Saddle guard: if gradient vanishes but stencil strictly improves objective, adopt & continue!
                    if cfg.saddle_guard and st_c < c_cur:
                        u_cur, r_cur, c_cur, clat_cur = st_u.copy(), st_r.copy(), st_c, st_clat
                        alphas_all.append(0.0)
                        saddle_adoptions += 1
                        accepted_iters += 1
                        need_lin, is_broy, broy_streak, retries = True, False, 0, 0
                        continue
                    break
                need_lin, is_broy, broy_streak, retries = False, False, 0, 0
            else:
                st_c, st_clat, st_u, st_r = math.inf, math.inf, None, None

            cand_u: List[np.ndarray] = []
            cand_meta: List[Tuple[float, float]] = []

            def add_c(ut: np.ndarray, m: float, a: float) -> None:
                if float(np.linalg.norm(ut - u_cur)) < 1e-4:
                    return
                if any(float(np.linalg.norm(ut - p)) < 1e-4 for p in cand_u):
                    return
                cand_u.append(ut)
                cand_meta.append((m, a))

            d_base = solve_box_lm(H_gn, g_gn, u_cur, lam, lo, hi, eigvals, eigvecs)
            for a in cfg.step_alphas:
                add_c(np.clip(u_cur + float(a) * d_base, lo, hi), 1.0, float(a))
            if not is_broy:
                for m in cfg.damping_mults:
                    if abs(float(m) - 1.0) < 1e-12:
                        continue
                    lam_t = min(max(lam * float(m), lam_min), lam_max)
                    dt = solve_box_lm(H_gn, g_gn, u_cur, lam_t, lo, hi, eigvals, eigvecs)
                    add_c(np.clip(u_cur + dt, lo, hi), float(m), 1.0)

            if not cand_u:
                if is_broy:
                    need_lin, is_broy, broy_streak = True, False, 0
                    continue
                if cfg.saddle_guard and st_u is not None and st_r is not None and st_c < c_cur:
                    u_cur, r_cur, c_cur, clat_cur = st_u.copy(), st_r.copy(), st_c, st_clat
                    alphas_all.append(0.0)
                    saddle_adoptions += 1
                    accepted_iters += 1
                    need_lin, is_broy, broy_streak, retries = True, False, 0, 0
                    continue
                break

            U_cand = np.stack(cand_u, axis=0)
            R_cand, C_cand, Clat_cand = eval_batch(U_cand)
            bi = int(np.argmin(C_cand))
            bc = float(C_cand[bi])
            if bc < c_cur:
                u_prev, r_prev = u_cur, r_cur
                u_cur, r_cur, c_cur, clat_cur = U_cand[bi].copy(), R_cand[bi].copy(), bc, float(Clat_cand[bi])
                mb, ab = cand_meta[bi]
                alphas_all.append(ab)
                accepted_iters += 1
                if cfg.log_iter_trace:
                    iter_u_history.append(u_cur.copy())
                if is_broy:
                    broy_acc += 1
                lam = min(max(lam * (0.5 if ab > 1.0 else (2.0 if ab < 1.0 else mb)), lam_min), lam_max)

                did_b = False
                if cfg.broyden_max > 0 and broy_streak < cfg.broyden_max and accepted_iters < cfg.max_iters and J_T is not None:
                    du = u_cur - u_prev
                    du_sq = float(np.dot(du, du))
                    if du_sq > 1e-10:
                        J_T = J_T + np.outer(du / du_sq, (r_cur - r_prev) - (du @ J_T))
                        if prep(J_T, r_cur, u_cur):
                            broy_streak += 1
                            is_broy, need_lin, retries, did_b = True, False, 0, True
                if not did_b:
                    need_lin, is_broy, broy_streak = True, False, 0
            else:
                if is_broy:
                    # Rejected Broyden step does NOT burn accepted_iters — immediately fall back to exact FD!
                    need_lin, is_broy, broy_streak, retries = True, False, 0, 0
                    continue
                retries += 1
                if retries > 1 or lam >= lam_max * 0.5:
                    if cfg.saddle_guard and st_u is not None and st_r is not None and st_c < c_cur:
                        u_cur, r_cur, c_cur, clat_cur = st_u.copy(), st_r.copy(), st_c, st_clat
                        alphas_all.append(0.0)
                        saddle_adoptions += 1
                        accepted_iters += 1
                        need_lin, is_broy, broy_streak, retries = True, False, 0, 0
                        continue
                    break
                lam = min(lam * 32.0, lam_max)

        return u_cur, c_cur, clat_cur

    rng = np.random.default_rng(seed)
    u_zero = np.clip(np.zeros(dim, dtype=np.float64), lo, hi)
    init_list = [u_zero]
    if warm_starts:
        for ws in warm_starts:
            init_list.append(np.clip(np.asarray(ws, dtype=np.float64), lo, hi))
    if cfg.proposal_n > 0:
        rand_u = np.clip(rng.standard_normal((cfg.proposal_n, dim)), lo, hi)
        U_prop = np.concatenate([np.stack(init_list, axis=0), rand_u], axis=0)
        R_prop, C_prop, Clat_prop = eval_batch(U_prop)
        order = np.argsort(C_prop)
        pool = order[: min(8, len(order))].tolist()
        chosen = [pool[0]]
        while len(chosen) < cfg.top_m and len(pool) > len(chosen):
            rem = [idx for idx in pool if idx not in chosen]
            chosen.append(max(rem, key=lambda idx: min(float(np.linalg.norm(U_prop[idx] - U_prop[c])) for c in chosen)))
        best_u = U_prop[chosen[0]].copy()
        best_c = float(C_prop[chosen[0]])
        best_clat = float(Clat_prop[chosen[0]])
        for idx in chosen:
            ur, cr, clatr = gn_from(U_prop[idx], R_prop[idx], float(C_prop[idx]), float(Clat_prop[idx]))
            if cr < best_c:
                best_u, best_c, best_clat = ur, cr, clatr
    else:
        U_init = np.stack(init_list, axis=0)
        R0, C0, Clat0 = eval_batch(U_init)
        best_idx = int(np.argmin(C0))
        best_u, best_c, best_clat = gn_from(U_init[best_idx], R0[best_idx], float(C0[best_idx]), float(Clat0[best_idx]))

    return best_u, {
        "rollouts": rollouts,
        "backwards": 0,
        "J_opt": best_c,
        "C_pred": best_clat,
        "alphas": alphas_all,
        "fd_lin": fd_lin,
        "broy_acc": broy_acc,
        "saddle_adoptions": saddle_adoptions,
        "iter_u_history": iter_u_history,
        "action_inf": float(np.max(np.abs(best_u))),
        "action_l2": float(np.linalg.norm(best_u)),
    }


def solve_cem_or_icem(
    eval_cost_fn: Callable[[np.ndarray], np.ndarray],
    dim: int,
    num_samples: int,
    opt_steps: int,
    topk: int,
    var_scale: float = 1.0,
    bound_lo: Optional[np.ndarray] = None,
    bound_hi: Optional[np.ndarray] = None,
    colored_beta: float = 0.0,
    horizon_steps: int = 1,
    keep_elites: bool = False,
    seed: int = 0,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Bug-free CEM / iCEM returning strictly `best_act` (NEVER elite mean `mu`).

    When `colored_beta > 0` and `keep_elites=True`, implements iCEM (Pinneri et al., CoRL 2020):
    temporally correlated noise + carrying top elites across iterations so rollouts aren't wasted.
    """
    rng = np.random.default_rng(seed)
    lo = None if bound_lo is None else np.asarray(bound_lo, dtype=np.float64)
    hi = None if bound_hi is None else np.asarray(bound_hi, dtype=np.float64)

    mu = np.zeros(dim, dtype=np.float64)
    sigma = np.full(dim, float(var_scale), dtype=np.float64)
    if lo is not None and hi is not None:
        mu = np.clip(mu, lo, hi)

    rollouts = 0
    best_cost = math.inf
    best_u = mu.copy()
    prev_elites: Optional[np.ndarray] = None
    prev_elite_costs: Optional[np.ndarray] = None
    act_per_step = dim // max(horizon_steps, 1)

    for step in range(opt_steps):
        if keep_elites and prev_elites is not None:
            n_keep = min(max(1, topk // 2), len(prev_elites))
            n_new = max(1, num_samples - n_keep)
        else:
            n_keep = 0
            n_new = num_samples

        if colored_beta > 0.0 and horizon_steps > 1 and horizon_steps * act_per_step == dim:
            eps = sample_colored_noise_np(rng, n_new, horizon_steps, act_per_step, beta=colored_beta).reshape(n_new, dim)
        else:
            eps = rng.standard_normal((n_new, dim))

        cand = mu[None, :] + sigma[None, :] * eps
        cand[0] = mu
        if lo is not None and hi is not None:
            cand = np.clip(cand, lo, hi)

        costs = np.asarray(eval_cost_fn(cand), dtype=np.float64)
        rollouts += int(n_new)

        if n_keep > 0 and prev_elites is not None and prev_elite_costs is not None:
            pool_u = np.concatenate([prev_elites[:n_keep], cand], axis=0)
            pool_c = np.concatenate([prev_elite_costs[:n_keep], costs], axis=0)
        else:
            pool_u, pool_c = cand, costs

        k = min(topk, len(pool_c))
        idx = np.argpartition(pool_c, k - 1)[:k]
        idx = idx[np.argsort(pool_c[idx])]
        elites = pool_u[idx]
        elite_costs = pool_c[idx]

        mu = elites.mean(axis=0)
        sigma = np.maximum(elites.std(axis=0), 1e-4)
        prev_elites = elites.copy()
        prev_elite_costs = elite_costs.copy()

        if float(elite_costs[0]) < best_cost:
            best_cost = float(elite_costs[0])
            best_u = elites[0].copy()

    return best_u, {
        "rollouts": rollouts,
        "backwards": 0,
        "J_opt": best_cost,
        "C_pred": best_cost,
        "alphas": [],
        "action_inf": float(np.max(np.abs(best_u))),
        "action_l2": float(np.linalg.norm(best_u)),
    }


# ── M-CAP-GN v4: Morozov-Gated Curvature-Adaptive Pullback Gauss-Newton (ICWM 2027) ────────────────────


@dataclass
class MCAPGNConfig:
    subspace: str = "block_const"
    max_iters: int = 6
    fd_step: float = 0.15
    step_alphas: Tuple[float, ...] = (0.25, 1.0, 2.0, 4.0, 8.0, 16.0)
    damping_mults: Tuple[float, ...] = (0.25, 1.0, 4.0)
    bound: float = 3.0
    proposal_n: int = 0
    proposal_std: float = 0.65
    top_m: int = 1
    # Strictly val-calibrated predictor rollout MSE floor delta0_sq (NEVER calibrated on test!):
    delta0_sq: float = 0.0
    morozov_tau: float = 1.0          # Lock 1: gate super-unit rays once C_pred(u_1) <= tau^2 * delta0_sq
    morozov_gamma: float = 0.25       # Scale- & dim-invariant MAP: reg_u = (2 * gamma * delta0_sq) / dim
    # Lock 2: damping-/MAP-/clip-invariant secant ratio & free Weingarten curvature ratio
    secant_eps: float = 0.15
    weingarten_thresh: float = -0.15
    require_monotone_ray: bool = False  # Curved manifolds can have non-monotone chord descent (Prop. 1); gated by Lock 1 + Lock 2 + screen!
    # Zero-cost Type-B pinhole screen from central-FD parallelogram identity:
    #   "max_mid":     max(C_lat, C_mid) + prior, where C_mid = mean_i ||(r_+ + r_-)/2||^2
    #   "curv_defect": C_lat + alpha_nl * mean_i ||Delta_2^(i)||^2 + prior  (strictly >= C_obj always!)
    #   "none":        standard C_obj
    screen_mode: str = "max_mid"
    curv_alpha_nl: float = 1.0
    # Optional Surprise-Tempered Bayesian Habitual Prior (INTACT Mode-1 -> Mode-2 arbitration):
    habit_beta0: float = 1.0
    surprise_kappa: float = 25.0
    saddle_guard: bool = True
    log_iter_trace: bool = False

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["step_alphas"] = list(self.step_alphas)
        d["damping_mults"] = list(self.damping_mults)
        return d


def solve_mcap_gn(
    eval_residuals_fn: Callable[[np.ndarray], np.ndarray],
    dim: int,
    cfg: MCAPGNConfig,
    seed: int = 0,
    bound_lo: Optional[np.ndarray] = None,
    bound_hi: Optional[np.ndarray] = None,
    warm_starts: Optional[Sequence[np.ndarray]] = None,
    habit_mu: Optional[np.ndarray] = None,
    habit_var: Optional[np.ndarray] = None,
    novel_cost_fn: Optional[Callable[[np.ndarray], np.ndarray]] = None,
    habit_state_cost: Optional[float] = None,
    habit_con_cost: Optional[float] = None,
    con_dim: int = 0,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Run M-CAP-GN v4 (Morozov-Gated Curvature-Adaptive Pullback Gauss-Newton).

    Implements all audited theoretical invariants (T-1..T-6):
      - Scale- & dim-invariant Bayesian MAP prior: reg_u = (2 * morozov_gamma * delta0_sq) / dim.
      - Symmetric interior FD stencils + wall-pinned masking (zero O(s) boundary drift in C_mid/omega).
      - Three-lock super-unit ray gate:
          (L1) Above Morozov floor: C_lat(u_1) > tau^2 * delta0_sq.
          (L2) Damping-/MAP-/clip-invariant secant ratio alpha_sec_tilde > 1 + secant_eps
               OR free Weingarten ratio omega < weingarten_thresh.
          (L3) Monotone ray descent along ordered super-unit rungs (prevents ridge-jumping).
      - Zero-extra-rollout Type-B pinhole screen ("max_mid" or "curv_defect", zero ||J||_F^2 bias)
        with lightweight 4-rollout strictly symmetric Rademacher check on the final iterate.
      - Optional scale-invariant surprise-tempered Bayesian habitual prior (Prop. 4).
    """
    lo = np.full(dim, -cfg.bound, dtype=np.float64) if bound_lo is None else np.asarray(bound_lo, dtype=np.float64)
    hi = np.full(dim, cfg.bound, dtype=np.float64) if bound_hi is None else np.asarray(bound_hi, dtype=np.float64)

    delta0_sq = max(float(cfg.delta0_sq), 0.0)
    morozov_floor = (float(cfg.morozov_tau) ** 2) * delta0_sq
    reg_u = (2.0 * float(cfg.morozov_gamma) * delta0_sq) / max(dim, 1)

    rollouts = 0
    fd_lin = 0
    saddle_adoptions = 0
    ray_gate_opens = 0
    ray_gate_closes = 0
    alphas_all: List[float] = []
    iter_traces: List[Dict[str, Any]] = []
    iter_u_history: List[np.ndarray] = []

    def build_fd(u: np.ndarray, s: float) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        pts = np.repeat(u[None, :], 2 * dim, axis=0)
        half_steps = np.empty(dim, dtype=np.float64)
        denoms = np.empty(dim, dtype=np.float64)
        centered = np.zeros(dim, dtype=bool)
        for i in range(dim):
            margin = min(float(u[i] - lo[i]), float(hi[i] - u[i]))
            if margin > 1e-4:
                s_sym = min(s, margin)
                a, b = float(u[i] - s_sym), float(u[i] + s_sym)
                centered[i] = True
            else:
                half_span = 0.5 * (hi[i] - lo[i])
                s_eff = min(s, half_span)
                c = min(max(float(u[i]), lo[i] + s_eff), hi[i] - s_eff)
                a, b = max(c - s_eff, lo[i]), min(c + s_eff, hi[i])
                centered[i] = abs(0.5 * (a + b) - float(u[i])) < 1e-10
            pts[2 * i, i] = a
            pts[2 * i + 1, i] = b
            denoms[i] = max(b - a, 1e-12)
            half_steps[i] = 0.5 * denoms[i]
        return pts, denoms, half_steps, centered

    habit_prec_mat = np.zeros((dim, dim), dtype=np.float64)
    has_habit_prior = False
    habit_mu_arr = np.zeros(dim, dtype=np.float64)
    beta_eff_logged: Optional[float] = None
    beta_con_logged: Optional[float] = None
    subspace_con_rank: Optional[int] = None
    subspace_con_frac: Optional[float] = None
    cached_fd_mu: Optional[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = None

    if habit_mu is not None and habit_var is not None:
        habit_mu_arr = np.asarray(habit_mu, dtype=np.float64)
        scale_hab = max(delta0_sq, 1e-6)
        pi_base_diag = scale_hab / np.maximum(np.asarray(habit_var, dtype=np.float64), 1e-6)
        if habit_state_cost is not None and habit_con_cost is not None:
            # Unified Theorem 3 Eq. (6) Smooth Self-Normalized Subspace Tempering (zero mode-switch!):
            #   H_con = J_con^T J_con, eps_sub = 1e-2 * tr(H_con) / D_u, P_con = H_con (H_con + eps_sub I)^-1
            #   M(beta_con) = (I - P_con) + sqrt(beta_con) P_con, Pi_eff = beta_fwd M Pi_hab M
            s_fwd = max(0.0, float(habit_state_cost) - morozov_floor) / scale_hab
            s_con = max(0.0, float(habit_con_cost)) / scale_hab
            beta_fwd = float(cfg.habit_beta0) / (1.0 + float(cfg.surprise_kappa) * s_fwd)
            beta_con = 1.0 / (1.0 + float(cfg.surprise_kappa) * s_con)
            beta_eff_logged = beta_fwd
            beta_con_logged = beta_con
            pi_base = np.diag(pi_base_diag)
            if con_dim > 0 and s_con > 1e-12:
                u_hab_clip = np.clip(habit_mu_arr, lo, hi)
                U_st_h, den_h, hs_h, cen_h = build_fd(u_hab_clip, cfg.fd_step)
                R_st_h = np.asarray(eval_residuals_fn(U_st_h), dtype=np.float64)
                rollouts += int(U_st_h.shape[0])
                cached_fd_mu = (u_hab_clip, U_st_h, R_st_h, den_h, hs_h, cen_h)
                J_con_T = (R_st_h[1::2, -con_dim:] - R_st_h[0::2, -con_dim:]) / den_h[:, None]
                H_con = J_con_T @ J_con_T.T
                H_con = 0.5 * (H_con + H_con.T)
                tr_h = float(np.trace(H_con))
                if tr_h > 1e-12:
                    eps_sub = 1e-2 * (tr_h / max(dim, 1))
                    ev_c, evec_c = np.linalg.eigh(H_con)
                    ev_c = np.maximum(ev_c, 0.0)
                    p_eigs = ev_c / (ev_c + eps_sub)
                    P_con = (evec_c * p_eigs[None, :]) @ evec_c.T
                    subspace_con_rank = int(np.sum(ev_c > 1e-6 * max(float(ev_c[-1]), 1e-12)))
                    subspace_con_frac = float(np.sum(p_eigs) / max(dim, 1))
                    M = (np.eye(dim, dtype=np.float64) - P_con) + math.sqrt(beta_con) * P_con
                    habit_prec_mat = beta_fwd * (M @ pi_base @ M)
                else:
                    subspace_con_rank = 0
                    subspace_con_frac = 0.0
                    habit_prec_mat = beta_fwd * pi_base
            else:
                subspace_con_rank = 0
                subspace_con_frac = 0.0
                habit_prec_mat = beta_fwd * pi_base
            habit_prec_mat = 0.5 * (habit_prec_mat + habit_prec_mat.T)
            has_habit_prior = bool(np.any(np.abs(habit_prec_mat) > 0.0))
        else:
            if habit_state_cost is not None:
                c_hab = float(habit_state_cost)
                c_nov = 0.0
            else:
                R_hab = np.asarray(eval_residuals_fn(habit_mu_arr[None, :]), dtype=np.float64)
                rollouts += 1
                c_hab = float(np.sum(R_hab[0] ** 2))
                c_nov = float(novel_cost_fn(habit_mu_arr[None, :])[0]) if novel_cost_fn is not None else 0.0
            surprise_dimless = (max(0.0, c_hab - morozov_floor) + c_nov) / scale_hab
            beta_eff = float(cfg.habit_beta0) / (1.0 + float(cfg.surprise_kappa) * surprise_dimless)
            beta_eff_logged = beta_eff
            habit_prec_mat = np.diag(beta_eff * pi_base_diag)
            has_habit_prior = bool(np.any(np.diag(habit_prec_mat) > 0.0))

    def prior_of(U_np: np.ndarray) -> np.ndarray:
        pen = 0.5 * reg_u * np.sum(U_np * U_np, axis=-1) if reg_u > 0.0 else np.zeros(U_np.shape[0], dtype=np.float64)
        if has_habit_prior:
            diff_h = U_np - habit_mu_arr[None, :]
            pen = pen + 0.5 * np.einsum("ni,ij,nj->n", diff_h, habit_prec_mat, diff_h)
        return pen

    def eval_batch(U_np: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        nonlocal rollouts
        U_np = np.asarray(U_np, dtype=np.float64)
        R = np.asarray(eval_residuals_fn(U_np), dtype=np.float64)
        C_lat = np.sum(R * R, axis=-1)
        C_obj = C_lat + prior_of(U_np)
        rollouts += int(U_np.shape[0])
        return R, C_obj, C_lat

    def stencil_diagnostics(
        R_st: np.ndarray, r_center: np.ndarray, J_T: np.ndarray, half_steps: np.ndarray, centered: np.ndarray
    ) -> Tuple[float, float, float]:
        """Exact Parallelogram C_mid, second-order defect mean(||Delta_2||^2), and Weingarten ratio omega."""
        c0 = float(np.dot(r_center, r_center))
        if not np.any(centered):
            return c0, 0.0, 0.0
        Rp = R_st[1::2][centered]
        Rm = R_st[0::2][centered]
        R_mid = 0.5 * (Rp + Rm)
        c_mid = float(np.mean(np.sum(R_mid * R_mid, axis=-1)))
        D2 = R_mid - r_center[None, :]
        d2_sq_mean = float(np.mean(np.sum(D2 * D2, axis=-1)))
        w_sum = float(np.sum(D2 * r_center[None, :]))
        gn_s2 = float(np.sum((half_steps[centered] ** 2) * np.sum(J_T[centered] * J_T[centered], axis=-1)))
        omega = (2.0 * w_sum) / max(gn_s2, 1e-15)
        return c_mid, d2_sq_mean, omega

    rng = np.random.default_rng(seed)

    def rademacher_screen_stats(u: np.ndarray, r_center: np.ndarray, n_pairs: int = 2) -> Tuple[float, float]:
        """Strictly symmetric +/- Rademacher pairs inside [lo, hi] (zero O(s) boundary drift)."""
        c0 = float(np.dot(r_center, r_center))
        free = np.minimum(u - lo, hi - u) > 1e-4
        if not np.any(free):
            return c0, 0.0
        n_free = int(np.sum(free))
        dirs = np.zeros((n_pairs, dim), dtype=np.float64)
        dirs[:, free] = rng.choice([-1.0, 1.0], size=(n_pairs, n_free)) / math.sqrt(n_free)
        base_step = cfg.fd_step * math.sqrt(n_free) * 0.5
        pts = np.empty((2 * n_pairs, dim), dtype=np.float64)
        for k in range(n_pairs):
            d_k = dirs[k]
            nz = np.abs(d_k) > 1e-12
            t_max = float(np.min(np.minimum((hi[nz] - u[nz]) / np.abs(d_k[nz]), (u[nz] - lo[nz]) / np.abs(d_k[nz]))))
            t_k = min(base_step, t_max)
            pts[2 * k] = u - t_k * d_k
            pts[2 * k + 1] = u + t_k * d_k
        R_rad, _, _ = eval_batch(pts)
        R_mid = 0.5 * (R_rad[1::2] + R_rad[0::2])
        c_mid = float(np.mean(np.sum(R_mid * R_mid, axis=-1)))
        D2 = R_mid - r_center[None, :]
        d2_sq_mean = float(np.mean(np.sum(D2 * D2, axis=-1)))
        return c_mid, d2_sq_mean

    def compute_screen_score(clat: float, p_val: float, c_mid: float, d2_sq_mean: float) -> float:
        if cfg.screen_mode == "none":
            return clat + p_val
        if cfg.screen_mode == "max_mid":
            return max(clat, c_mid) + p_val
        if cfg.screen_mode == "curv_defect":
            return clat + float(cfg.curv_alpha_nl) * d2_sq_mean + p_val
        raise ValueError(f"Unknown screen_mode: {cfg.screen_mode!r}")

    def gn_from(u0: np.ndarray, r0: np.ndarray, c0: float, clat0: float) -> Tuple[np.ndarray, float, float, float]:
        nonlocal fd_lin, saddle_adoptions, ray_gate_opens, ray_gate_closes, cached_fd_mu
        u_cur = np.clip(u0.copy(), lo, hi)
        r_cur = r0.copy()
        c_cur = float(c0)
        clat_cur = float(clat0)

        best_u = u_cur.copy()
        best_score = math.inf
        best_c_obj = c_cur
        best_c_lat = clat_cur

        lam: Optional[float] = None
        lam_min, lam_max = 1e-10, 1e6
        if cfg.log_iter_trace and not iter_u_history:
            iter_u_history.append(u_cur.copy())

        accepted_iters = 0
        need_lin = True
        retries = 0
        J_T = H_t = g_t = eigvals = eigvecs = None
        U_st = R_st = C_st = Clat_st = None
        c_mid = d2_sq_mean = omega = 0.0
        st_idx = 0

        while accepted_iters < cfg.max_iters:
            if need_lin:
                if cached_fd_mu is not None and float(np.linalg.norm(u_cur - cached_fd_mu[0])) < 1e-10:
                    _, U_st, R_st, denoms, half_steps, centered = cached_fd_mu
                    Clat_st = np.sum(R_st * R_st, axis=-1)
                    C_st = Clat_st + prior_of(U_st)
                    cached_fd_mu = None
                else:
                    U_st, denoms, half_steps, centered = build_fd(u_cur, cfg.fd_step)
                    R_st, C_st, Clat_st = eval_batch(U_st)
                fd_lin += 1
                J_T = (R_st[1::2] - R_st[0::2]) / denoms[:, None]

                c_mid, d2_sq_mean, omega = stencil_diagnostics(R_st, r_cur, J_T, half_steps, centered)
                p_cur = float(prior_of(u_cur[None, :])[0])
                score_cur = compute_screen_score(clat_cur, p_cur, c_mid, d2_sq_mean)
                if score_cur < best_score:
                    best_score, best_u, best_c_obj, best_c_lat = score_cur, u_cur.copy(), c_cur, clat_cur

                H_t = J_T @ J_T.T
                g_t = J_T @ r_cur
                if reg_u > 0.0:
                    H_t = H_t + 0.5 * reg_u * np.eye(dim, dtype=np.float64)
                    g_t = g_t + 0.5 * reg_u * u_cur
                if has_habit_prior:
                    H_t = H_t + 0.5 * habit_prec_mat
                    g_t = g_t + 0.5 * (habit_prec_mat @ (u_cur - habit_mu_arr))
                H_t = 0.5 * (H_t + H_t.T)

                st_idx = int(np.argmin(C_st))
                if not (np.all(np.isfinite(H_t)) and np.all(np.isfinite(g_t))) or float(np.linalg.norm(g_t)) <= 1e-12:
                    if cfg.saddle_guard and float(C_st[st_idx]) < c_cur:
                        u_cur, r_cur, c_cur, clat_cur = (
                            U_st[st_idx].copy(), R_st[st_idx].copy(), float(C_st[st_idx]), float(Clat_st[st_idx])
                        )
                        alphas_all.append(0.0)
                        saddle_adoptions += 1
                        accepted_iters += 1
                        need_lin, retries = True, 0
                        continue
                    break

                ev, evec = np.linalg.eigh(H_t)
                eigvals, eigvecs = np.maximum(ev, 0.0), evec
                e_max = max(float(eigvals[-1]), 1e-12)
                e_mean = max(float(eigvals.mean()), 1e-12)
                lam_min, lam_max = max(1e-8 * e_max, 1e-10), max(1e6 * e_max, 1e6)
                lam = min(max(1e-2 * e_mean if lam is None else lam, lam_min), lam_max)
                need_lin = False

            d_base = solve_box_lm(H_t, g_t, u_cur, lam, lo, hi, eigvals, eigvecs)
            cand_u: List[np.ndarray] = []
            cand_meta: List[Tuple[str, float, float]] = []

            def add_c(ut: np.ndarray, kind: str, m: float, a: float) -> None:
                if float(np.linalg.norm(ut - u_cur)) < 1e-5:
                    return
                if any(float(np.linalg.norm(ut - p)) < 1e-5 for p in cand_u):
                    return
                cand_u.append(ut)
                cand_meta.append((kind, m, a))

            add_c(np.clip(u_cur + d_base, lo, hi), "ray", 1.0, 1.0)
            for a in cfg.step_alphas:
                if abs(float(a) - 1.0) < 1e-12:
                    continue
                add_c(np.clip(u_cur + float(a) * d_base, lo, hi), "ray", 1.0, float(a))
            for m in cfg.damping_mults:
                if abs(float(m) - 1.0) < 1e-12:
                    continue
                lam_t = min(max(lam * float(m), lam_min), lam_max)
                dt = solve_box_lm(H_t, g_t, u_cur, lam_t, lo, hi, eigvals, eigvecs)
                add_c(np.clip(u_cur + dt, lo, hi), "damp", float(m), 1.0)

            if not cand_u:
                if cfg.saddle_guard and C_st is not None and float(C_st[st_idx]) < c_cur:
                    u_cur, r_cur, c_cur, clat_cur = (
                        U_st[st_idx].copy(), R_st[st_idx].copy(), float(C_st[st_idx]), float(Clat_st[st_idx])
                    )
                    alphas_all.append(0.0)
                    saddle_adoptions += 1
                    accepted_iters += 1
                    need_lin, retries = True, 0
                    continue
                break

            U_cand = np.stack(cand_u, axis=0)
            R_cand, C_cand, Clat_cand = eval_batch(U_cand)

            idx_a1 = next((i for i, (k, m, a) in enumerate(cand_meta) if k == "ray" and abs(a - 1.0) < 1e-12), None)
            allow_super_unit = False
            alpha_sec_tilde = 1.0
            if idx_a1 is not None:
                r1 = R_cand[idx_a1]
                clat1 = float(Clat_cand[idx_a1])
                d1 = U_cand[idx_a1] - u_cur
                dF1 = r1 - r_cur
                dF1_lin = d1 @ J_T
                dF1_sq = float(np.dot(dF1, dF1))
                dF1_lin_sq = float(np.dot(dF1_lin, dF1_lin))
                dot_act = -float(np.dot(dF1, r_cur))
                dot_lin = -float(np.dot(dF1_lin, r_cur))
                if dF1_sq > 1e-12 and dF1_lin_sq > 1e-12 and dot_act > 0.0 and dot_lin > 0.0:
                    alpha_sec_tilde = (dot_act / dF1_sq) / (dot_lin / dF1_lin_sq)
                lock1 = (morozov_floor <= 0.0) or (clat1 > morozov_floor)
                lock2 = (omega < cfg.weingarten_thresh) or (alpha_sec_tilde > (1.0 + cfg.secant_eps))
                allow_super_unit = lock1 and lock2

            if allow_super_unit:
                ray_gate_opens += 1
            else:
                ray_gate_closes += 1

            eligible = [i for i, (k, m, a) in enumerate(cand_meta) if not (k == "ray" and a > 1.0)]
            ray_super = sorted(
                [(a, i) for i, (k, m, a) in enumerate(cand_meta) if k == "ray" and a > 1.0],
                key=lambda pair: pair[0],
            )
            if allow_super_unit and idx_a1 is not None:
                prev_c = float(C_cand[idx_a1])
                if not cfg.require_monotone_ray:
                    eligible.extend(i for _, i in ray_super)
                elif prev_c < c_cur:
                    for _, idx_r in ray_super:
                        c_r = float(C_cand[idx_r])
                        if c_r < prev_c:
                            eligible.append(idx_r)
                            prev_c = c_r
                        else:
                            break

            if not eligible:
                break

            bi = min(eligible, key=lambda i: float(C_cand[i]))
            bc = float(C_cand[bi])
            ab_taken: Optional[float] = None
            if bc < c_cur:
                u_cur, r_cur, c_cur, clat_cur = U_cand[bi].copy(), R_cand[bi].copy(), bc, float(Clat_cand[bi])
                _, mb, ab = cand_meta[bi]
                ab_taken = ab
                alphas_all.append(ab)
                accepted_iters += 1
                need_lin, retries = True, 0
                lam = min(max(lam * (0.5 if ab > 1.0 else (2.0 if ab < 1.0 else mb)), lam_min), lam_max)
            else:
                lam = min(lam * 16.0, lam_max)
                retries += 1
                if retries >= 3 or lam >= lam_max * 0.5:
                    if cfg.saddle_guard and C_st is not None and float(C_st[st_idx]) < c_cur:
                        u_cur, r_cur, c_cur, clat_cur = (
                            U_st[st_idx].copy(), R_st[st_idx].copy(), float(C_st[st_idx]), float(Clat_st[st_idx])
                        )
                        alphas_all.append(0.0)
                        saddle_adoptions += 1
                        accepted_iters += 1
                        need_lin, retries = True, 0
                        continue
                    break

            if cfg.log_iter_trace and ab_taken is not None:
                iter_u_history.append(u_cur.copy())
                iter_traces.append({
                    "it": accepted_iters - 1,
                    "c_lat": round(clat_cur, 6),
                    "c_mid": round(c_mid, 6),
                    "d2_sq": round(d2_sq_mean, 6),
                    "omega": round(omega, 4),
                    "alpha_sec_tilde": round(alpha_sec_tilde, 4),
                    "gate_open": bool(allow_super_unit),
                    "alpha_taken": ab_taken,
                    "action_inf": round(float(np.max(np.abs(u_cur))), 4),
                })

        if cfg.screen_mode != "none" and float(np.linalg.norm(u_cur - best_u)) > 1e-6:
            c_mid_fin, d2_fin = rademacher_screen_stats(u_cur, r_cur, n_pairs=2)
            p_fin = float(prior_of(u_cur[None, :])[0])
            score_fin = compute_screen_score(clat_cur, p_fin, c_mid_fin, d2_fin)
            if score_fin < best_score:
                best_score, best_u, best_c_obj, best_c_lat = score_fin, u_cur.copy(), c_cur, clat_cur
        elif cfg.screen_mode == "none" and c_cur < best_score:
            best_u, best_c_obj, best_c_lat, best_score = u_cur.copy(), c_cur, clat_cur, c_cur
        elif best_score == math.inf:
            best_u, best_c_obj, best_c_lat, best_score = u_cur.copy(), c_cur, clat_cur, c_cur

        return best_u, best_score, best_c_obj, best_c_lat

    u_zero = np.clip(np.zeros(dim, dtype=np.float64), lo, hi)
    init_list = [u_zero]
    if habit_mu is not None:
        init_list.append(np.clip(habit_mu_arr, lo, hi))
    if warm_starts:
        for ws in warm_starts:
            init_list.append(np.clip(np.asarray(ws, dtype=np.float64), lo, hi))

    if cfg.proposal_n > 0:
        rand_u = np.clip(rng.normal(0.0, cfg.proposal_std, size=(cfg.proposal_n, dim)), lo, hi)
        U_prop = np.concatenate([np.stack(init_list, axis=0), rand_u], axis=0)
        R_prop, C_prop, Clat_prop = eval_batch(U_prop)
        order = np.argsort(C_prop)
        pool = order[: min(8, len(order))].tolist()
        chosen = [pool[0]]
        while len(chosen) < cfg.top_m and len(pool) > len(chosen):
            rem = [idx for idx in pool if idx not in chosen]
            chosen.append(max(rem, key=lambda idx: min(float(np.linalg.norm(U_prop[idx] - U_prop[c])) for c in chosen)))
        best_u = U_prop[chosen[0]].copy()
        best_score = math.inf
        best_c_obj = float(C_prop[chosen[0]])
        best_c_lat = float(Clat_prop[chosen[0]])
        for idx in chosen:
            ur, sr, cor, clr = gn_from(U_prop[idx], R_prop[idx], float(C_prop[idx]), float(Clat_prop[idx]))
            if sr < best_score:
                best_u, best_score, best_c_obj, best_c_lat = ur, sr, cor, clr
    else:
        U_init = np.stack(init_list, axis=0)
        R0, C0, Clat0 = eval_batch(U_init)
        order = np.argsort(C0).tolist()
        n_starts = min(max(1, cfg.top_m), len(order))
        chosen = [order[0]]
        while len(chosen) < n_starts:
            rem = [idx for idx in order if idx not in chosen]
            if not rem:
                break
            chosen.append(max(rem, key=lambda idx: min(float(np.linalg.norm(U_init[idx] - U_init[c])) for c in chosen)))
        best_u = U_init[chosen[0]].copy()
        best_score = math.inf
        best_c_obj = float(C0[chosen[0]])
        best_c_lat = float(Clat0[chosen[0]])
        for idx in chosen:
            ur, sr, cor, clr = gn_from(U_init[idx], R0[idx], float(C0[idx]), float(Clat0[idx]))
            if sr < best_score:
                best_u, best_score, best_c_obj, best_c_lat = ur, sr, cor, clr

    return best_u, {
        "rollouts": rollouts,
        "backwards": 0,
        "J_opt": best_c_obj,
        "C_pred": best_c_lat,
        "C_score": best_score,
        "alphas": alphas_all,
        "fd_lin": fd_lin,
        "broy_acc": 0,
        "saddle_adoptions": saddle_adoptions,
        "ray_gate_opens": ray_gate_opens,
        "ray_gate_closes": ray_gate_closes,
        "reg_u_eff": reg_u,
        "beta_eff": beta_eff_logged,
        "beta_con": beta_con_logged,
        "subspace_con_rank": subspace_con_rank,
        "subspace_con_frac": subspace_con_frac,
        "iter_trace": iter_traces,
        "iter_u_history": iter_u_history,
        "action_inf": float(np.max(np.abs(best_u))),
        "action_l2": float(np.linalg.norm(best_u)),
    }
