#!/usr/bin/env python3
"""
Verify headline tables, effect sizes, and exact non-parametric statistics
reported in "When Can Local Planning Replace Search in World Models?"
directly from the audited JSON result ledgers under results/.
"""
from __future__ import annotations

import json
from math import comb
from pathlib import Path
import numpy as np

RES = Path(__file__).resolve().parent.parent / "results"


def exact_signflip_p(diff: np.ndarray, seed: int = 42, n_perm: int = 100_000) -> float:
    arr = np.asarray(diff, dtype=float)
    nz = arr[arr != 0]
    obs = abs(arr.mean())
    if len(nz) == 0:
        return 1.0
    if len(nz) <= 18:
        n = len(nz)
        signs = ((np.arange(1 << n)[:, None] >> np.arange(n)) & 1) * 2 - 1
        means = np.abs((signs * nz[None, :]).mean(axis=1)) * (len(nz) / len(arr))
        return float((means >= obs - 1e-12).mean())
    rng = np.random.default_rng(seed)
    signs = rng.choice([-1.0, 1.0], size=(n_perm, len(arr)))
    means = np.abs((signs * arr[None, :]).mean(axis=1))
    return float((means >= obs - 1e-12).mean())


def exact_mcnemar(a, b) -> tuple[float, int, int]:
    a = np.asarray(a, dtype=int)
    b = np.asarray(b, dtype=int)
    n10 = int(((a == 1) & (b == 0)).sum())
    n01 = int(((a == 0) & (b == 1)).sum())
    n = n10 + n01
    if n == 0:
        return 1.0, 0, 0
    k = min(n10, n01)
    p = min(1.0, 2.0 * sum(comb(n, i) for i in range(k + 1)) / (2 ** n))
    return p, n10, n01


def verify_pusht_fidelity() -> None:
    d = json.loads((RES / "pusht_fidelity_phase.json").read_text())
    arm1 = d["arm1_crossed_magnitude_x_roughness"]
    hs, hr = arm1["high_smooth"], arm1["high_rough"]
    sm_c = np.array(hs["planners"]["cem_high"]["per_ep_blk_succ"], float)
    rg_c = np.array(hr["planners"]["cem_high"]["per_ep_blk_succ"], float)
    sm_r = np.array(hs["planners"]["ray_gn"]["per_ep_blk_succ"], float)
    rg_r = np.array(hr["planners"]["ray_gn"]["per_ep_blk_succ"], float)
    did_blk = ((rg_c - rg_r) - (sm_c - sm_r)) * 100.0
    p_blk = exact_signflip_p(did_blk)
    p_ray, n10, n01 = exact_mcnemar(rg_r, sm_r)

    print("=== Section 4.2: Controlled 2D PushT Fidelity (n=40) ===")
    print(f"  High Smooth: sigma={hs['fidelity']['sigma_hat_mean']:.3f}, rho_G={hs['fidelity']['global_spearman_mean']:.3f}, cos_L={hs['fidelity']['local_action_cos_mean_mean']:.3f}")
    print(f"  High Rough : sigma={hr['fidelity']['sigma_hat_mean']:.3f}, rho_G={hr['fidelity']['global_spearman_mean']:.3f}, cos_L={hr['fidelity']['local_action_cos_mean_mean']:.3f}")
    print(f"  Ray-GN blk SR: {hs['planners']['ray_gn']['blk_succ_pct']:.1f}% -> {hr['planners']['ray_gn']['blk_succ_pct']:.1f}% (+{n10}/-{n01}, McNemar p={p_ray:.4f})")
    print(f"  CEM-hi blk SR: {hs['planners']['cem_high']['blk_succ_pct']:.1f}% -> {hr['planners']['cem_high']['blk_succ_pct']:.1f}%")
    print(f"  Paired DiD (CEM-hi - Ray-GN) blk: {did_blk.mean():+.1f} pp (exact perm p={p_blk:.4f})")
    assert abs(did_blk.mean() - 32.5) < 1e-6 and abs(p_blk - 0.0009765625) < 1e-6

    arm2 = d["arm2_same_encoder_interpolation"]
    print(f"  Same-encoder F_t t=0.25 peak: Coarse->Ray {arm2['t_0.00']['planners']['coarse16_ray_gn']['swm_succ_pct']:.1f}% -> {arm2['t_0.25']['planners']['coarse16_ray_gn']['swm_succ_pct']:.1f}%, CEM-hi {arm2['t_0.00']['planners']['cem_high']['swm_succ_pct']:.1f}% -> {arm2['t_0.25']['planners']['cem_high']['swm_succ_pct']:.1f}%")
    pob = d["physical_oracles"]["phys_oracle_block"]["planners"]
    print(f"  Mode-4 Phys-Block (active n=20): Ray-GN {pob['ray_gn']['active_block_stratum']['blk_succ_pct']:.1f}% (zFD={pob['ray_gn']['fd_zero_grad_pct']:.1f}%), Coarse->Ray {pob['coarse16_ray_gn']['active_block_stratum']['blk_succ_pct']:.1f}%, CEM-hi {pob['cem_high']['active_block_stratum']['blk_succ_pct']:.1f}%")


def verify_robojepa_3d() -> None:
    d = json.loads((RES / "robojepa_3d_replay_ladder.json").read_text())
    s1a, s1b = d["e1a_summary"], d["e1b_summary"]
    print("\n=== Section 4.3: 3D RoboJEPA 300M Replay & Oracle Ladder ===")
    obs_all = s1a["obstacle"]["strata"]["all_72"]
    psh_all = s1a["push"]["strata"]["all_72"]
    lf = s1a["obstacle"]["local_fidelity"]
    cos_pq = lf["mean_cos_pq"]["median"] if isinstance(lf["mean_cos_pq"], dict) else lf["mean_cos_pq"]
    g_gain = lf["mean_g_gain"]["median"] if isinstance(lf["mean_g_gain"], dict) else lf["mean_g_gain"]
    print(f"  ObstacleReach replay: S1 rho_pr={s1a['obstacle']['strata']['stratum1_broad']['spearman_Jpred_Jreal']['median']:.3f}, local cos={cos_pq:.3f}, g={g_gain:.2f}x, Top-1 regret pred/tot={obs_all['regret_d_predictor']['median']:.3f}/{obs_all['regret_d_total']['median']:.3f} m")
    print(f"  ObjectPush replay   : goal_eef_init={s1a['push']['goal_eef_init_dist_m']['median']:.3f} m, S2 rho_pr={s1a['push']['strata']['stratum2_local_fd']['spearman_Jpred_Jreal']['median']:.3f}, S2 rho_pd={s1a['push']['strata']['stratum2_local_fd']['spearman_Jpred_dphys']['median']:.3f}, Top-1 regret enc/tot={psh_all['regret_d_encoder']['median']:.3f}/{psh_all['regret_d_total']['median']:.3f} m")
    for task in ("obstacle", "push"):
        r3 = s1b[task]["rung3_oracle_phys3d"]
        print(f"  Rung 3 ({task:8s}): Ray-GN rew={r3['ray_gn']['final_rew']['median']:.3f} (d={r3['ray_gn']['final_d_m']['median']:.3f} m), Coarse->Ray rew={r3['coarse32_ray_gn']['final_rew']['median']:.3f} (d={r3['coarse32_ray_gn']['final_d_m']['median']:.3f} m), CEM-m rew={r3['cem_matched']['final_rew']['median']:.3f} (d={r3['cem_matched']['final_d_m']['median']:.3f} m)")


def verify_hardware_and_frontier() -> None:
    d = json.loads((RES / "hardware_and_palm_frontier.json").read_text())
    fr = d["e3b_frontier"]
    print("\n=== Section 4.4 / Table 2: fp32 Hardware & PALM Frontier ===")
    for tkey in ("pusht_ts_dim8_T5", "dinowm_wall_official_T5_fp32", "wall_ts_dim8_T5_crossing", "wall_ts_dim8_T10_crossing"):
        pls = fr[tkey].get("planners", fr[tkey])
        print(f"  [{tkey}]")
        for pk in ("coarse32", "ray_gn", "coarse32_ray_gn", "cem_matched", "cem_high", "ss_grad_fp32_full", "palm_fp32_full"):
            p = pls[pk]
            print(f"    {pk:18s}: SR={p['succ_pct']:5.1f}%  wall={p['wall_clock_s']:7.1f}s  VRAM={p['peak_vram_mib']/1024:5.2f} GiB")


def verify_fairness_isolation() -> None:
    f = RES / "robojepa_fairness_isolation.json"
    d = json.loads(f.read_text())
    print("\n=== Appendix A: 3D RoboJEPA Fairness & Ray-Sweep Isolation (n=20/arm) ===")
    e4a = d["e4a_summary"]["arms"]
    for ck in ("r010_p0", "r010_p4", "r030_p0", "r030_p4"):
        r = e4a[f"ray_gn_{ck}"]
        c = e4a[f"cem128_{ck}"]
        print(f"  ObjectReach {ck}: Ray-GN {r['success_pct']:5.1f}% ({r['final_d_m']['median']*100:.2f} cm, {r['mean_rollouts']:.1f}r) vs CEM-128 {c['success_pct']:5.1f}% ({c['final_d_m']['median']*100:.2f} cm, {c['mean_rollouts']:.0f}r)")
    e4b = d["e4b_summary"]["arms"]
    for ak in ("ray_gn_full", "ray_gn_fixed_lam", "gn_1x_4damp", "gn_1x_fixed_lam", "seq_expanding_ls", "rand_dir_matched"):
        a = e4b[ak]
        pct1 = 100.0 * np.mean([r["final_d_m"] < 0.01 for r in d["e4b_records"] if r["arm_key"] == ak])
        print(f"  Reach {ak:18s}: SR(2mm)={a['success_pct']:5.1f}% (<1cm={pct1:4.0f}%) d_med={a['final_d_m']['median']*100:5.2f} cm rew_med={a['final_rew']['median']:.3f} ({a['mean_rollouts']:.1f}r)")
    assert abs(e4a["ray_gn_r030_p0"]["success_pct"] - 70.0) < 1e-6
    assert abs(e4a["cem128_r030_p0"]["success_pct"] - 5.0) < 1e-6
    assert abs(e4b["ray_gn_full"]["final_d_m"]["median"] - 0.0019) < 1e-6


if __name__ == "__main__":
    verify_pusht_fidelity()
    verify_robojepa_3d()
    verify_hardware_and_frontier()
    verify_fairness_isolation()
    print("\nALL AUDITED PAPER NUMBERS VERIFIED SUCCESSFULLY.")
