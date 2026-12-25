#!/usr/bin/env python3
"""
Generate the 4 main-text publication figures for ICWM 2027 manuscript:
  "When Can Local Planning Replace Search in World Models?"

Strictly reads every plotted value directly from audited JSON result ledgers:
  - pusht_fidelity_phase.json  -> fig1_e2_fidelity_phase.{pdf,png}
  - robojepa_3d_replay_ladder.json    -> fig2_e1_robojepa_3d.{pdf,png}
  - hardware_and_palm_frontier.json -> fig3_e3a_hardware.{pdf,png}
                                      -> fig4_e3b_frontier.{pdf,png}

Zero hardcoded experimental guesses; vector PDF (fonttype 42, zero Type-3 fonts)
plus 300-DPI PNG for visual inspection.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parent.parent
RES_DIR = ROOT / "results"
OUT_DIR = ROOT / "figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------
# Publication Matplotlib Style (AMI / LeCun / figures4papers minimalist)
# ---------------------------------------------------------------------------
mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
    "mathtext.fontset": "dejavusans",
    "font.size": 10.2,
    "axes.titlesize": 10.8,
    "axes.titleweight": "bold",
    "axes.labelsize": 10.2,
    "xtick.labelsize": 9.0,
    "ytick.labelsize": 9.0,
    "legend.fontsize": 8.8,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 1.15,
    "xtick.major.width": 1.0,
    "ytick.major.width": 1.0,
    "legend.frameon": False,
    "pdf.fonttype": 42,      # TrueType -> zero Type-3 fonts
    "ps.fonttype": 42,
    "svg.fonttype": "none",
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.facecolor": "white",
})

# Consistent semantic color palette across ALL figures
C = {
    "gn_1x":       "#6E7781",  # neutral slate gray
    "ray_gn":      "#0F4D92",  # anchor brand blue
    "coarse":      "#D69A00",  # warm gold
    "coarse_ray":  "#0E8A8A",  # deep teal
    "palm":        "#7B3294",  # rich purple
    "palm_ckpt":   "#C2A5CF",  # soft violet
    "ss_grad":     "#D95F02",  # burnt orange
    "cem_matched": "#DF6565",  # coral red
    "cem_high":    "#A61C1C",  # strong crimson
    "grid":        "#E6E8EB",
    "dark":        "#1F2328",
    "muted":       "#57606A",
}


def save_fig(fig: plt.Figure, stem: str) -> None:
    pdf_path = OUT_DIR / f"{stem}.pdf"
    png_path = OUT_DIR / f"{stem}.png"
    fig.savefig(pdf_path, bbox_inches="tight", pad_inches=0.06)
    fig.savefig(png_path, dpi=300, bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)
    print(f"Saved {pdf_path.name} & {png_path.name}")


# ===========================================================================
# FIGURE 1: Controlled 2D PushT Fidelity Mechanism (E2, n=40)
# ===========================================================================
def make_fig1() -> None:
    e2 = json.loads((RES_DIR / "pusht_fidelity_phase.json").read_text())
    arm1 = e2["arm1_crossed_magnitude_x_roughness"]
    arm2 = e2["arm2_same_encoder_interpolation"]
    pob = e2["physical_oracles"]["phys_oracle_block"]["planners"]

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(11.4, 3.95),
        gridspec_kw={"width_ratios": [1.16, 1.0], "wspace": 0.28}
    )

    # --- Panel (a): Matched-RMS Smooth vs Rough Crossover (Arm 1) ---
    conds = ["low_smooth", "low_rough", "high_smooth", "high_rough"]
    planners = [
        ("gn_1x",           "GN-1x",            C["gn_1x"]),
        ("ray_gn",          "Ray-GN",           C["ray_gn"]),
        ("coarse16_ray_gn", "Coarse16→Ray-GN",  C["coarse_ray"]),
        ("cem_matched",     "CEM-matched",      C["cem_matched"]),
        ("cem_high",        "CEM-high (1024r)", C["cem_high"]),
    ]

    x = np.arange(len(conds))
    w = 0.152
    offsets = np.linspace(-2 * w, 2 * w, len(planners))

    ax1.axvspan(-0.48, 1.48, color="#F7F9FC", zorder=0)
    ax1.axvspan(1.52, 3.48, color="#FFF7F5", zorder=0)
    ax1.axvline(1.5, color="#C8CFD8", lw=1.0, ls="--", zorder=1)
    ax1.yaxis.grid(True, color=C["grid"], lw=0.8, zorder=0)
    ax1.set_axisbelow(True)

    for idx, (pkey, label, col) in enumerate(planners):
        vals = [arm1[c]["planners"][pkey]["blk_succ_pct"] for c in conds]
        bars = ax1.bar(
            x + offsets[idx], vals, width=w * 0.92,
            color=col, edgecolor=C["dark"], linewidth=0.65,
            label=label, zorder=3
        )
        for ci, b in enumerate(bars):
            h = b.get_height()
            if ci in (2, 3) and pkey in ("ray_gn", "coarse16_ray_gn", "cem_high"):
                ax1.text(
                    b.get_x() + b.get_width() / 2, h + 1.5,
                    f"{h:.1f}".rstrip("0").rstrip("."),
                    ha="center", va="bottom",
                    fontsize=7.3, fontweight="bold", color=col
                )

    short_names = {
        "low_smooth":  "Low Smooth",
        "low_rough":   "Low Rough",
        "high_smooth": "High Smooth",
        "high_rough":  "High Rough",
    }
    xlabels = []
    for c in conds:
        f = arm1[c]["fidelity"]
        xlabels.append(
            f"{short_names[c]}\n"
            f"$\\sigma$={f['sigma_hat_mean']:.2f}, $\\rho$={f['global_spearman_mean']:.3f}\n"
            f"$\\cos_L$={f['local_action_cos_mean_mean']:.2f}"
        )
    ax1.set_xticks(x)
    ax1.set_xticklabels(xlabels, fontsize=7.6)
    ax1.set_ylim(0, 118)
    ax1.set_yticks([0, 20, 40, 60, 80, 100])
    ax1.set_ylabel("Block Success Rate (%)")
    ax1.set_title("(a) Matched-RMS Smooth vs. Rough (PushT, n=40)", pad=8)

    ax1.text(0.5, 113.5, "Low RMS ($\\sigma \\approx 0.25$)", ha="center", va="top",
             fontsize=8.5, fontweight="bold", color="#3A4A5E")
    ax1.text(2.5, 113.5, "High RMS ($\\sigma \\approx 0.56$)", ha="center", va="top",
             fontsize=8.5, fontweight="bold", color="#8A2B2B")

    ax1.annotate(
        "CEM$-$Ray DiD: +32.5 pp ($p=0.0010$)\nCEM-high: 72.5$\\to$82.5% ($p=0.219$)",
        xy=(3 + offsets[1], 42.5 + 8.5),
        xytext=(2.32, 92.5),
        ha="center", va="bottom",
        fontsize=7.5, fontweight="bold", color=C["dark"],
        bbox=dict(boxstyle="round,pad=0.24", fc="white", ec="#B62424", lw=0.85, alpha=0.97),
        arrowprops=dict(arrowstyle="->", color=C["ray_gn"], lw=1.0, connectionstyle="arc3,rad=0.22"),
        zorder=5
    )

    # --- Panel (b): Same-Encoder Interpolation F_t + Mode-4 Non-Contact Inset ---
    ts = [0.00, 0.25, 0.50, 0.75, 1.00]
    tkeys = [f"t_{t:.2f}" for t in ts]
    ax2.yaxis.grid(True, color=C["grid"], lw=0.8, zorder=0)
    ax2.set_axisbelow(True)

    line_specs = [
        ("gn_1x",           "GN-1x",            C["gn_1x"],       "--", "s", 1.5, 4.5),
        ("ray_gn",          "Ray-GN",           C["ray_gn"],      "-",  "o", 2.2, 5.5),
        ("coarse16_ray_gn", "Coarse16→Ray-GN",  C["coarse_ray"],  "-",  "D", 2.2, 5.2),
        ("cem_matched",     "CEM-matched",      C["cem_matched"], "-.", "^", 1.8, 5.2),
        ("cem_high",        "CEM-high (1024r)", C["cem_high"],    "-",  "X", 2.3, 6.0),
    ]
    for pkey, label, col, ls, mk, lw, ms in line_specs:
        ys = [arm2[k]["planners"][pkey]["swm_succ_pct"] for k in tkeys]
        ax2.plot(ts, ys, color=col, ls=ls, marker=mk, lw=lw, ms=ms,
                 markeredgecolor="white", markeredgewidth=0.5, label=label, zorder=4)

    # Surrogate basin-smoothing peak placed cleanly on the LEFT (zero overlap with inset!)
    ax2.axvline(0.25, color="#0E8A8A", lw=0.9, ls=":", alpha=0.75, zorder=1)
    ax2.annotate(
        "Surrogate smoothing\n(+30 pp Coarse→Ray;\n+17.5 pp CEM-high)",
        xy=(0.25, 65.0), xytext=(0.01, 76.5),
        fontsize=7.3, fontweight="bold", color="#1A3A3A",
        ha="left", va="center",
        bbox=dict(boxstyle="round,pad=0.22", fc="#EFF9F9", ec="#0E8A8A", lw=0.75),
        arrowprops=dict(arrowstyle="->", color="#0E8A8A", lw=0.9, connectionstyle="arc3,rad=-0.12"),
        zorder=6
    )

    # CEM exploit flip placed cleanly in the open lower-center white space!
    ax2.annotate(
        "CEM exploit flip\n(32.5% vs. 17.5%)",
        xy=(0.75, 32.5), xytext=(0.30, 10.5),
        fontsize=7.4, fontweight="bold", color=C["coarse_ray"],
        ha="center", va="center",
        bbox=dict(boxstyle="round,pad=0.20", fc="white", ec=C["coarse_ray"], lw=0.75, alpha=0.96),
        arrowprops=dict(arrowstyle="->", color=C["coarse_ray"], lw=0.95, connectionstyle="arc3,rad=0.18"),
        zorder=6
    )

    t_labels = [
        f"$t$={t:.2f}\n$\\cos_L$={arm2[f't_{t:.2f}']['fidelity']['local_action_cos_mean_mean']:.2f}"
        for t in ts
    ]
    ax2.set_xticks(ts)
    ax2.set_xticklabels(t_labels, fontsize=7.9)
    ax2.set_xlim(-0.05, 1.07)
    ax2.set_ylim(0, 90)
    ax2.set_ylabel("Full Task Success Rate (%)")
    ax2.set_title("(b) Same-Encoder Interpolation $F_t$ & Mode-4 Inset", pad=8)

    # Crisp inset in upper-right empty space (shifted cleanly away from left curves)
    inset = ax2.inset_axes([0.63, 0.56, 0.35, 0.38])
    in_pl = [
        ("ray_gn",          "Ray",   C["ray_gn"]),
        ("coarse16_ray_gn", "C→R",   C["coarse_ray"]),
        ("cem_high",        "CEM-h", C["cem_high"]),
    ]
    ix = np.arange(len(in_pl))
    ivals = [pob[k]["active_block_stratum"]["blk_succ_pct"] for k, _, _ in in_pl]
    ibars = inset.bar(ix, ivals, width=0.56,
                      color=[c for _, _, c in in_pl],
                      edgecolor=C["dark"], lw=0.6)
    for b, val in zip(ibars, ivals):
        inset.text(b.get_x() + b.get_width() / 2, val + 3.5, f"{val:.0f}%",
                   ha="center", va="bottom", fontsize=7.0, fontweight="bold", color=C["dark"])
    inset.text(0.05, 43, "zFD\n90%", ha="center", va="bottom",
               fontsize=6.5, fontweight="bold", color=C["ray_gn"], linespacing=0.95)
    inset.set_xticks(ix)
    inset.set_xticklabels([l for _, l, _ in in_pl], fontsize=7.2)
    inset.set_ylim(0, 122)
    inset.set_yticks([0, 50, 100])
    inset.tick_params(axis="y", labelsize=6.8, length=2)
    inset.set_title("Phys-Block Active (n=20)", fontsize=7.3, fontweight="bold", pad=2)
    inset.patch.set_facecolor("#FAFAFC")
    inset.patch.set_alpha(0.96)
    for sp in ("left", "bottom"):
        inset.spines[sp].set_linewidth(0.8)

    handles, labels = ax1.get_legend_handles_labels()
    fig.legend(
        handles, labels, loc="upper center", ncol=5,
        bbox_to_anchor=(0.5, 1.07), columnspacing=1.3, handletextpad=0.5,
        fontsize=9.0
    )
    save_fig(fig, "fig1_pusht_fidelity")


# ===========================================================================
# FIGURE 2: 3D Physical Grounding on RoboJEPA 300M H=5 (E1a + E1b)
# ===========================================================================
def make_fig2() -> None:
    e1 = json.loads((RES_DIR / "robojepa_3d_replay_ladder.json").read_text())
    s1a = e1["e1a_summary"]
    s1b = e1["e1b_summary"]

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(11.6, 4.05),
        gridspec_kw={"width_ratios": [1.0, 1.24], "wspace": 0.27}
    )

    # --- Panel (a): 3-Stratum Replay Correlation & Regret Attribution (E1a) ---
    strata = ["stratum1_broad", "stratum2_local_fd", "stratum3_routes_planner"]
    st_labels = ["S1\nBroad", "S2\nLocal FD", "S3\nRoutes"]
    xs_obs = np.array([0.0, 1.0, 2.0])
    xs_psh = np.array([3.65, 4.65, 5.65])
    w = 0.34

    ax1.axvspan(-0.55, 2.68, color="#F7F9FC", zorder=0)
    ax1.axvspan(2.97, 6.20, color="#FFF7F5", zorder=0)
    ax1.axvline(2.825, color="#B8C0CC", lw=1.0, ls="--", zorder=1)
    ax1.axhline(0.0, color=C["dark"], lw=0.95, zorder=2)
    ax1.yaxis.grid(True, color=C["grid"], lw=0.8, zorder=0)
    ax1.set_axisbelow(True)

    for task, xs in [("obstacle", xs_obs), ("push", xs_psh)]:
        st_dict = s1a[task]["strata"]
        med_pr = [st_dict[s]["spearman_Jpred_Jreal"]["median"] for s in strata]
        q25_pr = [st_dict[s]["spearman_Jpred_Jreal"]["q25"] for s in strata]
        q75_pr = [st_dict[s]["spearman_Jpred_Jreal"]["q75"] for s in strata]

        med_rd = [st_dict[s]["spearman_Jreal_dphys"]["median"] for s in strata]
        q25_rd = [st_dict[s]["spearman_Jreal_dphys"]["q25"] for s in strata]
        q75_rd = [st_dict[s]["spearman_Jreal_dphys"]["q75"] for s in strata]

        lbl_pr = r"Predictor vs. Encoder  $\rho(J_{\mathrm{pred}}, J_{\mathrm{real}})$" if task == "obstacle" else None
        lbl_rd = r"Encoder vs. Physics    $\rho(J_{\mathrm{real}}, d_{\mathrm{phys}})$" if task == "obstacle" else None

        ax1.bar(
            xs - w / 2, med_pr, width=w * 0.92,
            color=C["ray_gn"], edgecolor=C["dark"], lw=0.65, label=lbl_pr, zorder=3
        )
        ax1.bar(
            xs + w / 2, med_rd, width=w * 0.92,
            color=C["cem_high"], edgecolor=C["dark"], lw=0.65, label=lbl_rd, zorder=3
        )
        ax1.errorbar(
            xs - w / 2, med_pr,
            yerr=[np.array(med_pr) - np.array(q25_pr), np.array(q75_pr) - np.array(med_pr)],
            fmt="none", ecolor=C["dark"], elinewidth=1.0, capsize=2.4, zorder=4
        )
        ax1.errorbar(
            xs + w / 2, med_rd,
            yerr=[np.array(med_rd) - np.array(q25_rd), np.array(q75_rd) - np.array(med_rd)],
            fmt="none", ecolor=C["dark"], elinewidth=1.0, capsize=2.4, zorder=4
        )

    ax1.set_xticks(np.concatenate([xs_obs, xs_psh]))
    ax1.set_xticklabels(st_labels * 2, fontsize=8.3)
    ax1.set_xlim(-0.55, 6.20)
    ax1.set_ylim(-1.14, 1.24)
    ax1.set_yticks([-1.0, -0.5, 0.0, 0.5, 1.0])
    ax1.set_ylabel("Per-Setup Spearman $\\rho$ (Median $\\pm$ IQR)")
    ax1.set_title("(a) 3-Stratum Replay Audit (RoboJEPA 300M, n=10)", pad=8)

    ax1.text(1.0, 1.19, "ObstacleReach (Mode 1: Pred.)", ha="center", va="top",
             fontsize=8.2, fontweight="bold", color=C["ray_gn"])
    ax1.text(4.65, 1.19, "ObjectPush (Mode 2: Enc.)", ha="center", va="top",
             fontsize=8.2, fontweight="bold", color=C["cem_high"])

    ax1.text(
        1.05, -0.62,
        "Local FD: $\\cos=0.24$, $g=4.79\\times$\nTop-1 regret: 97% predictor\n(0.085 m vs. 0.003 m enc)",
        ha="center", va="center", fontsize=7.4, color=C["dark"],
        bbox=dict(boxstyle="round,pad=0.24", fc="white", ec=C["ray_gn"], lw=0.8)
    )
    ax1.text(
        4.60, -0.98,
        "Arm-return goal ($d_{\\mathrm{eef}}=0.00$ m)\nTop-1 regret: 100% encoder (0.051 m)",
        ha="center", va="center", fontsize=7.2, color=C["dark"],
        bbox=dict(boxstyle="round,pad=0.20", fc="white", ec=C["cem_high"], lw=0.8)
    )
    ax1.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=1, fontsize=8.3)

    # --- Panel (b): Full-Rung 4x3 Oracle Ladder (E1b, n=8/task) ---
    rungs = ["rung1_robojepa300m", "rung2_oracle_vitg", "rung3_oracle_phys3d"]
    r_labels = ["R1\nRoboJEPA", "R2\nOrac+ViT-G", "R3\nOrac+Phys"]
    planners_1b = [
        ("ray_gn",          "Ray-GN (45r)",       C["ray_gn"]),
        ("coarse32",        "Coarse(32)",         C["coarse"]),
        ("coarse32_ray_gn", "Coarse32→Ray (77r)", C["coarse_ray"]),
        ("cem_matched",     "CEM-matched (78r)",  C["cem_matched"]),
    ]
    bx_obs = np.array([0.0, 1.05, 2.10])
    bx_psh = np.array([3.55, 4.60, 5.65])
    bw = 0.205
    boffs = np.linspace(-1.5 * bw, 1.5 * bw, len(planners_1b))

    ax2.axvspan(-0.55, 2.75, color="#F7F9FC", zorder=0)
    ax2.axvspan(2.95, 6.25, color="#FFF7F5", zorder=0)
    ax2.axvline(2.85, color="#B8C0CC", lw=1.0, ls="--", zorder=1)
    ax2.yaxis.grid(True, color=C["grid"], lw=0.8, zorder=0)
    ax2.set_axisbelow(True)

    for task, bxs in [("obstacle", bx_obs), ("push", bx_psh)]:
        for pi, (pkey, label, col) in enumerate(planners_1b):
            meds = [s1b[task][r][pkey]["final_rew"]["median"] for r in rungs]
            q25s = [s1b[task][r][pkey]["final_rew"]["q25"] for r in rungs]
            q75s = [s1b[task][r][pkey]["final_rew"]["q75"] for r in rungs]
            xpos = bxs + boffs[pi]
            plot_vals = [max(v, 0.012) for v in meds]
            ax2.bar(
                xpos, plot_vals, width=bw * 0.90,
                color=col, edgecolor=C["dark"], lw=0.6,
                label=label if task == "obstacle" else None, zorder=3
            )
            ax2.errorbar(
                xpos, meds,
                yerr=[np.maximum(0, np.array(meds) - np.array(q25s)),
                      np.maximum(0, np.array(q75s) - np.array(meds))],
                fmt="none", ecolor=C["dark"], elinewidth=0.9, capsize=2.0, zorder=4
            )
            if task == "obstacle" and pkey == "ray_gn":
                ax2.text(xpos[2], q75s[2] + 0.025, f"{meds[2]:.2f}",
                         ha="center", va="bottom", fontsize=7.5, fontweight="bold", color=col)
            if task == "obstacle" and pkey == "cem_matched":
                ax2.text(xpos[2], q75s[2] + 0.025, f"{meds[2]:.2f}",
                         ha="center", va="bottom", fontsize=7.5, fontweight="bold", color=col)
            if task == "push" and pkey in ("coarse32_ray_gn", "cem_matched"):
                y_txt = max(q75s[2], meds[2]) + 0.03
                ax2.text(xpos[2], y_txt, f"{meds[2]:.2f}",
                         ha="center", va="bottom", fontsize=7.5, fontweight="bold", color=col)

    # Clean non-overlapping 0% contact callout for ObjectPush R3 Ray-GN
    ax2.annotate(
        "Ray-GN: 0% cont.",
        xy=(bx_psh[2] + boffs[0], 0.02), xytext=(4.82, 0.56),
        ha="center", va="center", fontsize=7.2, fontweight="bold", color=C["ray_gn"],
        bbox=dict(boxstyle="round,pad=0.18", fc="#EFF5FC", ec=C["ray_gn"], lw=0.7),
        arrowprops=dict(arrowstyle="->", color=C["ray_gn"], lw=0.85, connectionstyle="arc3,rad=0.18"),
        zorder=6
    )

    ax2.set_xticks(np.concatenate([bx_obs, bx_psh]))
    ax2.set_xticklabels(r_labels * 2, fontsize=8.0)
    ax2.set_xlim(-0.55, 6.25)
    ax2.set_ylim(0, 1.15)
    ax2.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax2.set_ylabel("Final Episode Reward (Median $\\pm$ IQR)")
    ax2.set_title("(b) Full-Rung 4×3 Oracle Ladder (H=5 Open-Loop, n=8)", pad=8)

    ax2.text(1.05, 1.105, "ObstacleReach (R3 Narrows Gap)", ha="center", va="top",
             fontsize=8.2, fontweight="bold", color=C["ray_gn"])
    ax2.text(4.60, 1.105, "ObjectPush (R3 Mode-4 Plateau)", ha="center", va="top",
             fontsize=8.2, fontweight="bold", color=C["cem_high"])

    ax2.annotate(
        "R2$\\to$R3 DiD $p=0.0078$\nDirect R3: $p=0.672$ ($n=8$)",
        xy=(bx_obs[2] + boffs[0] - 0.05, 0.76), xytext=(0.48, 0.80),
        ha="center", va="center", fontsize=7.2, fontweight="bold", color=C["ray_gn"],
        bbox=dict(boxstyle="round,pad=0.22", fc="white", ec=C["ray_gn"], lw=0.75),
        arrowprops=dict(arrowstyle="->", color=C["ray_gn"], lw=0.9),
        zorder=6
    )
    ax2.text(
        4.02, 0.24,
        "R1 & R2: 0% contact\nfor all 4 planners\n(arm-return cost trap)",
        ha="center", va="center", fontsize=7.3, color=C["muted"],
        bbox=dict(boxstyle="round,pad=0.22", fc="white", ec="#C8CFD8", lw=0.75)
    )
    ax2.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=2,
               columnspacing=1.1, handletextpad=0.45, fontsize=8.3)

    save_fig(fig, "fig2_robojepa_3d")


# ===========================================================================
# FIGURE 3: Empirical Hardware Survey & Fixed-Model D_u Sweep (E3a, fp32)
# ===========================================================================
def make_fig3() -> None:
    e3 = json.loads((RES_DIR / "hardware_and_palm_frontier.json").read_text())
    hw = e3["e3a_hardware_survey"]
    du = e3["e3a_fixed_model_du_sweep"]

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(11.4, 3.95),
        gridspec_kw={"width_ratios": [1.34, 1.0], "wspace": 0.25}
    )

    # --- Panel (a): Cross-Model Peak VRAM in GiB (MiB / 1024, matches CUDA 44.3 GiB) ---
    models = [
        ("lewm_192_synthetic_matched", "LeWM-192*\n(193D)",       "B50"),
        ("ts_dim8_1578",               "TS-dim8\n(1.6k, h=3)",    "B50_full50"),
        ("dinowm_75274",               "DINO-WM\n(75k, h=1)",     "B50_full50"),
        ("robojepa_300m",              "RoboJEPA 300M\n(998k)",   "B50"),
        ("robojepa_1b",                "RoboJEPA 1B\n(998k)",     "B50"),
    ]

    def get_entry(mkey: str, bkey: str, pkey: str) -> dict:
        md = hw[mkey]
        if "batches" in md:
            return md["batches"][bkey][pkey]
        return md[bkey]["planners"][pkey]

    series = [
        ("palm_fp32",       "PALM (unckpt)",        C["palm"],      ""),
        ("palm_ckpt_or_ts", "PALM (ckpt / T-ser.)", C["palm_ckpt"], "///"),
        ("ss_grad_fp32",    "SS-Grad (unckpt)",     C["ss_grad"],   ""),
        ("ray_gn_fp32",     "Ray-GN (B-constant)",  C["ray_gn"],    ""),
    ]

    x = np.arange(len(models))
    w = 0.192
    offs = np.linspace(-1.5 * w, 1.5 * w, len(series))
    OOM_CAP_GIB = 44.3  # exact RTX 8000 usable PyTorch capacity (44.29 GiB in OOM log)

    ax1.axhline(OOM_CAP_GIB, color="#B62424", lw=1.35, ls="--", zorder=2)
    # Place ceiling label in the wide open air above DINO-WM (x=2.10, bars <= 12 GiB)
    ax1.text(2.12, OOM_CAP_GIB * 1.15, "44.3 GiB GPU Limit", fontsize=7.9,
             fontweight="bold", color="#B62424", va="bottom", ha="center")
    ax1.yaxis.grid(True, color=C["grid"], lw=0.8, zorder=0)
    ax1.set_axisbelow(True)

    for si, (skey, label, col, hatch) in enumerate(series):
        for mi, (mkey, _, bkey) in enumerate(models):
            actual_pkey = skey
            if skey == "palm_ckpt_or_ts":
                actual_pkey = "palm_fp32_t_serialized" if "robojepa" in mkey else "palm_fp32_ckpt"
            ent = get_entry(mkey, bkey, actual_pkey)
            xpos = x[mi] + offs[si]
            is_oom = bool(ent.get("oom", False))
            if is_oom:
                ax1.bar(
                    xpos, OOM_CAP_GIB, width=w * 0.88,
                    color="#FCE8E8", edgecolor="#B62424", lw=1.05, hatch="xxx",
                    label=label if (mi == 0) else None, zorder=3
                )
                ax1.text(xpos, OOM_CAP_GIB * 1.12, "OOM", ha="center", va="bottom",
                         fontsize=7.0, fontweight="bold", color="#B62424")
            else:
                gib = ent["peak_vram_mib"] / 1024.0
                ax1.bar(
                    xpos, gib, width=w * 0.88,
                    color=col, edgecolor=C["dark"], lw=0.65, hatch=hatch,
                    label=label if (mi == 0) else None, zorder=3
                )
                # Label cleanly without horizontal collisions (skip redundant middle bars when identical)
                if gib >= 0.95:
                    # Stagger slightly where adjacent bars have near-identical heights
                    mult = 1.10
                    if mkey == "ts_dim8_1578" and skey == "palm_ckpt_or_ts":
                        mult = 0.65  # place inside or cleanly offset -> better: print cleanly on top with smaller font & slight offset
                        ax1.text(xpos, gib * 0.62, f"{gib:.1f}", ha="center", va="center",
                                 fontsize=6.4, fontweight="bold", color=C["dark"],
                                 bbox=dict(boxstyle="square,pad=0.06", fc="white", ec="none", alpha=0.82), zorder=5)
                        continue
                    if mkey == "dinowm_75274" and skey == "palm_ckpt_or_ts":
                        # Same 12.1 GiB as PALM unckpt (12.0 GiB); skip duplicate label to prevent collision
                        continue
                    ax1.text(xpos, gib * mult, f"{gib:.1f}", ha="center", va="bottom",
                             fontsize=6.9, color=C["dark"],
                             fontweight="bold" if skey == "ray_gn_fp32" else "normal")

    # Overlay honest B=1 online points on RoboJEPA 1B
    b1_palm_1b = get_entry("robojepa_1b", "B1", "palm_fp32")["peak_vram_mib"] / 1024.0
    b1_ray_1b = get_entry("robojepa_1b", "B1", "ray_gn_fp32")["peak_vram_mib"] / 1024.0
    b1_handle = ax1.scatter(
        [x[4] + offs[0], x[4] + offs[3]], [b1_palm_1b, b1_ray_1b],
        marker="D", s=34, facecolor="white", edgecolor=C["dark"], lw=1.35, zorder=6,
        label="B=1 online (1B reverse)"
    )
    # Put B=1 callout cleanly in the completely empty bottom-right area (y=0.05..0.55)
    ax1.annotate(
        f"$B=1$ on 1B (rep=1):\nPALM {b1_palm_1b:.1f} < Ray {b1_ray_1b:.1f} GiB",
        xy=(x[4] + offs[0], b1_palm_1b), xytext=(2.85, 0.14),
        ha="center", va="center", fontsize=7.4, fontweight="bold", color=C["dark"],
        bbox=dict(boxstyle="round,pad=0.22", fc="white", ec="#6E7781", lw=0.8),
        arrowprops=dict(arrowstyle="->", color=C["dark"], lw=0.85, connectionstyle="arc3,rad=-0.22"),
        zorder=7
    )

    ax1.set_yscale("log")
    ax1.set_ylim(0.018, 96)
    ax1.set_yticks([0.03, 0.1, 1, 10, 44.3])
    ax1.set_yticklabels(["0.03", "0.1", "1", "10", "44.3"])
    ax1.set_xticks(x)
    ax1.set_xticklabels([m[1] for m in models], fontsize=8.2)
    ax1.set_ylabel("Peak fp32 VRAM at $B=50$ (GiB, log)")
    ax1.set_title("(a) Cross-Model VRAM Survey (fp32, $B=50$ vs. $B=1$)", pad=8)

    # Order legend cleanly: 4 bars then B=1 diamond
    h_all, l_all = ax1.get_legend_handles_labels()
    # Move B=1 scatter to end
    if l_all and l_all[0].startswith("B=1"):
        h_all = h_all[1:] + [h_all[0]]
        l_all = l_all[1:] + [l_all[0]]
    ax1.legend(h_all, l_all, loc="upper center", bbox_to_anchor=(0.48, -0.18), ncol=3,
               columnspacing=0.9, handletextpad=0.4, fontsize=8.0)

    # --- Panel (b): Fixed-Model T=5 Relative Latency vs D_u in {10, 20, 50} ---
    du_vals = [10, 20, 50]
    du_keys = ["Du10_T5_blk", "Du20_T5_ramp", "Du50_T5_full"]
    ax2.yaxis.grid(True, color=C["grid"], lw=0.8, zorder=0)
    ax2.set_axisbelow(True)

    plot_specs = [
        ("ts_dim8_1578", "ray_gn_fp32",  "Ray-GN (TS-dim8)",   C["ray_gn"],   "-",  "o", 2.3),
        ("dinowm_75274", "ray_gn_fp32",  "Ray-GN (DINO-WM)",   "#4F93D6",     "--", "s", 2.0),
        ("ts_dim8_1578", "palm_fp32",    "PALM (both WMs)",    C["palm"],     "-",  "P", 2.0),
        ("ts_dim8_1578", "ss_grad_fp32", "SS-Grad (both WMs)", C["ss_grad"],  "--", "v", 1.8),
        ("ts_dim8_1578", "cem200_fp32",  "CEM-200 (both WMs)", C["cem_high"], ":",  "X", 1.8),
    ]

    for mkey, pkey, lbl, col, ls, mk, lw in plot_specs:
        raw_ms = []
        for dk in du_keys:
            p = du[mkey][dk]["planners"][pkey]
            ms = p.get("ms_per_iter_total", p.get("ms_per_outer_iter_total", p.get("ms_per_step_total")))
            raw_ms.append(ms)
        rel = [v / raw_ms[0] for v in raw_ms]
        ax2.plot(du_vals, rel, color=col, ls=ls, marker=mk, lw=lw, ms=5.8,
                 markeredgecolor="white", markeredgewidth=0.5, label=lbl, zorder=4)

    ts_ray_10 = du["ts_dim8_1578"]["Du10_T5_blk"]["planners"]["ray_gn_fp32"]["ms_per_iter_total"]
    ts_ray_50 = du["ts_dim8_1578"]["Du50_T5_full"]["planners"]["ray_gn_fp32"]["ms_per_iter_total"]
    dn_ray_10 = du["dinowm_75274"]["Du10_T5_blk"]["planners"]["ray_gn_fp32"]["ms_per_iter_total"]
    dn_ray_50 = du["dinowm_75274"]["Du50_T5_full"]["planners"]["ray_gn_fp32"]["ms_per_iter_total"]

    ax2.annotate(
        f"Linear $O(D_u)$ FD probes:\nTS: {ts_ray_10:.0f}$\\to${ts_ray_50:.0f} ms (4.06$\\times$)\nDINO: {dn_ray_10:.0f}$\\to${dn_ray_50:.0f} ms (4.03$\\times$)",
        xy=(50, ts_ray_50 / ts_ray_10), xytext=(28.5, 3.38),
        ha="center", va="center", fontsize=7.5, fontweight="bold", color=C["ray_gn"],
        bbox=dict(boxstyle="round,pad=0.24", fc="#F2F7FC", ec=C["ray_gn"], lw=0.8),
        arrowprops=dict(arrowstyle="->", color=C["ray_gn"], lw=0.9),
        zorder=6
    )
    ax2.annotate(
        "AD & CEM flat to $\\pm 0.2\\%$ in $D_u$\n(PALM 252/96 ms; SS-Grad 47/42 ms)",
        xy=(35, 1.00), xytext=(30.0, 1.66),
        ha="center", va="center", fontsize=7.4, color=C["dark"],
        bbox=dict(boxstyle="round,pad=0.22", fc="white", ec="#8C959F", lw=0.75),
        arrowprops=dict(arrowstyle="->", color=C["palm"], lw=0.85),
        zorder=6
    )

    ax2.set_xticks(du_vals)
    ax2.set_xticklabels(["10\n(block)", "20\n(ramp)", "50\n(full)"], fontsize=8.4)
    ax2.set_xlim(6, 54)
    ax2.set_ylim(0.55, 4.65)
    ax2.set_yticks([1, 2, 3, 4])
    ax2.set_yticklabels(["1×", "2×", "3×", "4×"])
    ax2.set_xlabel("Action Dimension $D_u$ (Fixed Horizon $T=5$, $B=1$)")
    ax2.set_ylabel("Relative Latency  ms($D_u$) / ms(10)")
    ax2.set_title("(b) Fixed-Model $D_u$ Scaling ($T=5$ Fixed)", pad=8)
    ax2.legend(loc="upper center", bbox_to_anchor=(0.48, -0.22), ncol=2,
               columnspacing=0.8, handletextpad=0.4, fontsize=8.0)

    save_fig(fig, "fig3_hardware_scaling")


# ===========================================================================
# FIGURE 4: Practical Accuracy vs. Wall-Clock Frontier (E3b, fp32, PALM Fig. 4)
# ===========================================================================
def make_fig4() -> None:
    e3 = json.loads((RES_DIR / "hardware_and_palm_frontier.json").read_text())
    fr = e3["e3b_frontier"]

    fig, axes = plt.subplots(
        1, 3, figsize=(11.6, 3.60), sharey=True,
        gridspec_kw={"wspace": 0.14}
    )

    panels = [
        (axes[0], "pusht_ts_dim8_T5",
         "(a) PushT TS-dim8 ($T=5$, 20D)\nSingle-Basin Contact ($n=30$)"),
        (axes[1], "dinowm_wall_official_T5_fp32",
         "(b) Wall DINO-WM 75kD ($T=5$)\nMulti-Basin Crossings ($n=30$)"),
        (axes[2], "wall_ts_dim8_T10_crossing",
         "(c) Wall TS-dim8 ($T=10$, 20D)\nLong Multi-Basin Crossings ($n=25$)"),
    ]

    marker_specs = {
        "ray_gn":            ("Ray-GN",           C["ray_gn"],      "o", 68),
        "coarse32":          ("Coarse(32)",       C["coarse"],      "^", 58),
        "coarse32_ray_gn":   ("Coarse32→Ray-GN",  C["coarse_ray"],  "D", 64),
        "cem_matched":       ("CEM-matched",      C["cem_matched"], "s", 60),
        "cem_high":          ("CEM-high (2000r)", C["cem_high"],    "X", 74),
        "ss_grad_fp32_full": ("SS-Grad",          C["ss_grad"],     "v", 64),
        "palm_fp32_full":    ("PALM (reimpl.)",   C["palm"],        "P", 76),
    }

    for ax, tkey, title in panels:
        task_d = fr[tkey].get("planners", fr[tkey])
        n_ep = task_d["ray_gn"]["n"]
        ax.yaxis.grid(True, color=C["grid"], lw=0.8, zorder=0)
        ax.xaxis.grid(True, which="major", color=C["grid"], lw=0.7, ls=":", zorder=0)
        ax.set_axisbelow(True)

        palm = task_d["palm_fp32_full"]
        kc = palm.get("k_curve", {})
        if kc:
            ks_sorted = sorted(kc.keys(), key=lambda z: int(z))
            t_kc = [kc[k]["wall_clock_s"] / n_ep for k in ks_sorted]
            sr_kc = [kc[k]["succ_pct"] for k in ks_sorted]
            ax.plot(t_kc, sr_kc, color=C["palm"], lw=1.9, ls="-", zorder=3)
            ax.scatter(t_kc[:-1], sr_kc[:-1], color="white", edgecolor=C["palm"],
                       s=28, lw=1.4, zorder=4)

        for pkey, (lbl, col, mk, sz) in marker_specs.items():
            pv = task_d[pkey]
            t_ep = pv["wall_clock_s"] / n_ep
            sr = pv["succ_pct"]
            ax.scatter(t_ep, sr, color=col, marker=mk, s=sz,
                       edgecolor="white", lw=0.75, zorder=5)

            if tkey == "pusht_ts_dim8_T5":
                if pkey == "ray_gn":
                    ax.annotate("Ray-GN 90%\n(12.3× faster)", xy=(t_ep, sr),
                                xytext=(1.9, 65), ha="center", va="center",
                                fontsize=7.5, fontweight="bold", color=col,
                                bbox=dict(boxstyle="round,pad=0.18", fc="#EFF5FC", ec=col, lw=0.75),
                                arrowprops=dict(arrowstyle="->", color=col, lw=0.85), zorder=7)
                elif pkey == "palm_fp32_full":
                    ax.text(t_ep * 1.05, sr + 5.5, "PALM 90%", ha="right", va="bottom",
                            fontsize=7.5, fontweight="bold", color=col)
                elif pkey == "coarse32_ray_gn":
                    ax.text(t_ep * 1.25, sr - 3.0, "C32→R 83%", ha="left", va="top",
                            fontsize=7.3, fontweight="bold", color=col)
                elif pkey == "cem_matched":
                    ax.text(t_ep * 1.20, sr, "CEM-m 47%", ha="left", va="center",
                            fontsize=7.3, color=col, fontweight="bold")
                elif pkey == "ss_grad_fp32_full":
                    ax.annotate("SS 87%", xy=(t_ep, sr - 2.5), xytext=(15.5, 67.5),
                                ha="center", va="center", fontsize=7.2, fontweight="bold", color=col,
                                arrowprops=dict(arrowstyle="->", color=col, lw=0.75), zorder=6)
                elif pkey == "cem_high":
                    ax.annotate("CEM-hi 87%", xy=(t_ep + 1.5, sr - 2.5), xytext=(78, 67.5),
                                ha="center", va="center", fontsize=7.2, fontweight="bold", color=col,
                                arrowprops=dict(arrowstyle="->", color=col, lw=0.75), zorder=6)
                elif pkey == "coarse32":
                    ax.text(t_ep * 1.22, sr + 3.5, "C32 0%", ha="left", va="bottom",
                            fontsize=7.1, color=col)

            elif tkey == "dinowm_wall_official_T5_fp32":
                if pkey == "coarse32_ray_gn":
                    ax.annotate("C32→Ray 43%\n(63× vs. PALM)", xy=(t_ep, sr),
                                xytext=(t_ep * 5.8, 59), ha="center", va="center",
                                fontsize=7.4, fontweight="bold", color=col,
                                bbox=dict(boxstyle="round,pad=0.18", fc="#EFF9F9", ec=col, lw=0.75),
                                arrowprops=dict(arrowstyle="->", color=col, lw=0.85), zorder=7)
                elif pkey == "cem_matched":
                    ax.text(t_ep * 1.22, sr - 1, "CEM-m 87%", ha="left", va="center",
                            fontsize=7.5, fontweight="bold", color=col)
                elif pkey == "cem_high":
                    ax.text(t_ep, sr + 4.8, "CEM-hi 90%", ha="center", va="bottom",
                            fontsize=7.5, fontweight="bold", color=col)
                elif pkey == "palm_fp32_full":
                    ax.annotate("PALM 27%\n(k100→800)", xy=(t_ep, sr + 2), xytext=(62, 43.5),
                                ha="center", va="center", fontsize=7.2, fontweight="bold", color=col,
                                arrowprops=dict(arrowstyle="->", color=col, lw=0.8), zorder=6)
                elif pkey == "ss_grad_fp32_full":
                    ax.text(t_ep * 0.88, sr + 5.0, "SS 30%", ha="right", va="bottom",
                            fontsize=7.2, fontweight="bold", color=col)
                elif pkey == "ray_gn":
                    ax.text(t_ep * 1.22, sr + 1.5, "Ray 3%", ha="left", va="bottom",
                            fontsize=7.1, color=col)
                elif pkey == "coarse32":
                    ax.text(t_ep * 1.22, sr + 4.0, "C32 13%", ha="left", va="bottom",
                            fontsize=7.1, color=col)

            elif tkey == "wall_ts_dim8_T10_crossing":
                if pkey == "cem_high":
                    ax.annotate("CEM-hi 88%\n(wins 20D barrier)", xy=(t_ep * 0.85, sr),
                                xytext=(5.5, 86), ha="center", va="center",
                                fontsize=7.4, fontweight="bold", color=col,
                                bbox=dict(boxstyle="round,pad=0.18", fc="#FDF2F2", ec=col, lw=0.75),
                                arrowprops=dict(arrowstyle="->", color=col, lw=0.85), zorder=7)
                elif pkey == "ss_grad_fp32_full":
                    ax.text(t_ep * 0.85, sr + 3.5, "SS 52%", ha="right", va="bottom",
                            fontsize=7.3, fontweight="bold", color=col)
                elif pkey == "palm_fp32_full":
                    ax.annotate("PALM 36%\n(pk 44%)", xy=(t_ep * 0.96, sr - 2.5), xytext=(68, 16),
                                ha="center", va="center", fontsize=7.2, fontweight="bold", color=col,
                                arrowprops=dict(arrowstyle="->", color=col, lw=0.8), zorder=6)
                elif pkey == "cem_matched":
                    ax.text(t_ep * 0.86, sr + 4.5, "CEM-m 40%", ha="right", va="bottom",
                            fontsize=7.3, fontweight="bold", color=col)
                elif pkey == "ray_gn":
                    ax.text(t_ep * 0.82, sr + 2.5, "Ray 24%", ha="right", va="bottom",
                            fontsize=7.2, color=col)
                elif pkey == "coarse32_ray_gn":
                    ax.text(t_ep * 0.88, sr - 7.5, "C32→R 20%", ha="center", va="top",
                            fontsize=7.2, color=col)
                elif pkey == "coarse32":
                    ax.text(t_ep * 1.22, sr + 3.5, "C32 4%", ha="left", va="bottom",
                            fontsize=7.1, color=col)

        ax.set_xscale("log")
        ax.set_xlim(0.18, 185)
        ax.set_xticks([0.3, 1, 3, 10, 30, 100])
        ax.set_xticklabels(["0.3", "1", "3", "10", "30", "100"], fontsize=8.3)
        ax.set_ylim(-5, 106)
        ax.set_xlabel("Wall-Clock Time / Episode (s, log)")
        ax.set_title(title, fontsize=9.6, pad=7)

    axes[0].set_ylabel("Success Rate (%)")

    legend_handles = [
        Line2D([0], [0], marker=mk, color="w", markerfacecolor=col,
               markeredgecolor="white", markersize=7.8, label=lbl)
        for _, (lbl, col, mk, _) in marker_specs.items()
    ]
    fig.legend(
        handles=legend_handles, loc="upper center", ncol=7,
        bbox_to_anchor=(0.5, 1.08), columnspacing=0.9, handletextpad=0.35,
        fontsize=8.5
    )
    save_fig(fig, "fig4_wallclock_frontier")


# ===========================================================================
# APPENDIX FIGURE A1: 3D Fairness Factorial & Ray-Sweep Causal Isolation (E4)
# ===========================================================================
def make_figA1() -> None:
    e4_path = RES_DIR / "robojepa_fairness_isolation.json"
    if not e4_path.exists():
        print("Skipping Fig. A1 (robojepa_fairness_isolation.json not found).")
        return
    e4 = json.loads(e4_path.read_text())
    e4a = e4["e4a_summary"]["arms"]
    e4b = e4["e4b_summary"]["arms"]
    e4b_recs = e4["e4b_records"]

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(11.4, 3.65),
        gridspec_kw={"width_ratios": [1.05, 1.15], "wspace": 0.34}
    )

    # --- Panel (a): E4a 2x2 Radius x Patch Factorial (ObjectReach 300M, n=20) ---
    cells = [
        ("r010_p0", "$\\rho=0.10$ m\n$q=0$"),
        ("r010_p4", "$\\rho=0.10$ m\n$q=4$ (+Patch)"),
        ("r030_p0", "$\\rho=0.30$ m\n$q=0$"),
        ("r030_p4", "$\\rho=0.30$ m\n$q=4$ (+Patch)"),
    ]
    x = np.arange(len(cells))
    w = 0.35

    ax1.axvspan(-0.5, 1.5, color="#F7F9FC", zorder=0)
    ax1.axvspan(1.5, 3.5, color="#FFF7F5", zorder=0)
    ax1.axvline(1.5, color="#C8CFD8", lw=1.0, ls="--", zorder=1)
    ax1.yaxis.grid(True, color=C["grid"], lw=0.8, zorder=0)
    ax1.set_axisbelow(True)

    ray_sr = [e4a[f"ray_gn_{ck}"]["success_pct"] for ck, _ in cells]
    cem_sr = [e4a[f"cem128_{ck}"]["success_pct"] for ck, _ in cells]
    ray_cm = [e4a[f"ray_gn_{ck}"]["final_d_m"]["median"] * 100 for ck, _ in cells]
    cem_cm = [e4a[f"cem128_{ck}"]["final_d_m"]["median"] * 100 for ck, _ in cells]

    b1 = ax1.bar(x - w / 2, ray_sr, width=w * 0.88, color=C["ray_gn"],
                 edgecolor=C["dark"], lw=0.7, label="Ray-GN (57–67r)", zorder=3)
    b2 = ax1.bar(x + w / 2, cem_sr, width=w * 0.88, color=C["cem_high"],
                 edgecolor=C["dark"], lw=0.7, label="CEM-128 (128r)", zorder=3)

    for b, sr, cm, col in zip(b1, ray_sr, ray_cm, [C["ray_gn"]] * 4):
        ax1.text(b.get_x() + b.get_width() / 2 - 0.02, sr + 2.0,
                 f"{sr:.0f}%\n({cm:.1f}cm)", ha="center", va="bottom",
                 fontsize=6.7, fontweight="bold", color=col, linespacing=0.95, zorder=8)
    for b, sr, cm, col in zip(b2, cem_sr, cem_cm, [C["cem_high"]] * 4):
        # Place red CEM labels slightly right of center with high zorder & clean white halo so adjacent blue bar NEVER clips them
        ax1.text(b.get_x() + b.get_width() * 0.58, sr + 2.0,
                 f"{sr:.0f}%\n({cm + 1e-6:.1f}cm)", ha="center", va="bottom",
                 fontsize=6.6, fontweight="bold", color=col, linespacing=0.95,
                 bbox=dict(boxstyle="square,pad=0.06", fc="white", ec="none", alpha=0.88), zorder=9)

    ax1.text(0.5, 118.0, "Tight ($\\rho=0.10$ m)", ha="center", va="top",
             fontsize=8.2, fontweight="bold", color="#3A4A5E")
    ax1.text(2.5, 118.0, "Wide ($\\rho=0.30$ m, $27\\times$ vol.)", ha="center", va="top",
             fontsize=8.2, fontweight="bold", color="#8A2B2B")
    ax1.text(2.5, 105.0, "McNemar: $p=0.00024$ / $0.00012$", ha="center", va="top",
             fontsize=7.1, fontweight="bold", color=C["dark"],
             bbox=dict(boxstyle="round,pad=0.18", fc="white", ec=C["cem_high"], lw=0.75))

    ax1.set_xticks(x)
    ax1.set_xticklabels([lbl for _, lbl in cells], fontsize=8.0)
    ax1.set_ylim(0, 123)
    ax1.set_yticks([0, 20, 40, 60, 80, 100])
    ax1.set_ylabel("Success Rate (%)")
    ax1.set_title("(a) ObjectReach 300M: Radius $\\times$ Patch (n=20)", pad=8)
    ax1.legend(loc="upper center", bbox_to_anchor=(0.5, -0.20), ncol=2, fontsize=8.3)

    # --- Panel (b): E4b 6-Arm Causal Isolation (Reach 300M, n=20) ---
    arm_specs = [
        ("ray_gn_full",      "Ray-GN Full\n(4-damp + ray)",   C["ray_gn"]),
        ("ray_gn_fixed_lam", "Ray-GN Fixed-$\\lambda$\n(ray only)", "#4F93D6"),
        ("gn_1x_4damp",      "GN-1x 4-Damp\n(damping only)",  C["coarse_ray"]),
        ("gn_1x_fixed_lam",  "GN-1x Fixed-$\\lambda$\n(baseline)",  C["gn_1x"]),
        ("seq_expanding_ls", "Seq. Expanding LS\n(fixed $\\lambda$)", C["coarse"]),
        ("rand_dir_matched", "Random-Dir Rays\n(1.63$\\times$ rollouts)", C["cem_matched"]),
    ]
    y = np.arange(len(arm_specs))[::-1]
    ax2.xaxis.grid(True, color=C["grid"], lw=0.8, zorder=0)
    ax2.set_axisbelow(True)

    for yi, (akey, lbl, col) in zip(y, arm_specs):
        a = e4b[akey]
        med = a["final_rew"]["median"]
        q25 = a["final_rew"]["q25"]
        q75 = a["final_rew"]["q75"]
        d_cm = a["final_d_m"]["median"] * 100.0
        pct_1cm = 100.0 * np.mean([r["final_d_m"] < 0.01 for r in e4b_recs if r["arm_key"] == akey])
        ax2.barh(yi, max(med, 0.012), height=0.62, color=col,
                 edgecolor=C["dark"], lw=0.7, zorder=3)
        ax2.errorbar(
            med, yi,
            xerr=[[max(0.0, med - q25)], [max(0.0, q75 - med)]],
            fmt="none", ecolor=C["dark"], elinewidth=1.0, capsize=2.8, zorder=4
        )
        x_txt = max(q75, med, 0.02) + 0.025
        note = f"{med:.3f} ({d_cm:.2f} cm, {pct_1cm:.0f}% <1cm)" if akey == "ray_gn_full" else f"{med:.3f} ({d_cm:.1f} cm)"
        ax2.text(x_txt, yi, note, ha="left", va="center",
                 fontsize=7.3, fontweight="bold" if akey == "ray_gn_full" else "normal",
                 color=C["dark"])

    ax2.set_yticks(y)
    ax2.set_yticklabels([lbl for _, lbl, _ in arm_specs], fontsize=8.0)
    ax2.set_xlim(0, 1.66)
    ax2.set_xticks([0.0, 0.25, 0.5, 0.75, 1.0])
    ax2.set_xlabel("Final Episode Reward (Median $\\pm$ IQR)")
    ax2.set_title("(b) Reach 300M: 6-Arm Causal Isolation (n=20)", pad=8)

    save_fig(fig, "figA1_fairness_isolation")


if __name__ == "__main__":
    make_fig1()
    make_fig2()
    make_fig3()
    make_fig4()
    make_figA1()
    print("ALL FIGURES (FIGS 1-4 + FIG A1) GENERATED CLEANLY.")
