#!/usr/bin/env python3
"""
Thermodynamic verification, Hess's-law audit, dataset export, and publication-grade
vector figure generation for:
  Pirolo (2026), "Hemilabile Pendant-Arm Activation and Spring-Loaded Ring Recoil
  in an Earth-Abundant Iron Dithiadiaza Hydride for Aqueous Carbon Dioxide Reduction
  and Rhodium-Free Coenzyme Regeneration" (v1.0).

License: PolyForm Noncommercial License 1.0.0
Author: Andrés Sebastián Pirolo (ORCID: 0009-0004-3899-1222)
"""

import csv
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

OUT_DIR = Path("/working_dir/c_0d2dcf4f4d376125/artifacts/file_generation/ttl=63d/intermediate")
OUT_DIR.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------
# 1. VERIFIED H100 GPU4PySCF EXPLICIT-AQUA DATASET (19 CONVERGED STATES)
# ---------------------------------------------------------------------------
DATASET = {
    "metadata": {
        "title": (
            "Hemilabile Pendant-Arm Activation and Spring-Loaded Ring Recoil in an "
            "Earth-Abundant Iron Dithiadiaza Hydride for Aqueous Carbon Dioxide Reduction "
            "and Rhodium-Free Coenzyme Regeneration"
        ),
        "author": "Andrés Sebastián Pirolo",
        "orcid": "0009-0004-3899-1222",
        "email": "lctrnc1@gmail.com",
        "version": "1.0",
        "date": "2026-11-30",
        "concept_doi": "10.5281/zenodo.24694302",
        "cross_paper_dois": {
            "fe_nsns2a_her": "10.5281/zenodo.24635752",
            "coenzyme_pareto": "10.5281/zenodo.24647394",
        },
        "protocol": {
            "geometry": "GFN2/GFN1-xTB with ALPB(H2O) implicit solvation",
            "dft_single_points": "GPU4PySCF (NVIDIA H100), PBE and B3LYP / def2-SVP (def2-ECP on Rh) / C-PCM(Water)",
            "converged_states": 19,
            "units_energy": "kcal/mol",
            "units_distance": "Angstrom",
        },
        "license_code_data": "PolyForm Noncommercial License 1.0.0",
        "license_manuscript": "CC BY-NC-ND 4.0",
    },
    "reference_reaction": {
        "equation": "HCOO- + MNA+ -> CO2 + MNAH",
        "dG_B3LYP": -17.14,
        "dG_PBE": -19.82,
    },
    "catalysts": [
        {
            "id": "CpRh_bpy",
            "label": "[Cp*Rh(bpy)(H)]+",
            "short_label": "Cp*Rh(bpy)",
            "product": "[Cp*Rh(bpy)(H2O)]2+",
            "regime": "Precious-metal benchmark",
            "M_H": 1.531,
            "M_OH2": 2.34,
            "H2O_bind_B3LYP": -5.61,
            "dG_CO2_naked_B3LYP": 27.72,
            "dG_CO2_B3LYP": 22.11,
            "dG_CO2_PBE": 24.18,
            "dG_NADH_B3LYP": 4.96,
            "dG_NADH_PBE": 4.35,
            "Fe_N_hydride": None,
            "Fe_N_product": None,
            "Fe_S_hydride": None,
            "Fe_S_product": None,
            "Fe_O1_hydride": None,
            "Fe_O1_product": None,
            "mechanism": "External H2O coordination (16e- -> 18e-)",
        },
        {
            "id": "Fe_14aneN2S2",
            "label": "[Fe(14aneN2S2)(H)]+",
            "short_label": "Fe(14aneN2S2)",
            "product": "[Fe(14aneN2S2)(H2O)]2+",
            "regime": "No-arm N2S2 control",
            "M_H": 1.480,
            "M_OH2": 2.11,
            "H2O_bind_B3LYP": -34.94,
            "dG_CO2_naked_B3LYP": 41.89,
            "dG_CO2_B3LYP": 6.95,
            "dG_CO2_PBE": 15.10,
            "dG_NADH_B3LYP": -10.19,
            "dG_NADH_PBE": -4.72,
            "Fe_N_hydride": None,
            "Fe_N_product": None,
            "Fe_S_hydride": None,
            "Fe_S_product": None,
            "Fe_O1_hydride": None,
            "Fe_O1_product": None,
            "mechanism": "Strong explicit H2O capture (-34.94 kcal/mol)",
        },
        {
            "id": "Fe_H2NSNS2A",
            "label": "[Fe(H2NSNS2A)(H)]+",
            "short_label": "Fe(H2NSNS2A)\n(pH < 5)",
            "product": "[Fe(H2NSNS2A)]2+",
            "regime": "Protonated arms (pH < 5)",
            "M_H": 1.473,
            "M_OH2": None,
            "H2O_bind_B3LYP": None,
            "dG_CO2_naked_B3LYP": None,
            "dG_CO2_B3LYP": -8.11,
            "dG_CO2_PBE": -7.02,
            "dG_NADH_B3LYP": -25.25,
            "dG_NADH_PBE": -26.85,
            "Fe_N_hydride": 2.57,
            "Fe_N_product": 2.00,
            "Fe_S_hydride": 2.24,
            "Fe_S_product": 2.27,
            "Fe_O1_hydride": 4.04,
            "Fe_O1_product": 2.10,
            "mechanism": "Hemilabile -COOH pendant-arm clamp (Fe-O1: 4.04 -> 2.10 A)",
        },
        {
            "id": "Fe_NSNS2A",
            "label": "[Fe(NSNS2A)(H)]-",
            "short_label": "Fe(NSNS2A)\n(pH > 7)",
            "product": "[Fe(NSNS2A)]0",
            "regime": "Deprotonated arms (pH > 7)",
            "M_H": 1.448,
            "M_OH2": None,
            "H2O_bind_B3LYP": None,
            "dG_CO2_naked_B3LYP": None,
            "dG_CO2_B3LYP": -15.59,
            "dG_CO2_PBE": -12.19,
            "dG_NADH_B3LYP": -32.74,
            "dG_NADH_PBE": -32.02,
            "Fe_N_hydride": 2.74,
            "Fe_N_product": 1.99,
            "Fe_S_hydride": 2.21,
            "Fe_S_product": 2.23,
            "Fe_O1_hydride": 4.46,
            "Fe_O1_product": 4.61,
            "mechanism": "Spring-loaded ring recoil (Fe-N: 2.74 -> 1.99 A)",
        },
        {
            "id": "Fe_cyclam",
            "label": "[Fe(cyclam)(H)]+",
            "short_label": "Fe(cyclam)",
            "product": "[Fe(cyclam)(H2O)]2+",
            "regime": "All-hard N4 control",
            "M_H": 1.481,
            "M_OH2": 2.07,
            "H2O_bind_B3LYP": -18.22,
            "dG_CO2_naked_B3LYP": -4.72,
            "dG_CO2_B3LYP": -22.94,
            "dG_CO2_PBE": -16.11,
            "dG_NADH_B3LYP": -40.09,
            "dG_NADH_PBE": -35.93,
            "Fe_N_hydride": None,
            "Fe_N_product": None,
            "Fe_S_hydride": None,
            "Fe_S_product": None,
            "Fe_O1_hydride": None,
            "Fe_O1_product": None,
            "mechanism": "Hard N4 aqua capture (-18.22 kcal/mol); over-hydridic",
        },
    ],
    "coenzyme_bridge_Fe_NSNS2A_B3LYP": [
        {"acceptor": "CO2 -> HCOO-", "family": "Carbon substrate", "dG_B3LYP": -15.59, "rel_to_MNA": +17.15},
        {"acceptor": "Lumiflavin (LF -> LFH-)", "family": "N5 Flavin", "dG_B3LYP": -27.13, "rel_to_MNA": +5.61},
        {"acceptor": "pOMe-BNA+ -> pOMe-BNAH", "family": "Pareto mNAD+", "dG_B3LYP": -31.89, "rel_to_MNA": +0.85},
        {"acceptor": "MNA+ -> MNAH", "family": "Reference mNAD+", "dG_B3LYP": -32.74, "rel_to_MNA": 0.00},
        {"acceptor": "CSNH2-BNA+ -> CSNH2-BNAH", "family": "Pareto mNAD+ (top)", "dG_B3LYP": -34.73, "rel_to_MNA": -1.99},
    ],
}

# ---------------------------------------------------------------------------
# 2. PROGRAMMATIC AUDIT & STATISTICAL VERIFICATION
# ---------------------------------------------------------------------------
ref_b3 = DATASET["reference_reaction"]["dG_B3LYP"]
ref_pbe = DATASET["reference_reaction"]["dG_PBE"]

b3_vals, pbe_vals = [], []
hess_errors_b3, hess_errors_pbe = [], []

for c in DATASET["catalysts"]:
    diff_b3 = c["dG_NADH_B3LYP"] - c["dG_CO2_B3LYP"]
    diff_pbe = c["dG_NADH_PBE"] - c["dG_CO2_PBE"]
    hess_errors_b3.append(abs(diff_b3 - ref_b3))
    hess_errors_pbe.append(abs(diff_pbe - ref_pbe))
    b3_vals.extend([c["dG_CO2_B3LYP"], c["dG_NADH_B3LYP"]])
    pbe_vals.extend([c["dG_CO2_PBE"], c["dG_NADH_PBE"]])

assert max(hess_errors_b3) <= 0.015
assert max(hess_errors_pbe) <= 0.015

b3_arr = np.array(b3_vals)
pbe_arr = np.array(pbe_vals)
r_corr = float(np.corrcoef(b3_arr, pbe_arr)[0, 1])
slope, intercept = [float(x) for x in np.polyfit(b3_arr, pbe_arr, 1)]
mae = float(np.mean(np.abs(pbe_arr - b3_arr)))
rmsd = float(np.sqrt(np.mean((pbe_arr - b3_arr) ** 2)))

DATASET["audit_statistics"] = {
    "max_hess_residual_B3LYP_kcal_mol": round(max(hess_errors_b3), 4),
    "max_hess_residual_PBE_kcal_mol": round(max(hess_errors_pbe), 4),
    "cross_functional_n_pairs": len(b3_vals),
    "pearson_r_B3LYP_vs_PBE": round(r_corr, 4),
    "r_squared_B3LYP_vs_PBE": round(r_corr ** 2, 4),
    "linear_fit_slope": round(slope, 4),
    "linear_fit_intercept_kcal_mol": round(intercept, 4),
    "mae_PBE_vs_B3LYP_kcal_mol": round(mae, 2),
    "rmsd_PBE_vs_B3LYP_kcal_mol": round(rmsd, 2),
    "pH_switch_dG_B3LYP_kcal_mol": round(-15.59 - (-8.11), 2),
    "pH_switch_dG_PBE_kcal_mol": round(-12.19 - (-7.02), 2),
    "arm_activation_vs_14aneN2S2_prot_B3LYP": round(-8.11 - 6.95, 2),
    "arm_activation_vs_14aneN2S2_deprot_B3LYP": round(-15.59 - 6.95, 2),
}

with open(OUT_DIR / "explicit_aqua_dataset.json", "w", encoding="utf-8") as f:
    json.dump(DATASET, f, indent=2, ensure_ascii=False)

with open(OUT_DIR / "explicit_aqua_summary.csv", "w", newline="", encoding="utf-8") as f:
    writer = csv.writer(f)
    writer.writerow([
        "catalyst_id", "hydride_state", "product_state", "regime",
        "M_H_Angstrom", "M_OH2_Angstrom", "H2O_bind_B3LYP_kcal_mol",
        "dG_CO2_B3LYP_kcal_mol", "dG_CO2_PBE_kcal_mol",
        "dG_NADH_B3LYP_kcal_mol", "dG_NADH_PBE_kcal_mol",
        "Fe_N_hydride_A", "Fe_N_product_A", "Fe_S_hydride_A", "Fe_S_product_A",
        "Fe_O1_hydride_A", "Fe_O1_product_A", "mechanism"
    ])
    for c in DATASET["catalysts"]:
        writer.writerow([
            c["id"], c["label"], c["product"], c["regime"],
            c["M_H"], c["M_OH2"], c["H2O_bind_B3LYP"],
            c["dG_CO2_B3LYP"], c["dG_CO2_PBE"],
            c["dG_NADH_B3LYP"], c["dG_NADH_PBE"],
            c["Fe_N_hydride"], c["Fe_N_product"], c["Fe_S_hydride"], c["Fe_S_product"],
            c["Fe_O1_hydride"], c["Fe_O1_product"], c["mechanism"]
        ])

with open(OUT_DIR / "coenzyme_bridge_matrix.csv", "w", newline="", encoding="utf-8") as f:
    writer = csv.writer(f)
    writer.writerow(["acceptor", "family", "dG_Fe_NSNS2A_B3LYP_kcal_mol", "rel_to_MNA_kcal_mol"])
    for row in DATASET["coenzyme_bridge_Fe_NSNS2A_B3LYP"]:
        writer.writerow([row["acceptor"], row["family"], row["dG_B3LYP"], row["rel_to_MNA"]])

# ---------------------------------------------------------------------------
# 3. PUBLICATION-GRADE MATPLOTLIB STYLE
# ---------------------------------------------------------------------------
plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["DejaVu Serif", "Liberation Serif", "Times New Roman"],
    "mathtext.fontset": "stix",
    "axes.edgecolor": "#334155",
    "axes.linewidth": 0.9,
    "axes.labelcolor": "#0F172A",
    "xtick.color": "#1E293B",
    "ytick.color": "#1E293B",
    "text.color": "#0F172A",
    "figure.facecolor": "white",
    "axes.facecolor": "white",
})

NAVY = "#1B365D"
TEAL = "#0F766E"
AMBER = "#B45309"
CRIMSON = "#991B1B"
SLATE = "#475569"
LIGHT_BG = "#F8FAFC"

# ---------------------------------------------------------------------------
# FIGURE 0: GRAPHICAL ABSTRACT (POLISHED ZERO-OVERLAP SPACING)
# ---------------------------------------------------------------------------
fig = plt.figure(figsize=(10.2, 3.55), dpi=300)
gs = fig.add_gridspec(1, 2, width_ratios=[1.08, 1.0], wspace=0.44)

ax_l = fig.add_subplot(gs[0])
ax_l.set_xlim(0, 10)
ax_l.set_ylim(0, 5.5)
ax_l.axis("off")

ax_l.text(
    0.1, 5.32, "Dual-Regime Activation in Aqueous Fe-NSNS2A",
    fontsize=8.9, fontweight="bold", color=NAVY, va="top"
)

box1 = FancyBboxPatch(
    (0.15, 2.82), 9.65, 2.02, boxstyle="round,pad=0.12,rounding_size=0.18",
    facecolor="#EFF6FF", edgecolor=NAVY, linewidth=1.1
)
ax_l.add_patch(box1)
ax_l.text(0.42, 4.56, r"Acidic Regime ($\mathrm{pH} < 5$): Hemilabile $-\mathrm{COOH}$ Clamp",
          fontsize=7.7, fontweight="bold", color=NAVY)
ax_l.text(0.42, 3.94, r"$[\mathrm{Fe(H_2NSNS2A)(H)}]^+ \;\longrightarrow\; [\mathrm{Fe(H_2NSNS2A)}]^{2+} + \mathrm{H}^-$",
          fontsize=8.0, color="#1E293B")
ax_l.text(0.42, 3.34,
          r"$\mathrm{Fe{-}O_1:}\;4.04 \rightarrow 2.10\,\mathrm{\AA}$  |  "
          r"$\mathrm{Fe{-}N:}\;2.57 \rightarrow 2.00\,\mathrm{\AA}$",
          fontsize=7.5, color=SLATE)
ax_l.text(0.42, 2.96,
          r"$\Delta G_{\mathrm{CO_2}} = -8.11\;\mathrm{kcal\,mol^{-1}}$  |  "
          r"$\Delta G_{\mathrm{NADH}} = -25.25\;\mathrm{kcal\,mol^{-1}}$",
          fontsize=7.5, fontweight="bold", color=TEAL)

box2 = FancyBboxPatch(
    (0.15, 0.30), 9.65, 2.10, boxstyle="round,pad=0.12,rounding_size=0.18",
    facecolor="#F0FDFA", edgecolor=TEAL, linewidth=1.15
)
ax_l.add_patch(box2)
ax_l.text(0.42, 2.12, r"Neutral/Alkaline Regime ($\mathrm{pH} > 7$): Spring-Loaded Ring Recoil",
          fontsize=7.5, fontweight="bold", color=TEAL)
ax_l.text(0.42, 1.50, r"$[\mathrm{Fe(NSNS2A)(H)}]^- \;\longrightarrow\; [\mathrm{Fe(NSNS2A)}]^0 + \mathrm{H}^-$",
          fontsize=8.0, color="#1E293B")
ax_l.text(0.42, 0.90,
          r"$\mathrm{Fe{-}N:}\;2.74 \rightarrow 1.99\,\mathrm{\AA}\;(-0.75\,\mathrm{\AA})$  |  "
          r"$\mathrm{Fe{-}O_1:}\;4.46 \rightarrow 4.61\,\mathrm{\AA}$",
          fontsize=7.5, color=SLATE)
ax_l.text(0.42, 0.48,
          r"$\Delta G_{\mathrm{CO_2}} = -15.59$  |  "
          r"$\Delta G_{\mathrm{NADH}} = -32.74$  |  "
          r"$\Delta G_{\mathrm{CSNH_2}} = -34.73\;\mathrm{kcal\,mol^{-1}}$",
          fontsize=7.3, fontweight="bold", color=NAVY)

ax_r = fig.add_subplot(gs[1])
cats_ga = [
    "Cp*Rh(bpy)",
    "Fe(14aneN2S2)",
    "Fe(H2NSNS2A)",
    "Fe(NSNS2A)",
    "Fe(cyclam)",
]
dg_co2_ga = [c["dG_CO2_B3LYP"] for c in DATASET["catalysts"]]
dg_nad_ga = [c["dG_NADH_B3LYP"] for c in DATASET["catalysts"]]
y = np.arange(len(cats_ga))
h = 0.34

ax_r.axvline(0, color="#0F172A", linewidth=0.9, linestyle="-")
ax_r.axvspan(-45, 0, color="#F0FDFA", alpha=0.55, zorder=0)
ax_r.axvspan(0, 29, color="#FEF2F2", alpha=0.45, zorder=0)

ax_r.barh(y - h/2, dg_co2_ga, height=h, color=NAVY, label=r"$\mathrm{CO_2 \rightarrow HCOO^-}$", zorder=3)
ax_r.barh(y + h/2, dg_nad_ga, height=h, color=TEAL, label=r"$\mathrm{MNA^+ \rightarrow MNAH}$", zorder=3)

ax_r.set_yticks(y)
ax_r.set_yticklabels(cats_ga, fontsize=8.0)
ax_r.set_ylim(4.65, -0.88)
ax_r.set_xlim(-45, 29)
ax_r.set_xlabel(r"Explicit-Aqua $\Delta G_{\mathrm{rxn}}$ (B3LYP, $\mathrm{kcal\,mol^{-1}}$)", fontsize=8.2)
ax_r.set_title("Explicit-Aqua Hydride-Transfer Landscape", fontsize=9.2, fontweight="bold", color=NAVY, pad=10)
ax_r.tick_params(axis="x", labelsize=7.6)
ax_r.grid(axis="x", linestyle=":", alpha=0.55, zorder=1)
ax_r.spines["top"].set_visible(False)
ax_r.spines["right"].set_visible(False)

ax_r.text(-42.5, -0.56, "Exergonic", fontsize=7.4, color=TEAL, fontweight="bold")
ax_r.text(8.5, -0.56, "Endergonic", fontsize=7.4, color=CRIMSON, fontweight="bold")
ax_r.legend(loc="lower left", fontsize=7.2, frameon=True, facecolor="white", framealpha=0.92, edgecolor="#CBD5E1")

fig.savefig(OUT_DIR / "fig0_graphical_abstract.pdf", bbox_inches="tight")
fig.savefig(OUT_DIR / "fig0_graphical_abstract.png", dpi=300, bbox_inches="tight")
plt.close(fig)

# ---------------------------------------------------------------------------
# FIGURE 1: EXPLICIT-AQUA THERMODYNAMICS & CROSS-FUNCTIONAL PARITY
# ---------------------------------------------------------------------------
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 4.35), dpi=300, gridspec_kw={"width_ratios": [1.35, 1.0], "wspace": 0.28})

x = np.arange(len(DATASET["catalysts"]))
short_labels = [c["short_label"] for c in DATASET["catalysts"]]
b3_co2 = [c["dG_CO2_B3LYP"] for c in DATASET["catalysts"]]
pbe_co2 = [c["dG_CO2_PBE"] for c in DATASET["catalysts"]]
b3_nad = [c["dG_NADH_B3LYP"] for c in DATASET["catalysts"]]
pbe_nad = [c["dG_NADH_PBE"] for c in DATASET["catalysts"]]

w = 0.19
ax1.axhline(0, color="#0F172A", linewidth=0.9)
ax1.axhspan(-46, 0, color="#F0FDFA", alpha=0.45, zorder=0)

ax1.bar(x - 1.5*w, b3_co2, width=w, color=NAVY, label=r"$\mathrm{CO_2}$ (B3LYP)", zorder=3)
ax1.bar(x - 0.5*w, pbe_co2, width=w, color="#60A5FA", label=r"$\mathrm{CO_2}$ (PBE)", zorder=3)
ax1.bar(x + 0.5*w, b3_nad, width=w, color=TEAL, label=r"$\mathrm{MNA^+}$ (B3LYP)", zorder=3)
ax1.bar(x + 1.5*w, pbe_nad, width=w, color="#5EEAD4", edgecolor=TEAL, linewidth=0.5, label=r"$\mathrm{MNA^+}$ (PBE)", zorder=3)

ax1.scatter([1 - 1.5*w], [41.89], color=CRIMSON, marker="D", s=34, zorder=5, label=r"Naked $16\mathrm{e}^-$ $\mathrm{Fe(14aneN_2S_2)}$")
ax1.annotate(
    r"$\Delta G_{\mathrm{aq}} = -34.94$",
    xy=(1 - 1.5*w, 8.2),
    xytext=(1 - 1.5*w + 0.45, 31.5),
    arrowprops=dict(arrowstyle="->", color=CRIMSON, lw=1.1, ls="--"),
    fontsize=7.6, color=CRIMSON, fontweight="bold"
)
ax1.plot([1 - 1.5*w, 1 - 1.5*w], [6.95, 41.89], color=CRIMSON, lw=1.0, ls=":", zorder=4)

ax1.set_xticks(x)
ax1.set_xticklabels(short_labels, fontsize=7.8)
ax1.set_ylim(-45, 47)
ax1.set_ylabel(r"$\Delta G_{\mathrm{rxn}}$ ($\mathrm{kcal\,mol^{-1}}$)", fontsize=9.0)
ax1.set_title("(a) Explicit-Aqua Hydride-Transfer Free Energies", fontsize=9.5, fontweight="bold", color=NAVY, pad=8)
ax1.grid(axis="y", linestyle=":", alpha=0.55, zorder=1)
ax1.spines["top"].set_visible(False)
ax1.spines["right"].set_visible(False)
ax1.legend(loc="lower left", fontsize=7.1, ncol=2, frameon=True, facecolor="white", edgecolor="#CBD5E1")

lims = [-44, 29]
ax2.plot(lims, lims, color=SLATE, linestyle="--", linewidth=0.95, label="1:1 Parity", zorder=1)
x_fit = np.linspace(-42, 26, 100)
ax2.plot(x_fit, slope * x_fit + intercept, color=AMBER, linewidth=1.2, alpha=0.85,
         label=f"Fit: $y={slope:.2f}x{intercept:+.2f}$", zorder=2)

ax2.scatter(b3_co2, pbe_co2, color=NAVY, s=48, marker="o", zorder=4, label=r"$\mathrm{CO_2 \rightarrow HCOO^-}$")
ax2.scatter(b3_nad, pbe_nad, color=TEAL, s=52, marker="s", zorder=4, label=r"$\mathrm{MNA^+ \rightarrow MNAH}$")
ax2.scatter([ref_b3], [ref_pbe], color=CRIMSON, s=65, marker="*", zorder=5, label=r"Ref: $\mathrm{HCOO^- + MNA^+}$")

ax2.annotate("Fe(NSNS2A)\nCO2", xy=(-15.59, -12.19), xytext=(-14.5, -2.5),
             arrowprops=dict(arrowstyle="->", color=NAVY, lw=0.7), fontsize=7.1, color=NAVY)
ax2.annotate("Fe(NSNS2A)\nMNA+", xy=(-32.74, -32.02), xytext=(-42.5, -21.0),
             arrowprops=dict(arrowstyle="->", color=TEAL, lw=0.7), fontsize=7.1, color=TEAL)
ax2.annotate("Cp*Rh\nCO2", xy=(22.11, 24.18), xytext=(9.5, 23.0),
             arrowprops=dict(arrowstyle="->", color=NAVY, lw=0.7), fontsize=7.1, color=NAVY)

stats_txt = (
    f"$N = 10$ pairs\n"
    f"$r = {r_corr:.4f}$ ($R^2 = {r_corr**2:.4f}$)\n"
    f"$\\mathrm{{MAE}} = {mae:.2f}\\,\\mathrm{{kcal\\,mol^{{-1}}}}$"
)
ax2.text(
    0.04, 0.96, stats_txt, transform=ax2.transAxes,
    va="top", ha="left", fontsize=7.6,
    bbox=dict(boxstyle="round,pad=0.35", facecolor=LIGHT_BG, edgecolor="#CBD5E1", lw=0.8)
)

ax2.set_xlim(lims)
ax2.set_ylim(lims)
ax2.set_xlabel(r"$\Delta G_{\mathrm{B3LYP}}$ ($\mathrm{kcal\,mol^{-1}}$)", fontsize=9.0)
ax2.set_ylabel(r"$\Delta G_{\mathrm{PBE}}$ ($\mathrm{kcal\,mol^{-1}}$)", fontsize=9.0)
ax2.set_title("(b) Cross-Functional Consistency (PBE vs. B3LYP)", fontsize=9.5, fontweight="bold", color=NAVY, pad=8)
ax2.grid(linestyle=":", alpha=0.55)
ax2.spines["top"].set_visible(False)
ax2.spines["right"].set_visible(False)
ax2.legend(loc="lower right", fontsize=6.9, frameon=True, facecolor="white", edgecolor="#CBD5E1")

fig.savefig(OUT_DIR / "fig1_explicit_aqua_thermodynamics.pdf", bbox_inches="tight")
fig.savefig(OUT_DIR / "fig1_explicit_aqua_thermodynamics.png", dpi=300, bbox_inches="tight")
plt.close(fig)

# ---------------------------------------------------------------------------
# FIGURE 2: STRUCTURAL RECOIL / HEMILABILE CLAMP & COENZYME BRIDGE
# ---------------------------------------------------------------------------
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 4.2), dpi=300, gridspec_kw={"width_ratios": [1.08, 1.0], "wspace": 0.30})

metrics = [
    r"$\mathrm{Fe{-}O_1}$ (pH $< 5$)",
    r"$\mathrm{Fe{-}N}$ (pH $< 5$)",
    r"$\mathrm{Fe{-}S}$ (pH $< 5$)",
    r"$\mathrm{Fe{-}O_1}$ (pH $> 7$)",
    r"$\mathrm{Fe{-}N}$ (pH $> 7$)",
    r"$\mathrm{Fe{-}S}$ (pH $> 7$)",
]
d_hyd = [4.04, 2.57, 2.24, 4.46, 2.74, 2.21]
d_prd = [2.10, 2.00, 2.27, 4.61, 1.99, 2.23]
ym = np.arange(len(metrics))

for i in range(len(metrics)):
    delta = d_prd[i] - d_hyd[i]
    col = TEAL if delta < -0.3 else (AMBER if delta > 0.1 else SLATE)
    ax1.plot([d_hyd[i], d_prd[i]], [ym[i], ym[i]], color=col, linewidth=2.2, zorder=2)
    ax1.scatter([d_hyd[i]], [ym[i]], color=NAVY, s=46, zorder=4, label="Hydride state" if i == 0 else None)
    ax1.scatter([d_prd[i]], [ym[i]], color=TEAL, marker="D", s=44, zorder=4, label="Post-hydride state" if i == 0 else None)
    x_mid = max(d_hyd[i], d_prd[i]) + 0.10
    ax1.text(x_mid, ym[i], f"{delta:+.2f} Å", va="center", ha="left", fontsize=7.5,
             fontweight="bold" if abs(delta) >= 0.5 else "normal", color=col)

ax1.axhline(2.5, color="#CBD5E1", linestyle="--", linewidth=0.9)
ax1.text(1.58, 0.08, "Hemilabile\n-COOH clamp", fontsize=7.3, color=NAVY, fontweight="bold", va="top")
ax1.text(1.58, 4.18, "Spring-loaded\nring recoil", fontsize=7.3, color=TEAL, fontweight="bold", va="top")

ax1.set_yticks(ym)
ax1.set_yticklabels(metrics, fontsize=8.0)
ax1.invert_yaxis()
ax1.set_xlim(1.50, 5.45)
ax1.set_xlabel(r"Metal--Ligand Distance ($\mathrm{\AA}$, GFN2-xTB/ALPB)", fontsize=8.8)
ax1.set_title("(a) Geometric Relaxation Upon Hydride Release", fontsize=9.4, fontweight="bold", color=NAVY, pad=8)
ax1.grid(axis="x", linestyle=":", alpha=0.55)
ax1.spines["top"].set_visible(False)
ax1.spines["right"].set_visible(False)
ax1.legend(loc="lower right", fontsize=7.4, frameon=True, facecolor="white", edgecolor="#CBD5E1")

acc_labels = [
    r"$\mathrm{CO_2 \rightarrow HCOO^-}$",
    r"Lumiflavin ($\mathrm{LF}$)",
    r"$\mathrm{pOMe{-}BNA^+}$",
    r"$\mathrm{MNA^+}$ (Ref.)",
    r"$\mathrm{CSNH_2{-}BNA^+}$",
]
acc_vals = [row["dG_B3LYP"] for row in DATASET["coenzyme_bridge_Fe_NSNS2A_B3LYP"]]
acc_colors = [NAVY, AMBER, "#0D9488", TEAL, "#115E59"]
ya = np.arange(len(acc_labels))

ax2.barh(ya, acc_vals, height=0.54, color=acc_colors, zorder=3)
ax2.axvline(0, color="#0F172A", linewidth=0.9)
for i, v in enumerate(acc_vals):
    ax2.text(v - 0.8, ya[i], f"{v:.2f}", va="center", ha="right",
             fontsize=7.8, fontweight="bold", color="white")

ax2.annotate(
    r"Hess offset = $-17.15\;\mathrm{kcal\,mol^{-1}}$",
    xy=(-15.59, 0), xytext=(-36.5, 0.55),
    fontsize=7.2, color=CRIMSON, fontweight="bold",
    bbox=dict(boxstyle="round,pad=0.25", facecolor="#FEF2F2", edgecolor="#FECACA", lw=0.7)
)

ax2.set_yticks(ya)
ax2.set_yticklabels(acc_labels, fontsize=8.0)
ax2.invert_yaxis()
ax2.set_xlim(-39, 2.5)
ax2.set_xlabel(r"$\Delta G_{\mathrm{rxn}}$ from $[\mathrm{Fe(NSNS2A)(H)}]^-$ ($\mathrm{kcal\,mol^{-1}}$)", fontsize=8.5)
ax2.set_title("(b) Cross-Paper Coenzyme Regeneration Bridge", fontsize=9.4, fontweight="bold", color=NAVY, pad=8)
ax2.grid(axis="x", linestyle=":", alpha=0.55, zorder=1)
ax2.spines["top"].set_visible(False)
ax2.spines["right"].set_visible(False)

fig.savefig(OUT_DIR / "fig2_structural_recoil_and_coenzyme_bridge.pdf", bbox_inches="tight")
fig.savefig(OUT_DIR / "fig2_structural_recoil_and_coenzyme_bridge.png", dpi=300, bbox_inches="tight")
plt.close(fig)

print("Polished figures regenerated cleanly.")
