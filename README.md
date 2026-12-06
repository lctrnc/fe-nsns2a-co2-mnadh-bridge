# Hemilabile Pendant-Arm Activation and Spring-Loaded Ring Recoil in an Earth-Abundant Iron Dithiadiaza Hydride for Aqueous CO2 Reduction and Rhodium-Free Coenzyme Regeneration (v1.0)

**Author:** Andrés Sebastián Pirolo (ORCID: `0009-0004-3899-1222`, `lctrnc1@gmail.com`)  
**Version:** 1.0 (November 30, 2026)  
**Concept DOI:** `10.5281/zenodo.24694302`  
**Cross-Paper Bridge:**
- Fe-NSNS2A HER Electrocatalyst: `10.5281/zenodo.24635752`
- Biomimetic Coenzyme Hydricity & Pareto-Breaking mNADH: `10.5281/zenodo.24647394`

## Archive Structure

- `Pirolo2026_Fe_NSNS2A_CO2_mNAD_ExplicitAqua_v1.pdf` — Compiled v1.0 manuscript (standalone Title Page + Graphical Abstract, Deductive Pencil-and-Paper Framework, Explicit-Aqua H100 DFT Results, and Coenzyme Bridge).
- `latex/` — Full LaTeX source (`Pirolo2026_Fe_NSNS2A_CO2_mNAD_ExplicitAqua_v1.tex`) and vector figures (`fig0_graphical_abstract.pdf`, `fig1_explicit_aqua_thermodynamics.pdf`, `fig2_structural_recoil_and_coenzyme_bridge.pdf`).
- `data/` — Machine-readable verified H100 GPU4PySCF explicit-aqua dataset (`explicit_aqua_dataset.json`, `explicit_aqua_summary.csv`, `coenzyme_bridge_matrix.csv`).
- `scripts/` — Reproducible Python 3 Hess's-law verification, cross-functional parity regression, and figure-generation script (`verify_thermodynamics_and_plot.py`).
- `LICENSE.txt` — PolyForm Noncommercial License 1.0.0 (code/data) and CC BY-NC-ND 4.0 (manuscript).
- `DISCLAIMER.txt` — Scientific scope and commercial licensing notice.
- `CITATION.cff` — Machine-readable citation metadata.

## Reproducibility

1. Verify Hess's-law invariance (`<= 0.01 kcal/mol`), cross-functional parity (`r = 0.9868`), and regenerate all vector figures:
   ```bash
   python3 scripts/verify_thermodynamics_and_plot.py
   ```
2. Recompile the PDF from source inside `latex/`:
   ```bash
   cd latex
   pdflatex Pirolo2026_Fe_NSNS2A_CO2_mNAD_ExplicitAqua_v1.tex
   pdflatex Pirolo2026_Fe_NSNS2A_CO2_mNAD_ExplicitAqua_v1.tex
   ```

## Licensing

- **Manuscript (`*.pdf`, `latex/`):** CC BY-NC-ND 4.0.
- **Code, scripts, and datasets (`scripts/`, `data/`):** Strictly **PolyForm Noncommercial License 1.0.0** (<https://polyformproject.org/licenses/noncommercial/1.0.0>). Free solely for academic research, public hospitals, and non-profit entities. Commercial use strictly requires a paid commercial license and written authorization from Andrés Sebastián Pirolo (`lctrnc1@gmail.com`).
