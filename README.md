# Chiasma — Preregistered Multi-World Testbed for Subgraph Recombination, Clonal Interference, and Mutational Load in Variable-Topology Recurrent Neural Agents

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25014818.svg)](https://doi.org/10.5281/zenodo.25014818)

**Author:** Martin Schweizer · Luminea Research — Independent AI Research ([luminea-research.org](https://luminea-research.org)), Munich, Germany  
**Repository:** [github.com/Luminea-Research/chiasma](https://github.com/Luminea-Research/chiasma) · **Concept DOI (all versions):** [10.5281/zenodo.25014818](https://doi.org/10.5281/zenodo.25014818) (Executable Preregistrations: `10.5281/zenodo.25014819` `v0.1.0`, `10.5281/zenodo.25025145` `v0.1.1`) · **Release:** `1.0.0` · **License:** Apache-2.0 (Code) · CC-BY-4.0 (Data & Manuscripts)

This repository archives the complete frozen PyTorch/CUDA simulation engine, publicly preregistered protocol and SHA-256 manifest, 17-arm $\times$ 50-world $\times$ 3,000-generation holdout datasets (`2,550,000` world-generations), unit tests, and trilingual (English, German, and Chinese) manuscripts for:

> **Chiasma: Subgraph Recombination, Clonal Interference, and Irreversible Mutational Load in Variable-Topology Recurrent Neural Agents** (December 2026).

---

## Key Preregistered Verdict & Findings ($k = 50$ Holdout Worlds `90,001–90,050`, $G_{\text{end}} = 3,000$)

1. **Primary Hypothesis Refuted in Opposite Direction (Truth-Table Row 5 — `REFUTED_RECOMBINATION_LOAD_DOMINATES`):**
   - Measuring single-focal Common-Garden per-episode net metabolic energy ($Y_{\text{CG}}$, charging explicit maintenance per active neuron and synapse), symmetric single-parent spectral Fiedler subgraph crossover ($p_{\text{cx}} = 0.80$) was less destructive than topology- and scale-matched random donor graphs (*Headless-Chicken* control) in **50/50 worlds** ($\Delta\bar{Y}_{\text{CG}} = +0.1872$, $p = 8.88 \times 10^{-16}$), yet significantly **reduced** $Y_{\text{CG}}$ relative to single-parent clonal evolution across smooth (`-0.0924`, $p = 9.77 \times 10^{-9}$), sympatric multi-task (`-0.2411`, $p_{\text{Holm}} = 2.97 \times 10^{-5}$), and four-biome structured habitats (`-0.1987`, $p_{\text{Holm}} = 2.97 \times 10^{-5}$), compressing networks toward smaller, sparser topologies (`4.6` nodes / `12.5` edges in `A07` vs. `14.6` nodes / `77.5` edges in `A03`).
2. **Secondary & Exploratory Mechanistic Findings (With Explicit Caveats):**
   - **Homologous Weight Interpolation ($H_{3a}$):** Functionally matched 50:50 weight averaging (`A11`, `-0.2455`) lagged behind discrete subgraph cutting (`A07`, `-0.3848`) at $G = 500$ before overtaking it after $G \approx 1,000$ ($+0.1393$, $p_{\text{Holm}} = 0.00266$), yet still did not surpass clonal evolution (`A06`, `-0.1860`, exploratory $p = 0.141$).
   - **Nearly Neutral Irreversible Load & Floor Compression ($P_2$):** At $N_e \approx 33$, $U_d = 0.085$, and $s_{\text{ATP}} = 0.0035$ ($N_e s_{\text{ATP}} \approx 0.15 < 1$, $n_0 \ll 1$), defects accumulated at nearly the neutral rate ($k_{\min} \approx 240$, imposing a `57%` ATP foraging loss) and compressed both modes onto the minimal-foraging floor (`-0.4625` vs. `-0.4624`; `0/50` sexual vs. `5/50` clonal world extinctions, two-sided Fisher exact $p = 0.056$, n.s.).
   - **Mate Choice, Commons Overgrazing, and Male Cost ($H_{3b}, H_{3c}$):** Under observable mate choice with identical 50:50 random offspring sex assignment, `A14` had fewer extinctions than non-recombining `A13` (`1/50` vs. `27/50`, $p_{\text{Holm}} = 0.0498$), but the contrast is confounded by per-parent contribution accounting (`12` vs. `6` pairings) and surviving `A13` worlds achieved higher $Y_{\text{CG}}$ (`-0.1114` vs. `-0.4246`, $p = 3.27 \times 10^{-5}$). Imposing the twofold cost of males at $f_0 = 2.60$ (`A15`) mechanically reduced recruitment below replacement (`50/50` collapse).
   - **Three-Factor Local Hebbian Plasticity ($H_4$):** Clonal evolution with heritable decay-bounded Hebbian plasticity (`A16`, `-0.1050 ± 0.2454`, evaluated at $\Delta W^{\text{fast}} = 0$) achieved the highest numeric `E2` mean (`+0.0811` over `A06`, `30/50` wins), without reaching statistical significance at $k = 50$ ($p_{\text{Holm}} = 0.363$).

---

## Frozen Executable Preregistration Guarantee

All `15` simulation and statistical evaluation Python files listed in [`SHA256SUMS.txt`](SHA256SUMS.txt) remain **bit-for-bit identical** between the pre-holdout Zenodo archive (`v0.1.1-preregistration`, [`10.5281/zenodo.25025145`](https://doi.org/10.5281/zenodo.25025145)) and this `v1.0.0` release.

---

## Repository Structure

```text
├── CITATION.cff                         # Citation metadata (CFF 1.2.0)
├── LICENSE                              # Apache-2.0 (Code) & CC-BY-4.0 (Data & Manuscripts)
├── PREREGISTRATION.md                   # Frozen pre-holdout protocol & 6-row Truth Table
├── PREREGISTRATION_UNLOCK.json          # Zenodo preregistration DOI unlock certificate
├── SHA256SUMS.txt                       # Frozen SHA-256 manifest (15/15 .py files verified)
├── pyproject.toml                       # Python 3.11+ package specification
├── chiasma/                             # Core PyTorch/CUDA variable-topology package
│   ├── config.py                        # Disjoint seed partitions & 17-arm specification
│   ├── governor.py                      # NVML thermal & VRAM safety governor
│   ├── neural/topology_net.py           # Masked recurrent net, 3-factor Hebb & node duplication
│   ├── evolution/operators.py           # Fiedler cut, homologous blend, Headless-Chicken & demography
│   ├── world/arena.py                   # Vectorized E0/E1/E2 arenas & isolated Common-Garden assay
│   └── simulation.py                    # Generational loop & atomic checkpointing
├── scripts/                             # Frozen preregistered calibration, holdout & evaluation runners
├── tests/test_stage1_invariances.py     # 7 mathematical invariance & Truth-Table unit test suites
├── tools/                               # Post-holdout CPU verification, SVG figure & HTML/PDF builders
├── results/                             # Blind Stage-2 pilot & full 17-arm k=50 Holdout JSON datasets
└── publication/                         # PAPER_EN, PAPER_DE & PAPER_ZH (.md, .html, .pdf) + 9 SVGs
```

---

## Quick Verification (`< 5 s`, CPU Only, Zero API Keys Required)

```bash
python tools/verify_v4_paper_results.py
python -m unittest discover -s tests -v
```
