# Project Chiasma (V4) — Public Executable Preregistration Protocol (`v0.1.1-preregistration`)

**Author:** Martin Schweizer  
**Affiliation:** Luminea Research — Independent AI Research, Munich, Germany (`luminea-research.org`)  
**Repository:** `https://github.com/Luminea-Research/chiasma`  
**Initial Preregistration (`v0.1.0-preregistration`):** 2026-12-09 (`10.5281/zenodo.25014819`; Concept DOI `10.5281/zenodo.25014818`)  
**Technical Compute Amendment (`v0.1.1-preregistration`):** 2026-12-09 — Trims zero-padded inactive hidden-node matrix rows (`k_max..63`) during Fiedler eigendecomposition (`operators.py`) and PCIe array transfer so batches stay within cuSOLVER's single-warp `N <= 32` Jacobi kernel, and raises `balanced_overnight` per-process VRAM cap to `90 %` (`governor.py`), **prior to executing any `E1` or `E2` holdout arm (`A03`–`A17`)**. Zero hypotheses, ecological or mutational parameters, seed partitions, or statistical evaluation rules were altered.  
**Locked Holdout Partition:** `HOLDOUT_WORLD_SEEDS = 90,001..90,050` ($k = 50$ independent worlds)

---

## 1. Research Question and Scope

Project Chiasma (V4) tests under which evolutionary and ecological conditions sexual genetic recombination of variable-topology recurrent neural networks increases long-term adaptation relative to clonal single-parent evolution.

To prevent confounding across evolutionary mechanisms, all agents in V4 use an identical, undistorted 14-channel egocentric sensory interface (`obs_dim = 14`) and two-dimensional propulsion/turning actuation (`act_dim = 2`). Individual sensory distortion, active foveation, self-recognition assays, and co-evolved signaling protocols are excluded from V4.

### 1.1 Two-Part Preregistered Thesis

1. **Primary Recombination Thesis:** *In recurrent neural agents evolving variable network topologies within a fixed substrate ceiling ($N_{\text{hid}} = 64$), discrete exchange of functionally matched neural subgraphs increases long-term net metabolic energy adaptation relative to clonal single-parent evolution under specific mutational and selective regimes — exceeding the effect of a density- and weight-matched random structural macromutation ("Headless-Chicken" control, Jones 1995).*
2. **Causal Mechanism Thesis:** *When selection intensity ($k_{\text{tour}} = 3$), per-individual reproductive caps ($\le 6$ offspring), regional migration ($m = 0.06$), and per-offspring mutation rates are held equal across modes, a positive net recombination advantage (relative to the smooth single-task control environment `E0`) arises from (a) combining independently arisen beneficial variants under concurrent clonal interference (`E1` sympatric habitat or `E2` four-biome structured habitat) and/or (b) slowing the accumulation of irreversible deleterious mutations on permanently active transduction loci (`E1-Ratchet`, Haigh 1978). Whether this advantage also outweighs the twofold demographic cost of males under variable population density (`A15`) is evaluated as a separate biological test ($H_{3c}$) rather than a falsifier of the recombination mechanism itself.*

---

## 2. Primary Endpoint and Common-Garden Protocol

- **Fixed Evaluation Horizon:** $G_{\text{end}} = 3,000$ generations (checkpoints recorded every $\Delta G = 100$ generations).
- **Single Primary Endpoint ($Y_{\text{CG}}(G_{\text{end}})$):** Unclipped mean net metabolic energy balance per world at $G_{\text{end}} = 3,000$:
  $$Y_{\text{CG}} = E_{\text{harvest}} - E_{\text{mimic}} - E_{\text{weather}} - E_{\text{basal}} - E_{\text{motor}} - E_{\text{structure}}$$
  where $E_{\text{structure}} = T \cdot (c_V |V_i| + c_E |E_i|)$ charges explicit metabolic maintenance per active hidden neuron ($c_V = 8 \times 10^{-5}$/tick) and active synapse ($c_E = 1.2 \times 10^{-5}$/tick).
- **Standardized Single-Focal Assay:**
  - All three environments (`E0`, `E1`, `E2`) use the same physical net-energy unit without environment-specific denominator rescaling, keeping Difference-of-Differences contrasts (`(A04 - A03) - (A02 - A01)`) on a common scale.
  - At evaluation, fast Hebbian weights are frozen at zero ($\Delta W^{\text{fast}} = 0$). Each surviving individual is tested **independently in an isolated arena** across 12 fixed scenarios (`4` ecological regimes $\times$ `3` stratified placements $\times$ `40` ticks $= 480$ ticks, fixed seed `cg_fixed_suite::777000`) against a standardized frozen neutral background density (`12` reference peers). Modifying peer genomes `1..127` alters focal individual `0`'s score by `0.000000` units (`test_05`).
  - Demographically extinct worlds ($N_w(G_{\text{end}}) = 0$) receive $Y_{\text{CG}} = -E_{\text{birth}} = -1.00$, strictly below any surviving population.
- **Secondary Endpoints:** Normalized trapezoidal area under the curve $\text{AUC}_{\text{CG}}$ across $G \in [0, 3000]$, surviving population size $N_w(G_{\text{end}})$ and world extinction count, active node and edge counts $(|V|, |E|)$, degree-preserving Maslov–Sneppen null-normalized Newman modularity $z$-score ($z_Q$), effective population size $N_e$, crossover size diagnostics $(\Delta |V|, \Delta |E|)$, capacity-ceiling hit rate, and least-loaded active ratchet class $k_{\min}$.

---

## 3. Composite Intersection-Union Gatekeepers and Ordered 6-Row Truth Table

The two primary causal tests are specified as one-sided composite **Intersection-Union Tests (IUT, Berger 1982)** over paired Wilcoxon signed-rank tests across $k = 50$ holdout worlds (`alternative="greater"`). Under the IUT principle, rejecting the union null requires every component contrast to be positive, yielding composite $p$-value $p_{\text{IUT}} = \max_j p_j$ without internal multiplicity inflation. Family-wise Type-I error across the two gatekeepers ($m_{\text{gate}} = 2$) is controlled at $\alpha = 0.05$ via step-down Holm–Bonferroni:

- **Gatekeeper $P_1$ (Sympatric Fisher–Muller Gain):**
  $$p_{P_1} = \max\Big(p(\text{A04} > \text{A03}),\; p\big((\text{A04}-\text{A03}) > (\text{A02}-\text{A01})\big),\; p(\text{A04} > \text{A05}_{\text{HC}})\Big)$$
- **Gatekeeper $P_2$ (Muller's Ratchet Net-Energy Protection):**
  $$p_{P_2} = \max\Big(p(\text{A09} > \text{A08}),\; p\big((\text{A09}-\text{A08}) > (\text{A04}-\text{A03})\big)\Big)$$

### 3.1 Monte-Carlo Power and Blind TOST Bound (Verified Prior to Registration)

- **Sample Size & Conjunctive Power ($k = 50$ worlds):** Across `4,000` Monte-Carlo realizations accounting for the shared variance-covariance structure of the paired arms (`scripts/run_stage2_blind_pilot.py`), global null family-wise error is $\text{FWER} = 0.0095 \le 0.05$. At the smallest effect size of interest ($\text{SESOI } d_z = 0.42$ on the Difference-of-Differences bottleneck contrast), conjunctive power is **$87.9\,\%$ for $P_1$**, **$88.1\,\%$ for $P_2$**, and **$99.2\,\%$ for passing at least one gatekeeper** ($72.2\,\%$, $75.6\,\%$, and $93.8\,\%$ at single-pair $d_z = 0.50$).
- **Descriptive `E0` TOST Bound:** Derived strictly from the blind clonal `E0` pilot standard deviation ($\hat{\sigma}_{E_0,\text{pilot}} = 0.05055$): $\Delta_{\text{eq}} = \pm 0.42 \times \hat{\sigma}_{E_0,\text{pilot}} = \mathbf{\pm 0.02123}$ net-energy units.

### 3.2 Ordered, Mutually Exclusive 6-Row Decision Rule

`scripts/evaluate_preregistered_truth_table.py` evaluates Rows 1 through 6 in strict order; the first satisfied row determines the study verdict:

| Priority | Mutually Exclusive Condition (First Matching Row Applies) | Study Verdict |
| :---: | :--- | :--- |
| **1** | $p_{\text{Holm}}(P_1) < 0.05$ **and** $p_{\text{Holm}}(P_2) < 0.05$ | **Fully Confirmed** (both sympatric Fisher–Muller innovation and Ratchet protection on $Y_{\text{CG}}$ demonstrated) |
| **2** | $p_{\text{Holm}}(P_1) < 0.05$ and $p_{\text{Holm}}(P_2) \ge 0.05$ | **Partially Confirmed — Combinatorial Innovation (Fisher–Muller) Only** |
| **3** | $p_{\text{Holm}}(P_2) < 0.05$ and $p_{\text{Holm}}(P_1) \ge 0.05$ | **Partially Confirmed — Mutational-Load Protection (Muller's Ratchet) Only** |
| **4** | Neither $P_1$ nor $P_2$ passes, but $\max\big(p(\text{A07}>\text{A06}), p((\text{A07}-\text{A06})>(\text{A04}-\text{A03}))\big) < 0.025$ | **Restricted Confirmation — Spatial Population Hybridization Only** |
| **5** | Rows 1–4 not met, and at least one two-sided contrast among (`A04−A03`, `A09−A08`, `A07−A06`) is Holm-adjusted ($m=3$) significantly **negative** ($p_{\text{Holm}} < 0.05$) | **Refuted (Opposite Direction) — Recombination Load Impairs Adaptation** |
| **6** | All remaining outcomes (descriptive paired Wilcoxon TOST in `E0` within $\pm 0.02123$ reported alongside) | **Null Result — V4 Thesis Not Confirmed** |

*Mandatory Disclosure Rule:* Any primary contrast (`A04−A03`, `A09−A08`, `A07−A06`) that is significantly negative ($p_{\text{Holm}, m=3} < 0.05$, two-sided) is explicitly flagged in the verdict output even if the other gatekeeper succeeds.

### 3.3 Secondary Preregistered Holm–Bonferroni Families (Two-Sided, $\alpha = 0.05$)

- **Family $H_{3a}$ (Crossover Operator Decomposition, $m = 2$):** `A07 vs A10` (effect of 1-pass functional node matching $\pi$) and `A07 vs A11` (discrete subgraph transfer vs. homologous 50:50 weight blending).
- **Family $H_{3b}$ (Anisogamy and Observable Mate Choice, $m = 2$):** `A14 vs A12` (observable mate choice vs. random local mating at `1×` demographic parity) and `A14 vs A13` (recombination vs. 50/50 parental cloning under identical mate choice).
- **Single Contrast $H_{3c}$ (Twofold Demographic Cost of Males, $m = 1$):** `A15 vs A06` under dynamic Beverton–Holt demography where only females bear clutches at single-bearer fecundity $f_0$.
- **Family $H_4$ (Three-Factor Hebbian Baldwin Assimilation, $m = 3$):** `A16 vs A06` (clonal), `A17 vs A07` (recombining), and interaction `(A17 − A07) − (A16 − A06)` evaluated on innate genetic competence ($\Delta W^{\text{fast}} = 0$).

---

## 4. Complete 17-Arm Experimental Matrix ($k = 50$ Holdout Worlds, $G_{\text{end}} = 3,000$)

All arms share identical tournament selection ($k_{\text{tour}} = 3$ for clonal parents and both sexual parents), per-individual reproductive cap ($\le 6$ offspring/generation), 4-cell local spatial density (`32` slots and `12` resource patches per `12×12` habitat cell), synaptic conductance bound ($|w| \le 2.50$), and per-offspring mutation rates (`p_weight = 0.75`, $\sigma_w = 0.085$, `p_add_edge = 0.12`, `p_prune_edge = 0.12`, `p_dup_node = 0.045`, `p_deact_node = 0.030`).

| Arm ID | Env. | Mutational Load | Reproduction & Pairing Mode ($p_{\text{cx}} = 0.80$ in crossover arms) | Hebb | Isolated Causal Role |
| :--- | :---: | :---: | :--- | :---: | :--- |
| `A01_E0_clonal` | `E0` | Symmetric | Clonal (panmictic dispersal across 4 uniform cells) | Off | Smooth unimodal clonal baseline |
| `A02_E0_recomb` | `E0` | Symmetric | Aligned Fiedler subgraph crossover (isogamous, random pairing) | Off | Smooth negative control & DiD baseline |
| `A03_E1_clonal` | `E1` | Symmetric | Clonal (panmictic dispersal across 4 uniform multi-task cells) | Off | Sympatric clonal interference baseline |
| `A04_E1_recomb` | `E1` | Symmetric | Aligned Fiedler subgraph crossover (isogamous, panmictic pairing) | Off | **Gatekeeper $P_1$: Sympatric Fisher–Muller** |
| `A05_E1_headless` | `E1` | Symmetric | Aligned Fiedler crossover with density-/scale-matched random genome | Off | **Headless-Chicken macromutation control** |
| `A06_E2_clonal` | `E2` | Symmetric | Clonal (4 specialized biomes, pre-reproduction ring migration $m = 0.06$) | Off | Spatially structured clonal baseline |
| `A07_E2_recomb` | `E2` | Symmetric | Aligned Fiedler subgraph crossover (local biome pairing, $m = 0.06$) | Off | Structured recombination at equal gene flow |
| `A08_E1_rat_clonal` | `E1` | **Haigh ($L=64$)** | Clonal (`U = 0.085`, $s_{\text{sig}} = 0.012$, $s_{\text{ATP}} = 0.0035$, extinction allowed) | Off | Clonal ratchet accumulation & meltdown |
| `A09_E1_rat_recomb` | `E1` | **Haigh ($L=64$)** | Aligned Fiedler crossover + 50:50 Mendelian subunit segregation | Off | **Gatekeeper $P_2$: Ratchet Net-Energy protection** |
| `A10_E2_unaligned` | `E2` | Symmetric | Unaligned index-cut subgraph crossover (no functional matching $\pi$) | Off | $H_{3a}$: Contribution of functional matching |
| `A11_E2_blend` | `E2` | Symmetric | Functionally matched 50:50 homologous weight averaging | Off | $H_{3a}$: Discrete module transfer vs. blending |
| `A12_E2_aniso_rnd` | `E2` | Symmetric | Female $\times$ Male random local pairing + crossover (`1×` fecundity parity) | Off | $H_{3b}$: Anisogamous baseline without mate choice |
| `A13_E2_mate_nosex` | `E2` | Symmetric | Female $\times$ Male observable mate choice (`1×`), 50/50 maternal/paternal clone | Off | $H_{3b}$: Mate choice without recombination |
| `A14_E2_mate_1x` | `E2` | Symmetric | Female $\times$ Male observable mate choice + crossover (`1×` fecundity parity) | Off | $H_{3b}$: Combined mate choice & recombination |
| `A15_E2_mate_2x` | `E2` | Symmetric | Female $\times$ Male observable mate choice + crossover (**`2×` cost of males**) | Off | $H_{3c}$: Net performance under `2×` male cost |
| `A16_E2_hebb_clonal` | `E2` | Symmetric | Clonal + heritable decay-bounded 3-factor local Hebbian plasticity | **On** | $H_4$: Clonal plasticity baseline |
| `A17_E2_hebb_recomb` | `E2` | Symmetric | Aligned Fiedler crossover + heritable 3-factor local Hebbian plasticity | **On** | $H_4$: Recombining Baldwin assimilation |

---

## 5. Mathematical Operator Specifications and Stage-2 Blind Calibration Summary

1. **Exact Recurrent and Three-Factor Hebbian Node-Duplication Invariance (`test_02`):** Duplicating active node $u \to (u, u')$ copies incoming weights and $\eta^{\text{in}}, \eta_{*,u}^{\text{hh}}$, halves outgoing weights and $\eta_{u,*}^{\text{hh}}, \eta_{u,*}^{\text{out}}$, and sets all four self-recurrent entries $(a, b) \in \{u, u'\}^2$ to $\frac{1}{2} w_{uu}^{\text{old}}$ and $\frac{1}{2} \eta_{uu}^{\text{old}}$ (since exactly two links enter $u$ and two enter $u'$). Under decay-bounded fast weights ($\gamma_w = 0.92$, without per-edge hard clipping), $\max_{t \le 32} \|y^{\text{dup}}(t) - y^{\text{orig}}(t)\|_\infty < 10^{-6}$.
2. **Deterministic Single-Parent Fiedler Partition and Edge Conservation (`test_03`):** Active hidden nodes in Parent 1 are partitioned by the Fiedler eigenvector $\psi_2$ of the symmetric normalized coupling Laplacian (with $10^{-5} u/H$ diagonal tie-breaking and lowest-active-node sign anchoring) and mapped to Parent 2 via 1-to-1 greedy functional signature matching $\pi$ (combining 16-step temporal trace, incoming sensory profile, direct motor weights $W_{\text{out}}$, and two-step interneuron projection $W_{\text{hh}} W_{\text{out}}$). Pre-coin-flip symmetric capacity guarding and `Bernoulli(0.5)` donor orientation ensure $\mathbb{E}[|V_{\text{child}}|] = \frac{1}{2}(|V_1| + |V_2|)$, while bijection-prioritized boundary wiring ensures exact expected edge conservation on equal-sized parents.
3. **Zero Structural Back-Mutation on Haigh Subunits (`test_04`):** Irreversible defects hit $L = 64$ permanently active Mendelian I/O transduction subunits (`56` sensory + `8` motor subunits), attenuating channel gain by $(1 - 0.012)^{D_c}$ and metabolic foraging ATP yield by $(1 - 0.0035)^K$. Edge pruning, edge addition, node duplication, and node deactivation alter active load $K$ by strictly zero units ($\mu_{\text{back}} \equiv 0$).
4. **Blind Clonal Calibration (`PILOT_WORLD_SEEDS = 10,001..10,012`, Zero Sexual Runs):**
   - Epistasis-free `E0` yield (`e0_food_yield = 0.038`) aligns $G = 3,000$ clonal net energy across `E0` (`+0.0248`, compact `|V| = 3.2` nodes) and `E2` (`-0.0379`, expanded `|V| = 13.8` nodes; `E1` expands to `|V| = 14.1` nodes), while Haigh load depresses `A08_E1_rat_clonal` to `-0.5653` ($k_{\min} = 270.5$).
   - Empirical single-generation DFE on evolved `E1` clonal populations (`n = 1,040` individuals): $N_e = 32.42$, $U_b = 0.3519$ ($N_e U_b = 11.41$), $\bar{s}_b = 0.1482$, yielding Desai–Fisher clonal-interference parameter $\Gamma_{\text{DF}} = 2 N_e U_b \ln(N_e \bar{s}_b) = \mathbf{35.82 \gg 1.0}$.

---

## 6. German Summary (Kurzfassung der Präregistrierung)

Dieses Dokument friert vor dem erstmaligen Start der gesperrten Holdout-Welten (`90.001..90.050`, $k = 50$) sämtliche Simulationsmodule, die in Stufe 2 ausschließlich an klonalen Linien kalibrierten Parameter (`PILOT_WORLD_SEEDS = 10.001..10.012`), die kryptografischen SHA-256-Prüfsummen (`SHA256SUMS.txt`) sowie das deterministische Auswertungsskript (`scripts/evaluate_preregistered_truth_table.py`) öffentlich zeitgestempelt ein. Geprüft wird über $G_{\text{end}} = 3.000$ Generationen auf einer gemeinsamen physikalischen Netto-Energieskala ($Y_{\text{CG}}$), ob der Austausch funktional zugeordneter neuronaler Teilgraphen unter nachgewiesener klonaler Konkurrenz ($\Gamma_{\text{DF}} = 35{,}82 \gg 1$) und/oder irreversibler Mutationslast ($L = 64$ Mendelsche Transduktions-Untereinheiten, $\mu_{\text{back}} \equiv 0$) die Anpassungsleistung gegenüber klonaler Evolution und gegenüber einer dichte- und gewichtsskalierten Zufalls-Makromutation (`Headless-Chicken`) signifikant steigert.
