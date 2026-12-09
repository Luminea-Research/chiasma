# Project Chiasma (V4)

**Subgraph Recombination, Clonal Interference, and Irreversible Mutational Load in Variable-Topology Recurrent Neural Agents**  
*Luminea Research — Independent AI Research, Munich, Germany (`luminea-research.org`)*

---

## Status: Public Executable Preregistration (`v0.1.0-preregistration`)

This release freezes the complete simulation engine, blind clonal-only calibration report, cryptographic SHA-256 manifest (`SHA256SUMS.txt`), and deterministic statistical evaluation script (`scripts/evaluate_preregistered_truth_table.py`) **prior to executing any of the 50 holdout worlds (`HOLDOUT_WORLD_SEEDS = 90,001..90,050`)**.

- **Protocol & Hypotheses:** See [`PREREGISTRATION.md`](PREREGISTRATION.md)
- **Frozen Source Checksums:** See [`SHA256SUMS.txt`](SHA256SUMS.txt)
- **Blind Clonal Calibration Report (`PILOT_WORLD_SEEDS = 10,001..10,012`):** [`results/blind_pilot_stage2/blind_pilot_report.json`](results/blind_pilot_stage2/blind_pilot_report.json)

### Hardware-Level Holdout Seed Lock

`chiasma/config.py` blocks execution of `HOLDOUT_WORLD_SEEDS` (`90,001..90,050`) unless a `PREREGISTRATION_UNLOCK.json` certificate recording the minted Zenodo preregistration DOI (`10.5281/zenodo.<id>`) is present. Consequently, **zero bytes of `.py` source or statistical analysis code change between `v0.1.0-preregistration` and the post-holdout `v1.0.0` release**.

---

## Repository Structure

- `chiasma/config.py` — Disjoint seed partitions (`10,001..10,012` pilot; `50,001..50,050` validation; `90,001..90,050` holdout), 17 experimental arms (`A01`–`A17`), and immutable `ChiasmaConfig`.
- `chiasma/neural/topology_net.py` — Batched CUDA masked recurrent neural runner (`N_hid <= 64`), bounded decay-regulated three-factor local Hebbian fast weights, function-preserving recurrent node duplication, and single-pass multi-context functional node signatures.
- `chiasma/evolution/operators.py` — Deterministic single-parent Fiedler subgraph partition, homologous node matching, bijection-prioritized boundary edge transfer, `Headless-Chicken` density-matched random partner generator, 64 Mendelian transduction subunits for irreversible mutational load, variable-$N$ Beverton–Holt demography, and Maslov–Sneppen null-model modularity $z$-scores.
- `chiasma/world/arena.py` — Vectorized CUDA ecological arenas (`E0` smooth single-task control, `E1` sympatric multi-task habitat, `E2` four-biome regional habitat) and isolated single-focal-individual Common-Garden evaluator (`4 biomes × 3 placements = 12` episodes).
- `chiasma/governor.py` — Non-invasive OS priority, CPU thread, VRAM fraction, and NVML GPU thermal safety governor.
- `chiasma/simulation.py` — Evolutionary generation loop and atomic crash-recovery checkpointing.
- `scripts/run_stage2_blind_pilot.py` — Clonal-only calibration, empirical DFE / Desai–Fisher diagnostic, and Monte-Carlo IUT power simulation.
- `scripts/run_stage4_holdout.py` — Certificate- and SHA-256-verified runner for the 17-arm $\times$ 50-world $\times$ 3,000-generation holdout experiment.
- `scripts/evaluate_preregistered_truth_table.py` — Frozen statistical evaluator implementing the composite Intersection-Union Gatekeepers ($P_1, P_2$), Holm–Bonferroni family error control, and the ordered 6-row Truth Table.
- `tests/test_stage1_invariances.py` — Seven unit test suites verifying workspace isolation, mathematical operator invariances, checkpoint determinism, and all six Truth-Table branches.

---

## Running Unit Tests & Cryptographic Integrity Verification

```bash
python -m unittest discover -s tests -v
```

## License

- **Source Code:** Apache License 2.0 (`LICENSE`)
- **Documentation & Calibration Data:** Creative Commons Attribution 4.0 International (`CC-BY-4.0`)
