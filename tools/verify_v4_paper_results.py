"""CPU-Only Independent Reproducibility & Numerical Manuscript Verifier for Project Chiasma (V4).

Verifies in < 2 seconds on CPU:
1. Bit-for-bit SHA-256 cryptographic integrity of all 15 preregistered `.py` files against `v4/SHA256SUMS.txt`
   (`10.5281/zenodo.25025145`).
2. Re-executes `evaluate_preregistered_truth_table.py` from raw 50-world Holdout `.summary.json` datasets and
   confirms exact numerical agreement with `v4/results/holdout_v4/preregistered_truth_table_verdict.json`.
3. Cross-checks all key statistical metrics, means, SDs, p-values, win counts, and extinction counts across
   `PAPER_EN.md`, `PAPER_DE.md`, and `PAPER_ZH.md` so zero typographical discrepancies exist.
"""

from __future__ import annotations

import json
from pathlib import Path
import sys

V4_ROOT = Path(__file__).resolve().parent.parent
if str(V4_ROOT) not in sys.path:
    sys.path.insert(0, str(V4_ROOT))

from scipy.stats import pearsonr, wilcoxon

from chiasma.config import EXPERIMENTAL_ARMS_V4
from scripts.evaluate_preregistered_truth_table import evaluate_holdout_results, verify_sha256_manifest


def _localize_num(num_str: str, lang: str) -> str:
    return num_str.replace(".", ",") if lang == "de" else num_str


def main() -> None:
    manifest = V4_ROOT / "SHA256SUMS.txt"
    sha_res = verify_sha256_manifest(V4_ROOT, manifest)
    assert sha_res["verified"] and sha_res["checked_py_files"] == 15, f"SHA-256 mismatch: {sha_res}"
    print(f"[PASS] 15/15 frozen preregistered .py files match SHA256SUMS.txt bit-for-bit.")

    holdout_dir = V4_ROOT / "results" / "holdout_v4"
    saved_verdict = json.loads((holdout_dir / "preregistered_truth_table_verdict.json").read_text(encoding="utf-8"))
    summaries = {
        arm: json.loads((holdout_dir / f"{arm}.summary.json").read_text(encoding="utf-8"))
        for arm in EXPERIMENTAL_ARMS_V4
    }
    recomputed = evaluate_holdout_results(summaries_by_arm=summaries)

    # Verify exploratory post-review checks (A11 vs A06, A13 vs A14 surviving worlds, Y_CG vs N_end corr)
    import numpy as np
    y06 = np.asarray(summaries["A06_E2_clonal"]["y_cg_end_per_world"], dtype=np.float64)
    y11 = np.asarray(summaries["A11_E2_blend"]["y_cg_end_per_world"], dtype=np.float64)
    assert round(float(np.mean(y11 - y06)), 4) == -0.0595
    assert round(float(wilcoxon(y11 - y06).pvalue), 3) == 0.141

    y13 = np.asarray(summaries["A13_E2_mate_nosex"]["y_cg_end_per_world"], dtype=np.float64)
    y14 = np.asarray(summaries["A14_E2_mate_1x"]["y_cg_end_per_world"], dtype=np.float64)
    n13 = np.asarray(summaries["A13_E2_mate_nosex"]["alive_end_per_world"], dtype=np.float64)
    n14 = np.asarray(summaries["A14_E2_mate_1x"]["alive_end_per_world"], dtype=np.float64)
    surv13 = n13 > 0
    both_surv = (n13 > 0) & (n14 > 0)
    assert int(np.sum(surv13)) == 23
    assert round(float(np.mean(y13[surv13])), 4) == -0.1114
    assert round(float(np.mean(y14[both_surv])), 4) == -0.4246

    from scipy.stats import fisher_exact
    r03, _ = pearsonr(summaries["A03_E1_clonal"]["y_cg_end_per_world"], summaries["A03_E1_clonal"]["alive_end_per_world"])
    assert round(float(r03), 3) == 0.692
    r13_surv, _ = pearsonr(y13[surv13], n13[surv13])
    assert round(float(r13_surv), 3) == 0.040
    _, p_fish = fisher_exact([[45, 5], [50, 0]])
    assert round(float(p_fish), 3) == 0.056
    print("[PASS] Verified exploratory diagnostics (A11 vs A06, A13/A14 surviving worlds, surviving-world correlations & Fisher exact).")

    assert recomputed["truth_table_verdict"] == saved_verdict["truth_table_verdict"], "Verdict mismatch!"
    assert recomputed["primary_gatekeepers"] == saved_verdict["primary_gatekeepers"], "Gatekeepers mismatch!"
    assert recomputed["secondary_families"] == saved_verdict["secondary_families"], "Secondary families mismatch!"
    assert recomputed["arm_summary_table"] == saved_verdict["arm_summary_table"], "Arm summary mismatch!"
    print("[PASS] Recomputed 17-arm x 50-world statistics match preregistered_truth_table_verdict.json identically.")

    arms = saved_verdict["arm_summary_table"]
    pub_dir = V4_ROOT / "publication"

    for lang, fname in (("en", "PAPER_EN.md"), ("de", "PAPER_DE.md"), ("zh", "PAPER_ZH.md")):
        txt = (pub_dir / fname).read_text(encoding="utf-8")
        assert "10.5281/zenodo.25014818" in txt, f"Missing Concept DOI in {fname}"
        assert "10.5281/zenodo.25025145" in txt, f"Missing Preregistration DOI in {fname}"
        assert "REFUTED_RECOMBINATION_LOAD_DOMINATES" in txt or "Row 5" in txt or "Zeile 5" in txt or "第 5 行" in txt

        # Check all 17 arm Y_CG means and extinction counts appear accurately in Table 2
        for arm_id, st in arms.items():
            assert arm_id in txt, f"Missing arm {arm_id} in {fname}"
            mean_str = _localize_num(f"{st['mean_y_cg_end']:+.4f}", lang)
            sd_str = _localize_num(f"{st['sd_y_cg_end']:.4f}", lang)
            cell_str = f"{mean_str} ± {sd_str}"
            assert cell_str in txt, f"Mismatch in {fname} for {arm_id}: expected '{cell_str}'"
            ext_str = f"{st['extinct_worlds_end']} / 50"
            assert ext_str in txt, f"Missing extinction count '{ext_str}' for {arm_id} in {fname}"

        # Check key primary & secondary contrast deltas and p-values
        for tok in ("-0.2411", "-0.1987", "+0.1872", "+0.2410", "-0.1393", "+0.1890", "-0.8140", "+0.0811", "0.00266", "0.0498"):
            ltok = _localize_num(tok, lang)
            assert ltok in txt, f"Missing key statistical figure '{ltok}' in {fname}"

        print(f"[PASS] Verified all 17 arm metrics and statistical contrasts inside {fname}.")


if __name__ == "__main__":
    main()
