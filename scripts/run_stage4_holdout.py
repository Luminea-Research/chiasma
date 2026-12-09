"""Pre-Frozen Stage-4 Holdout Execution Runner for Project Chiasma (V4).

Executes all 17 preregistered experimental arms (`A01`..`A17`) across the 50 untouched Holdout
worlds (`HOLDOUT_WORLD_SEEDS = 90_001..90_050`) for `G_end = 3,000` generations (`eval_every = 100`).

Safety & Scientific Integrity Guarantees:
1. Refuses to start unless `PREREGISTRATION_UNLOCK.json` exists with a valid minted Zenodo
   Preregistration DOI (`10.5281/zenodo.<digits>`).
2. Verifies `SHA256SUMS.txt` before execution so zero bytes of engine or evaluator `.py` code
   can drift from `v0.1.0-preregistration`.
3. Crash-proof & resumable: skips arms whose `.summary.json` is already complete, resumes any
   interrupted arm bit-identically from its atomic `.ckpt.pt` checkpoint, and immediately deletes
   intermediate `.ckpt.pt` files once the final `.summary.json` is safely written (keeping disk usage < 250 MB).
4. Enforces `ResourceGovernor` (`balanced_overnight` default, or `eco_background`) throughout.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import time

from chiasma.config import (
    EXPERIMENTAL_ARMS_V4,
    HOLDOUT_WORLD_SEEDS,
    PREREGISTRATION_EVAL_EVERY,
    PREREGISTRATION_GENERATIONS,
    ChiasmaConfig,
    detect_device,
    is_holdout_unlocked,
)
from chiasma.governor import ResourceGovernor
from chiasma.simulation import run_evolution_arm
from evaluate_preregistered_truth_table import (
    evaluate_holdout_results,
    verify_sha256_manifest,
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--profile", type=str, default="balanced_overnight")
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "results" / "holdout_v4",
    )
    parser.add_argument("--keep-checkpoints", action="store_true")
    args = parser.parse_args()

    v4_root = Path(__file__).resolve().parents[1]
    unlocked, reason = is_holdout_unlocked()
    if not unlocked:
        raise RuntimeError(
            f"Stage-4 Holdout execution refused: {reason}. "
            "Publish Stage-3 `v0.1.0-preregistration` on GitHub & Zenodo and record the minted DOI "
            "in `PREREGISTRATION_UNLOCK.json` first."
        )

    manifest_path = v4_root / "SHA256SUMS.txt"
    integrity = verify_sha256_manifest(v4_root, manifest_path)
    if not integrity["verified"]:
        raise RuntimeError(f"SHA-256 code integrity verification against {manifest_path} failed: {integrity}")

    dev_info = detect_device(prefer_cuda=True)
    device = dev_info["device"]
    cfg = ChiasmaConfig()
    gov = ResourceGovernor(profile=args.profile, device=device)
    limits = gov.apply_process_limits()

    args.results_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = args.results_dir / "_checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    print("=== Project Chiasma (V4) Stage-4 Preregistered Holdout Run ===", flush=True)
    print(f"Preregistration DOI : {reason}", flush=True)
    print(f"SHA-256 Code Check  : VERIFIED ({integrity['checked_py_files']} frozen .py files)", flush=True)
    print(f"Hardware & Governor : {dev_info['name']} | {limits}", flush=True)
    print(
        f"Design Matrix       : {len(EXPERIMENTAL_ARMS_V4)} arms x {len(HOLDOUT_WORLD_SEEDS)} holdout worlds "
        f"x {PREREGISTRATION_GENERATIONS} generations",
        flush=True,
    )

    t_study0 = time.perf_counter()
    summaries_by_arm: dict[str, dict] = {}

    for idx, arm in enumerate(EXPERIMENTAL_ARMS_V4, start=1):
        summary_path = args.results_dir / f"{arm}.summary.json"
        ckpt_path = ckpt_dir / f"{arm}.ckpt.pt"

        if summary_path.exists():
            existing = json.loads(summary_path.read_text(encoding="utf-8"))
            if (
                int(existing.get("generations", 0)) == PREREGISTRATION_GENERATIONS
                and int(existing.get("num_worlds", 0)) == len(HOLDOUT_WORLD_SEEDS)
            ):
                summaries_by_arm[arm] = existing
                print(
                    f"[{idx:02d}/{len(EXPERIMENTAL_ARMS_V4)}] {arm:20s} -> SKIPPED (already completed: "
                    f"mean_Y_CG={sum(existing['y_cg_end_per_world'])/len(existing['y_cg_end_per_world']):+.4f})",
                    flush=True,
                )
                continue

        print(f"[{idx:02d}/{len(EXPERIMENTAL_ARMS_V4)}] {arm:20s} -> RUNNING ...", flush=True)
        arm_summary = run_evolution_arm(
            arm_name=arm,
            world_seeds=HOLDOUT_WORLD_SEEDS,
            generations=PREREGISTRATION_GENERATIONS,
            cfg=cfg,
            device=device,
            eval_every=PREREGISTRATION_EVAL_EVERY,
            checkpoint_path=ckpt_path,
            resume_if_exists=True,
            governor=gov,
        )
        payload = arm_summary.to_dict()
        payload["world_seeds"] = list(HOLDOUT_WORLD_SEEDS)
        payload["preregistration_doi"] = reason

        tmp_json = summary_path.with_suffix(".tmp.json")
        tmp_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        os.replace(tmp_json, summary_path)
        summaries_by_arm[arm] = payload

        if (not args.keep_checkpoints) and ckpt_path.exists():
            ckpt_path.unlink()

        mean_y = sum(arm_summary.y_cg_end_per_world) / float(len(arm_summary.y_cg_end_per_world))
        print(
            f"[{idx:02d}/{len(EXPERIMENTAL_ARMS_V4)}] {arm:20s} -> DONE in {arm_summary.wall_seconds/60.0:.1f}m | "
            f"Y_CG={mean_y:+.4f} | N_alive={sum(arm_summary.alive_end_per_world)/len(arm_summary.alive_end_per_world):.1f} "
            f"(ext={arm_summary.extinct_worlds_end}) | |V|={arm_summary.mean_active_nodes_end:.1f} | "
            f"maxGPU={arm_summary.governor_telemetry.get('max_observed_temp_c')}C",
            flush=True,
        )

    verdict = evaluate_holdout_results(summaries_by_arm)
    verdict["preregistration_doi"] = reason
    verdict["code_sha256_integrity"] = verify_sha256_manifest(v4_root, manifest_path)
    verdict["total_study_wall_hours"] = round((time.perf_counter() - t_study0) / 3600.0, 3)

    verdict_path = args.results_dir / "preregistered_truth_table_verdict.json"
    verdict_path.write_text(json.dumps(verdict, indent=2), encoding="utf-8")
    print("\n=== STAGE-4 HOLDOUT COMPLETE ===", flush=True)
    print(f"Total study runtime : {verdict['total_study_wall_hours']:.2f} hours", flush=True)
    print(f"FINAL VERDICT (Row {verdict['truth_table_verdict']['row']}): {verdict['truth_table_verdict']['summary']}", flush=True)
    print(f"Verdict JSON        : {verdict_path}", flush=True)


if __name__ == "__main__":
    main()
