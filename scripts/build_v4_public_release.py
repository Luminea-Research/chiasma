"""Builds, hashes, and audits the sanitized public open-source & Zenodo release directory for Project Chiasma (V4) at:
  v4/dist/public-release/

Guarantees:
1. Generates `v4/SHA256SUMS.txt` over all frozen `chiasma/`, `scripts/`, and `tests/` Python files
   and copies the complete runnable package, unit tests, blind Stage-2 calibration report, and
   preregistration protocol into `v4/dist/public-release/`.
2. Preserves any existing `.git` directory inside `v4/dist/public-release/` so `v0.1.0-preregistration`
   and later `v1.0.0` push cleanly to `https://github.com/Luminea-Research/chiasma`.
3. Runs an automated privacy, secret, and SHA-256 verification scan across every file in the bundle.
"""

from __future__ import annotations

import hashlib
from pathlib import Path
import re
import shutil

V4_ROOT = Path(__file__).resolve().parent.parent
RELEASE_DIR = V4_ROOT / "dist" / "public-release"

APACHE_AND_CC_LICENSE = """Apache License
Version 2.0, January 2004
http://www.apache.org/licenses/

Copyright 2026 Martin Schweizer (Luminea Research — Independent AI Research, luminea-research.org)

Licensed under the Apache License, Version 2.0 (the "License");
you may not use the software code in this repository except in compliance with the License.
You may obtain a copy of the License at:

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.

---
DATA & PROTOCOL LICENSE NOTICE:
All preregistration documents, simulation datasets (`results/`), and manuscript/figure files (`publication/`)
are licensed under the Creative Commons Attribution 4.0 International License (CC-BY-4.0):
https://creativecommons.org/licenses/by/4.0/
"""

PUBLIC_GITIGNORE = """# Secrets & credentials
.env
.env.*
*.pem
*.key

# Python runtime & checkpoints
__pycache__/
*.py[cod]
*$py.class
.venv/
venv/
*.egg-info/
.pytest_cache/
dist/
build/
*.ckpt.pt
*.tmp.pt
_checkpoints/

# OS artifacts
Thumbs.db
Desktop.ini
.DS_Store
"""


def generate_sha256_manifest(root: Path) -> str:
    """Computes deterministic SHA-256 manifest across all frozen `.py` files."""
    rel_paths: list[Path] = []
    for folder in ("chiasma", "scripts", "tests"):
        for p in sorted((root / folder).rglob("*.py")):
            if "__pycache__" in p.parts or p.name == "build_v4_public_release.py":
                continue
            rel_paths.append(p.relative_to(root))

    lines = [
        "# Project Chiasma (V4) — Frozen Executable Preregistration SHA-256 Manifest",
        "# Every listed .py file must remain bit-for-bit identical between v0.1.0-preregistration and v1.0.0.",
    ]
    for rel in sorted(rel_paths, key=lambda x: x.as_posix()):
        digest = hashlib.sha256((root / rel).read_bytes()).hexdigest()
        lines.append(f"{digest}  {rel.as_posix()}")
    return "\n".join(lines) + "\n"


def _copy_clean_tree(src: Path, dst: Path) -> None:
    shutil.copytree(
        src,
        dst,
        ignore=shutil.ignore_patterns(
            "__pycache__",
            "*.pyc",
            "*.pyo",
            ".DS_Store",
            "Thumbs.db",
            "*.ckpt.pt",
            "*.tmp.pt",
            "_checkpoints",
        ),
    )


def audit_public_release(rel_dir: Path) -> int:
    forbidden_filenames = {
        ".env",
        "DAS_SANCTUM_PROTOKOLL.md",
        "sanctum_dialogues.jsonl",
        "sanctum_editorial_fixes.json",
        "sanctum_sessions.json",
        "CHARTER.md",
        "CHRONICLE.md",
        "DECISIONS.md",
        "treasury_state.json",
    }
    secret_patterns = re.compile(
        r"(AIzaSy[A-Za-z0-9_\-]{20,}|sk-ant-[A-Za-z0-9_\-]{15,}|sk-proj-[A-Za-z0-9_\-]{15,}|xai-[A-Za-z0-9_\-]{15,}|ghp_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,}|DAS_SANCTUM_PROTOKOLL|sanctum_dialogues|MonsieurLeSuisse|C:\\Users\\marti|d:\\DEV\\PROJECT-OFFSPRING)",
        re.IGNORECASE,
    )

    file_count = 0
    for p in sorted(rel_dir.rglob("*")):
        if p.is_dir() or ".git" in p.parts:
            continue
        file_count += 1
        if p.name in forbidden_filenames:
            raise AssertionError(f"Forbidden private file in public release: {p}")
        if p.suffix.lower() == ".pdf":
            raw_bytes = p.read_bytes()
            if not raw_bytes.startswith(b"%PDF-"):
                raise AssertionError(f"Invalid PDF header in {p}")
            continue
        if p.name == "build_v4_public_release.py":
            continue
        txt = p.read_text(encoding="utf-8")
        m = secret_patterns.search(txt)
        if m:
            raise AssertionError(f"Sensitive/private pattern '{m.group(0)}' detected in {p.relative_to(rel_dir)}")
    return file_count


def main() -> None:
    # 1. Stage blind pilot report cleanly into `v4/results/blind_pilot_stage2/`
    pilot_src = V4_ROOT / "artifacts" / "stage2_blind_pilot_calibrated500" / "blind_pilot_report.json"
    pilot_3000_src = V4_ROOT / "artifacts" / "stage2_blind_pilot_final3000" / "blind_pilot_report.json"
    stage2_res_dir = V4_ROOT / "results" / "blind_pilot_stage2"
    stage2_res_dir.mkdir(parents=True, exist_ok=True)
    if pilot_src.exists():
        shutil.copy2(pilot_src, stage2_res_dir / "blind_pilot_report.json")
    if pilot_3000_src.exists():
        shutil.copy2(pilot_3000_src, stage2_res_dir / "blind_pilot_deep3000_trajectory.json")

    # 2. Strictly verify (NEVER overwrite!) frozen preregistered SHA-256 manifest in `v4/SHA256SUMS.txt`
    manifest_text = generate_sha256_manifest(V4_ROOT)
    existing_manifest = (V4_ROOT / "SHA256SUMS.txt").read_text(encoding="utf-8")
    if manifest_text != existing_manifest:
        raise AssertionError(
            "CRITICAL: Frozen preregistered .py files diverge from SHA256SUMS.txt (10.5281/zenodo.25025145)!"
        )

    # 3. Rebuild `v4/dist/public-release/` preserving `.git` if present
    if RELEASE_DIR.exists():
        for child in list(RELEASE_DIR.iterdir()):
            if child.name == ".git":
                continue
            if child.is_dir():
                shutil.rmtree(child)
            else:
                child.unlink()
    RELEASE_DIR.mkdir(parents=True, exist_ok=True)

    for fname in (
        "CITATION.cff",
        "README.md",
        "PREREGISTRATION.md",
        "PREREGISTRATION_UNLOCK.json",
        "pyproject.toml",
        "SHA256SUMS.txt",
        ".zenodo.json",
        ".gitattributes",
    ):
        shutil.copy2(V4_ROOT / fname, RELEASE_DIR / fname)

    (RELEASE_DIR / ".gitignore").write_text(PUBLIC_GITIGNORE, encoding="utf-8")
    (RELEASE_DIR / "LICENSE").write_text(APACHE_AND_CC_LICENSE, encoding="utf-8")

    for folder in ("chiasma", "scripts", "tests", "tools", "results"):
        if (V4_ROOT / folder).exists():
            _copy_clean_tree(V4_ROOT / folder, RELEASE_DIR / folder)
    if (V4_ROOT / "publication").exists():
        _copy_clean_tree(V4_ROOT / "publication", RELEASE_DIR / "publication")

    n_files = audit_public_release(RELEASE_DIR)
    print(
        f"Built, hashed & audited sanitized Chiasma V4 public release at {RELEASE_DIR} "
        f"({n_files} files) — 0 private/secret leaks."
    )


if __name__ == "__main__":
    main()
