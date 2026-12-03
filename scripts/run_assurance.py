"""Model Assurance: open the reserved test set once and evaluate the frozen candidates.

    python scripts/run_assurance.py --dry-run   # exercise the code on training rows only
    python scripts/run_assurance.py --open      # the one-time test opening
    python scripts/run_assurance.py --verify    # rerun into a temporary folder, compare files

--open refuses to run if results already exist, if the test plan is not committed
or has local changes, or if any frozen file differs from its recorded hash.
"""

import argparse
import filecmp
import json
import subprocess
import sys
import tempfile
from datetime import UTC, datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from student_dropout.assurance import run  # noqa: E402

RESULTS = Path("assets/assurance/results")
PLAN_FILES = ["assets/assurance/TEST_PLAN.md", "assets/assurance/test_plan.json"]


def git(*args) -> str:
    return subprocess.run(
        ["git", *args], capture_output=True, text=True, check=True
    ).stdout.strip()


def plan_is_committed() -> str:
    """Return the commit that last changed the plan; refuse uncommitted changes."""
    for path in PLAN_FILES:
        if git("status", "--porcelain", "--", path):
            sys.exit(f"{path} has uncommitted changes; commit the plan before opening.")
    return git("log", "-1", "--format=%H %cI", "--", *PLAN_FILES)


def show(result) -> None:
    for row in result["register"]:
        print(f"{row['test']}  {row['status']:5s}  {row['detail']}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--dry-run", action="store_true")
    mode.add_argument("--open", action="store_true")
    mode.add_argument("--verify", action="store_true")
    args = parser.parse_args()

    if args.dry_run:
        out = Path(tempfile.mkdtemp(prefix="assurance_dry_")) / "results"
        show(run(out, dry_run=True))
        print(f"\nDRY RUN on training rows: numbers are meaningless. Files: {out}")
        return

    if args.open:
        if RESULTS.exists():
            sys.exit("The test set was already opened; use --verify to reproduce.")
        plan_commit = plan_is_committed()
        result = run(RESULTS)
        info = {
            "opened_at": datetime.now(UTC).isoformat(timespec="seconds"),
            "code_commit": git("rev-parse", "HEAD"),
            "plan_commit": plan_commit,
            "note": "Single opening of the 885 reserved test rows.",
        }
        (RESULTS / "run_info.json").write_text(json.dumps(info, indent=2))
        show(result)
        return

    # --verify: recompute into a temporary folder and compare every result file
    if not RESULTS.exists():
        sys.exit("Nothing to verify; the test set has not been opened.")
    out = Path(tempfile.mkdtemp(prefix="assurance_verify_")) / "results"
    run(out)
    names = sorted(p.name for p in RESULTS.iterdir() if p.name != "run_info.json")
    _, mismatch, errors = filecmp.cmpfiles(RESULTS, out, names, shallow=False)
    for name in names:
        print(("DIFFERS " if name in mismatch + errors else "same    ") + name)
    if mismatch or errors:
        sys.exit("Reproduction failed.")
    print(f"All {len(names)} result files reproduced byte-for-byte.")


if __name__ == "__main__":
    main()
