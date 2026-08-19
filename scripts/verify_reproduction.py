#!/usr/bin/env python3
"""Verify the historical RMSE without writing generated files to the repository."""

from __future__ import annotations

import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path


EXPECTED_RMSE = 0.7550751353411641
TOLERANCE = 1e-12
RMSE_PATTERN = re.compile(
    r"^RMSE for Morgan fingerprints:\s*([^\s]+)\s*$", re.MULTILINE
)


def fail(message: str, *, stdout: str = "", stderr: str = "") -> int:
    print(f"FAIL: {message}", file=sys.stderr)
    if stdout:
        print("Subprocess stdout:", file=sys.stderr)
        print(stdout, file=sys.stderr, end="" if stdout.endswith("\n") else "\n")
    if stderr:
        print("Subprocess stderr:", file=sys.stderr)
        print(stderr, file=sys.stderr, end="" if stderr.endswith("\n") else "\n")
    return 1


def main() -> int:
    repository = Path(__file__).resolve().parents[1]

    with tempfile.TemporaryDirectory(prefix="lipophilicity-reproduction-") as tmp:
        workspace = Path(tmp)
        (workspace / "src").mkdir()
        (workspace / "data").mkdir()

        for relative_path in (
            Path("src/train_model.py"),
            Path("data/Lipophilicity.csv"),
            Path("config.json"),
        ):
            shutil.copy2(repository / relative_path, workspace / relative_path)

        completed = subprocess.run(
            [sys.executable, "src/train_model.py", "--config", "config.json"],
            cwd=workspace,
            capture_output=True,
            text=True,
            check=False,
        )
        if completed.returncode != 0:
            return fail(
                f"training exited with status {completed.returncode}",
                stdout=completed.stdout,
                stderr=completed.stderr,
            )

        result_path = workspace / "results.txt"
        if not result_path.is_file():
            return fail(
                "training did not create results.txt",
                stdout=completed.stdout,
                stderr=completed.stderr,
            )

        match = RMSE_PATTERN.search(result_path.read_text(encoding="utf-8"))
        if match is None:
            return fail(
                "results.txt does not contain 'RMSE for Morgan fingerprints'",
                stdout=completed.stdout,
                stderr=completed.stderr,
            )

        try:
            actual_rmse = float(match.group(1))
        except ValueError:
            return fail(
                f"RMSE is not a number: {match.group(1)!r}",
                stdout=completed.stdout,
                stderr=completed.stderr,
            )

        absolute_delta = abs(actual_rmse - EXPECTED_RMSE)
        print(f"Expected RMSE: {EXPECTED_RMSE!r}")
        print(f"Actual RMSE: {actual_rmse!r}")
        print(f"Absolute delta: {absolute_delta!r}")
        if absolute_delta > TOLERANCE:
            return fail(f"absolute delta exceeds tolerance {TOLERANCE!r}")

        print(f"PASS: absolute delta <= {TOLERANCE!r}")
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
