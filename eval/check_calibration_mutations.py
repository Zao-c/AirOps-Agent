"""Run targeted regression mutations in isolated temporary source copies.

This is a small named fault suite, not an exhaustive mutation coverage metric.
Exit nonzero if the baseline fails, a mutant survives, or a test run errors.
"""
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "backend/models/calibration.py"
MUTATIONS = {
    "fit_leaks_gap_labels": ("stamp <= fit_cutoff", "stamp < validation_start"),
    "unbounded_correction": ("float(np.clip(0.5 * np.median(residuals), -MAX_CORRECTION, MAX_CORRECTION))",
                             "float(0.5 * np.median(residuals))"),
    "minimum_sample_gate_removed": ("MIN_SAMPLES = 12", "MIN_SAMPLES = 1"),
    "mae_margin_removed": ("base_mae - candidate_mae >= max(0.5, 0.05 * base_mae)",
                           "base_mae - candidate_mae > 0"),
    "future_labels_included": ("< stamp <= origin", "< stamp"),
    "peer_guard_bypassed": ('if evidence["status"] != "regional_or_model_candidate":', "if False:"),
    "all_leads_reuse_one_hour": ("residuals_by_lead.get(lead, [])", "residuals_by_lead.get(1, [])"),
    "shift_threshold_increased": ("abs(gap) >= 20", "abs(gap) >= 50"),
    "interval_translation_removed": ('for field in ("pm25", "lower", "upper")', 'for field in ("pm25",)'),
}


def run_tests(source):
    with TemporaryDirectory() as temporary:
        root = Path(temporary)
        destination = root / "backend/models"
        shutil.copytree(ROOT / "backend/models", destination, ignore=shutil.ignore_patterns("__pycache__"))
        (destination / "calibration.py").write_text(source, encoding="utf-8")
        shutil.copy2(ROOT / "tests/test_calibration.py", root / "test_calibration.py")
        env = {**os.environ, "PYTHONPATH": str(root), "PYTEST_DISABLE_PLUGIN_AUTOLOAD": "1"}
        env.pop("PYTEST_ADDOPTS", None)
        return subprocess.run([sys.executable, "-m", "pytest", "-q", "test_calibration.py"],
                              cwd=root, env=env, capture_output=True, text=True,
                              encoding="utf-8", errors="replace", timeout=90)


def main():
    source = SOURCE.read_text(encoding="utf-8")
    baseline = run_tests(source)
    print("Baseline:", baseline.stdout.strip(), flush=True)
    if baseline.returncode:
        print(baseline.stderr, file=sys.stderr)
        return 1
    failures = []
    for name, (old, new) in MUTATIONS.items():
        if source.count(old) != 1:
            raise ValueError(f"Mutation anchor changed: {name}")
        result = run_tests(source.replace(old, new, 1))
        if result.returncode == 1 and "failed" in result.stdout:
            print(f"{name}: detected", flush=True)
        else:
            failures.append(name)
            print(f"{name}: {'survived' if result.returncode == 0 else 'test error'}",
                  result.stdout, result.stderr, flush=True)
    print(f"Detected {len(MUTATIONS) - len(failures)}/{len(MUTATIONS)} named mutations")
    return int(bool(failures))


if __name__ == "__main__":
    raise SystemExit(main())
