"""Запускайте программу из пустой рабочей папки. Исходные данные используются только для чтения."""

import argparse
import os
from pathlib import Path
import subprocess
import sys


MODULES = {
    "test_exposure": "tests.test_exposure",
    "title_context": "src.rerank.title_context",
    "information": "src.rerank.information",
    "bands": "src.rerank.bands",
    "test_metric": "tests.test_metric",
    "test_adjustments": "tests.test_adjustments",
    "test_features": "tests.test_features",
    "test_ensemble": "tests.test_ensemble",
    "test_attributes": "tests.test_attributes",
    "test_peers": "tests.test_peers",
    "test_history": "tests.test_history",
    "test_coverage_prior": "tests.test_coverage_prior",
    "prepare": "src.prepare",
    "validate": "src.validate",
    "submit": "src.submit",
    "verify": "src.verify",
}


def launch(script, *args):
    module = MODULES[script]
    subprocess.run([sys.executable, "-u", "-m", module, *map(str, args)], check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument(
        "--validate",
        action="store_true",
        help="Compare v6, v7, v8, v9, v10, v11, v12, v13, v14, v15 and v16 before final training",
    )
    parser.add_argument(
        "--ablation",
        action="store_true",
        help="Include the LightGBM, bagging and XGBoost controls in validation",
    )
    args = parser.parse_args()
    project = Path(__file__).resolve().parent
    sys.path.insert(0, str(project))
    os.environ["PYTHONPATH"] = str(project)
    root = args.data.resolve()
    os.environ.update(
        OPENBLAS_NUM_THREADS="1",
        POLARS_MAX_THREADS="3",
        OMP_NUM_THREADS="1",
        OMP_WAIT_POLICY="PASSIVE",
    )
    for name in [
        "train.csv.gz",
        "test.csv.gz",
        "sample_submission.csv",
        "pack_submission.py",
    ]:
        if not (root / name).is_file():
            parser.error(f"Missing {root/name}")
    if Path("submission-top10.txt").exists() or Path("submission.csv").exists():
        parser.error("Please choose a fresh working directory for each run")
    launch("test_exposure")
    launch("title_context")
    launch("information")
    launch("bands")
    launch("test_metric")
    launch("test_adjustments")
    launch("test_features", root)
    launch("test_ensemble")
    launch("test_attributes")
    launch("test_peers")
    launch("test_history")
    launch("test_coverage_prior")
    launch("prepare", root)
    from src.models import run, V5

    if args.validate or args.ablation:
        for fold in ("dev", "check", "later", "gap"):
            run(fold, V5)
        launch("validate", *(["--ablation"] if args.ablation else []))
    run("full", V5)
    launch("submit", root)
    launch("verify", root)


if __name__ == "__main__":
    main()
