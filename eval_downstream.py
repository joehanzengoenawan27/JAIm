import argparse
import glob
import json
import os
from typing import Optional

import numpy as np
import pandas as pd
from sklearn.ensemble import (
    GradientBoostingClassifier,
    GradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.metrics import accuracy_score, f1_score, r2_score, root_mean_squared_error
from sklearn.preprocessing import LabelEncoder, StandardScaler

ROOT_DIR = os.path.dirname(os.path.abspath(__file__)) if "__file__" in globals() else os.getcwd()
DATA_DIR = os.path.join(ROOT_DIR, "datasets")
VALID_VARIANTS = ("base", "A", "B", "C", "D")


def evaluate_downstream(
    dataname: str,
    variant: str = "D",
    ratio: str = "30",
    mask_type: str = "MCAR",
    num_trials: int = 10,
    num_steps: int = 50,
    save_json: bool = True,
) -> Optional[dict]:
    """CPU-only downstream evaluation reading imputed_final.npz + original target y directly."""
    info_path = os.path.join(DATA_DIR, "Info", f"{dataname}.json")
    with open(info_path, "r") as f:
        info = json.load(f)

    target_col_idx = info.get("target_col_idx", [])
    task_type = info.get("task_type", "binclass")  # 'binclass', 'multiclass', or 'regression'

    # Load ground-truth target labels y once from original train/test CSVs
    train_orig = pd.read_csv(os.path.join(DATA_DIR, dataname, "train.csv"))
    test_orig = pd.read_csv(os.path.join(DATA_DIR, dataname, "test.csv"))

    # Guard against empty target_col_idx (e.g., DiffPuter's default gesture.json where col 32 is Phase)
    if len(target_col_idx) > 0:
        target_col = train_orig.columns[target_col_idx[0]]
    else:
        used_idx = set(info.get("num_col_idx", [])) | set(info.get("cat_col_idx", []))
        remaining = [i for i in range(len(train_orig.columns)) if i not in used_idx]
        if not remaining:
            print(f"[Skip] Dataset {dataname} tidak memiliki kolom target (target_col_idx kosong).")
            return None
        target_col = train_orig.columns[remaining[-1]]
        print(f"[Info] target_col_idx kosong di {dataname}.json; memakai kolom sisa indeks {remaining[-1]} ('{target_col}') sebagai target.")

    y_train = train_orig[target_col].values
    y_test = test_orig[target_col].values

    mask_folder = "MNAR_logistic_T2" if mask_type == "MNAR" else mask_type
    run_tag = f"{num_trials}_{num_steps}_{variant}"
    pattern = os.path.join(ROOT_DIR, "results", dataname, f"rate{ratio}", mask_folder, "*", run_tag)
    split_dirs = sorted(glob.glob(pattern))

    rf_m1, rf_m2 = [], []
    gb_m1, gb_m2 = [], []
    is_clf = task_type in ("binclass", "multiclass") or train_orig[target_col].dtype == object

    if is_clf:
        le = LabelEncoder()
        y_train_eval = le.fit_transform(y_train.astype(str))
        y_test_eval = le.transform(y_test.astype(str))
    else:
        y_train_eval = y_train.astype(np.float32)
        y_test_eval = y_test.astype(np.float32)

    used_splits = []
    for sdir in split_dirs:
        npz_path = os.path.join(sdir, "imputed_final.npz")
        if not os.path.exists(npz_path):
            continue

        data = np.load(npz_path)
        X_train_num = data["train_num_imputed"].astype(np.float32)
        X_test_num = data["test_num_imputed"].astype(np.float32)
        has_cat = bool(data["has_cat"])

        if has_cat:
            X_train_cat = data["train_cat_imputed"].astype(np.float32)
            X_test_cat = data["test_cat_imputed"].astype(np.float32)
            X_train = np.concatenate([X_train_num, X_train_cat], axis=1)
            X_test = np.concatenate([X_test_num, X_test_cat], axis=1)
        else:
            X_train = X_train_num
            X_test = X_test_num

        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)

        if is_clf:
            rf = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
            rf.fit(X_train_scaled, y_train_eval)
            pred_rf = rf.predict(X_test_scaled)
            rf_m1.append(accuracy_score(y_test_eval, pred_rf) * 100.0)
            rf_m2.append(f1_score(y_test_eval, pred_rf, average="macro", zero_division=0) * 100.0)

            gb = GradientBoostingClassifier(random_state=42)
            gb.fit(X_train_scaled, y_train_eval)
            pred_gb = gb.predict(X_test_scaled)
            gb_m1.append(accuracy_score(y_test_eval, pred_gb) * 100.0)
            gb_m2.append(f1_score(y_test_eval, pred_gb, average="macro", zero_division=0) * 100.0)
        else:
            rf = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
            rf.fit(X_train_scaled, y_train_eval)
            pred_rf = rf.predict(X_test_scaled)
            rf_m1.append(float(root_mean_squared_error(y_test_eval, pred_rf)))
            rf_m2.append(float(r2_score(y_test_eval, pred_rf) * 100.0))

            gb = GradientBoostingRegressor(random_state=42)
            gb.fit(X_train_scaled, y_train_eval)
            pred_gb = gb.predict(X_test_scaled)
            gb_m1.append(float(root_mean_squared_error(y_test_eval, pred_gb)))
            gb_m2.append(float(r2_score(y_test_eval, pred_gb) * 100.0))

        used_splits.append(os.path.basename(os.path.dirname(sdir)))

    if not rf_m1:
        print(f"[Skip] Belum ditemukan imputed_final.npz untuk {dataname} (variant={variant}, tag={run_tag}).")
        return None

    summary = {
        "dataname": dataname,
        "variant": variant,
        "num_splits": len(rf_m1),
        "splits": used_splits,
        "task_type": "classification" if is_clf else "regression",
        "rf": {
            "metric1_name": "accuracy_pct" if is_clf else "rmse",
            "metric1_mean": float(np.mean(rf_m1)),
            "metric1_std": float(np.std(rf_m1)),
            "metric2_name": "macro_f1_pct" if is_clf else "r2_pct",
            "metric2_mean": float(np.mean(rf_m2)),
            "metric2_std": float(np.std(rf_m2)),
        },
        "gb": {
            "metric1_name": "accuracy_pct" if is_clf else "rmse",
            "metric1_mean": float(np.mean(gb_m1)),
            "metric1_std": float(np.std(gb_m1)),
            "metric2_name": "macro_f1_pct" if is_clf else "r2_pct",
            "metric2_mean": float(np.mean(gb_m2)),
            "metric2_std": float(np.std(gb_m2)),
        },
    }

    print("=" * 68)
    print(f"DOWNSTREAM ({len(rf_m1)} Splits) | Dataset: {dataname.upper()} | Variant: {variant}")
    print("=" * 68)
    if is_clf:
        print(f"[Random Forest]      Acc: {summary['rf']['metric1_mean']:.2f}% ± {summary['rf']['metric1_std']:.2f}% | "
              f"Macro-F1: {summary['rf']['metric2_mean']:.2f}% ± {summary['rf']['metric2_std']:.2f}%")
        print(f"[Gradient Boosting]  Acc: {summary['gb']['metric1_mean']:.2f}% ± {summary['gb']['metric1_std']:.2f}% | "
              f"Macro-F1: {summary['gb']['metric2_mean']:.2f}% ± {summary['gb']['metric2_std']:.2f}%")
    else:
        print(f"[Random Forest]      RMSE: {summary['rf']['metric1_mean']:.4f} ± {summary['rf']['metric1_std']:.4f} | "
              f"R2: {summary['rf']['metric2_mean']:.2f}% ± {summary['rf']['metric2_std']:.2f}%")
        print(f"[Gradient Boosting]  RMSE: {summary['gb']['metric1_mean']:.4f} ± {summary['gb']['metric1_std']:.4f} | "
              f"R2: {summary['gb']['metric2_mean']:.2f}% ± {summary['gb']['metric2_std']:.2f}%")
    print("=" * 68)

    if save_json:
        out_dir = os.path.join(ROOT_DIR, "results", dataname, f"rate{ratio}", mask_folder)
        out_path = os.path.join(out_dir, f"downstream_{run_tag}.json")
        with open(out_path, "w") as f:
            json.dump(summary, f, indent=2)

    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="CPU-only Downstream Evaluation from imputed_final.npz")
    parser.add_argument("--dataname", type=str, default="shoppers", help="Dataset name.")
    parser.add_argument("--variant", type=str, default="D", choices=list(VALID_VARIANTS), help="Single variant.")
    parser.add_argument("--all_variants", action="store_true", help="Evaluate all 5 variants (base, A, B, C, D).")
    parser.add_argument("--ratio", type=str, default="30", help="Masking ratio.")
    parser.add_argument("--mask", type=str, default="MCAR", help="Masking mechanism.")
    parser.add_argument("--num_trials", type=int, default=10, help="Number of E-step trials.")
    parser.add_argument("--num_steps", type=int, default=50, help="Number of diffusion steps.")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    variants_to_run = VALID_VARIANTS if args.all_variants else (args.variant,)
    for v in variants_to_run:
        evaluate_downstream(
            dataname=args.dataname,
            variant=v,
            ratio=args.ratio,
            mask_type=args.mask,
            num_trials=args.num_trials,
            num_steps=args.num_steps,
        )