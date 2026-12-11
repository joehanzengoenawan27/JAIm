import json
import os
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

DATA_DIR = "datasets"


def load_dataset(dataname: str, idx: int = 0, mask_type: str = "MCAR", ratio: str = "30"):
    """Load dataset, masks, binary-encoded categorical features, and valid codebooks."""
    data_dir = os.path.join(DATA_DIR, dataname)
    info_path = os.path.join(DATA_DIR, "Info", f"{dataname}.json")

    with open(info_path, "r") as f:
        info = json.load(f)

    num_col_idx = info["num_col_idx"]
    cat_col_idx = info["cat_col_idx"]
    target_col_idx = info["target_col_idx"]

    data_df = pd.read_csv(os.path.join(data_dir, "data.csv"))
    train_df = pd.read_csv(os.path.join(data_dir, "train.csv"))
    test_df = pd.read_csv(os.path.join(data_dir, "test.csv"))

    train_mask = np.load(os.path.join(data_dir, "masks", f"rate{ratio}", mask_type, f"train_mask_{idx}.npy"))
    test_mask = np.load(os.path.join(data_dir, "masks", f"rate{ratio}", mask_type, f"test_mask_{idx}.npy"))

    cols = train_df.columns

    data_cat = data_df[cols[cat_col_idx]].astype(str)

    train_num = train_df[cols[num_col_idx]].values.astype(np.float32)
    train_cat = train_df[cols[cat_col_idx]].astype(str)

    test_num = test_df[cols[num_col_idx]].values.astype(np.float32)
    test_cat = test_df[cols[cat_col_idx]].astype(str)

    cat_columns = data_cat.columns

    train_cat_idx, test_cat_idx = None, None
    extend_train_mask = None
    extend_test_mask = None
    cat_bin_num = None
    valid_codebooks: Optional[List[np.ndarray]] = None

    # Only numerical features
    if len(cat_col_idx) == 0:
        train_X = train_num
        test_X = test_num

        extend_train_mask = train_mask[:, num_col_idx]
        extend_test_mask = test_mask[:, num_col_idx]

    # Mixed numerical + categorical features
    else:
        # Fix original DiffPuter bug: check actual _map_bin.json & _map_idx.json files
        first_bin_map = os.path.join(data_dir, f"{cat_columns[0]}_map_bin.json")
        first_idx_map = os.path.join(data_dir, f"{cat_columns[0]}_map_idx.json")
        if not (os.path.exists(first_bin_map) and os.path.exists(first_idx_map)):
            for column in cat_columns:
                map_path_bin = os.path.join(data_dir, f"{column}_map_bin.json")
                map_path_idx = os.path.join(data_dir, f"{column}_map_idx.json")
                categories = data_cat[column].unique()
                num_categories = len(categories)
                num_bits = max(1, (num_categories - 1).bit_length())

                category_to_binary = {
                    category: format(index, "0" + str(num_bits) + "b")
                    for index, category in enumerate(categories)
                }
                category_to_idx = {category: index for index, category in enumerate(categories)}

                with open(map_path_bin, "w") as f:
                    json.dump(category_to_binary, f)
                with open(map_path_idx, "w") as f:
                    json.dump(category_to_idx, f)

        train_cat_bin = []
        test_cat_bin = []
        train_cat_idx = []
        test_cat_idx = []
        cat_bin_num = []
        valid_codebooks = []

        for column in cat_columns:
            map_path_bin = os.path.join(data_dir, f"{column}_map_bin.json")
            map_path_idx = os.path.join(data_dir, f"{column}_map_idx.json")

            with open(map_path_bin, "r") as f:
                category_to_binary = json.load(f)
            with open(map_path_idx, "r") as f:
                category_to_idx = json.load(f)

            # Build valid codebook matrix of shape [num_categories, num_bits] ordered by idx 0..K-1
            num_categories = len(category_to_idx)
            sample_bits = next(iter(category_to_binary.values()))
            num_bits = len(sample_bits)
            codebook = np.zeros((num_categories, num_bits), dtype=np.float32)
            for cat_val, cat_i in category_to_idx.items():
                bit_str = category_to_binary[cat_val]
                codebook[int(cat_i)] = [float(b) for b in bit_str]
            valid_codebooks.append(codebook)

            train_cat_enc_i = train_cat[column].map(category_to_binary).to_numpy()
            train_cat_idx_i = train_cat[column].map(category_to_idx).to_numpy().astype(np.int64)
            train_cat_bin_i = np.array([list(map(int, binary)) for binary in train_cat_enc_i])

            test_cat_enc_i = test_cat[column].map(category_to_binary).to_numpy()
            test_cat_idx_i = test_cat[column].map(category_to_idx).to_numpy().astype(np.int64)
            test_cat_bin_i = np.array([list(map(int, binary)) for binary in test_cat_enc_i])

            train_cat_bin.append(train_cat_bin_i)
            test_cat_bin.append(test_cat_bin_i)
            train_cat_idx.append(train_cat_idx_i)
            test_cat_idx.append(test_cat_idx_i)
            cat_bin_num.append(train_cat_bin_i.shape[1])

        train_cat_bin = np.concatenate(train_cat_bin, axis=1).astype(np.float32)
        test_cat_bin = np.concatenate(test_cat_bin, axis=1).astype(np.float32)

        train_cat_idx = np.stack(train_cat_idx, axis=1)
        test_cat_idx = np.stack(test_cat_idx, axis=1)
        cat_bin_num = np.array(cat_bin_num, dtype=np.int64)

        train_X = np.concatenate([train_num, train_cat_bin], axis=1)
        test_X = np.concatenate([test_num, test_cat_bin], axis=1)

        train_num_mask = train_mask[:, num_col_idx]
        train_cat_mask = train_mask[:, cat_col_idx]
        test_num_mask = test_mask[:, num_col_idx]
        test_cat_mask = test_mask[:, cat_col_idx]

        def extend_mask(mask: np.ndarray, bin_num: np.ndarray) -> np.ndarray:
            num_rows, num_cols = mask.shape
            cum_sum = np.insert(bin_num.cumsum(), 0, 0)
            result = np.zeros((num_rows, int(bin_num.sum())), dtype=bool)
            for c_idx in range(num_cols):
                res = np.tile(mask[:, c_idx][:, np.newaxis], int(bin_num[c_idx]))
                result[:, cum_sum[c_idx]:cum_sum[c_idx + 1]] = res
            return result

        train_cat_mask = extend_mask(train_cat_mask, cat_bin_num)
        test_cat_mask = extend_mask(test_cat_mask, cat_bin_num)

        extend_train_mask = np.concatenate([train_num_mask, train_cat_mask], axis=1)
        extend_test_mask = np.concatenate([test_num_mask, test_cat_mask], axis=1)

    return (
        train_X,
        test_X,
        train_mask,
        test_mask,
        train_num,
        test_num,
        train_cat_idx,
        test_cat_idx,
        extend_train_mask,
        extend_test_mask,
        cat_bin_num,
        valid_codebooks,
    )


def mean_std(data: np.ndarray, mask: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Compute column-wise mean and std over observed (~mask) entries."""
    obs_mask = (~mask).astype(np.float32)
    mask_sum = obs_mask.sum(0)
    mask_sum[mask_sum == 0] = 1.0
    mean = (data * obs_mask).sum(0) / mask_sum
    var = ((data - mean) ** 2 * obs_mask).sum(0) / mask_sum
    std = np.sqrt(var)
    std[std == 0] = 1.0
    return mean, std


def decode_categorical_bits(
    cat_bits: np.ndarray,
    cat_bin_num: np.ndarray,
    valid_codebooks: List[np.ndarray],
) -> np.ndarray:
    """Decode continuous bit predictions into valid category indices via Nearest Valid Code (L2).

    Args:
        cat_bits: Array of shape [N, sum(cat_bin_num)] in denormalized [0, 1] bit scale.
        cat_bin_num: Array of bit lengths per categorical column.
        valid_codebooks: List of arrays, each of shape [K_c, b_c] for column c.

    Returns:
        Array of shape [N, num_cat] with dtype int64 containing valid category indices.
    """
    num_rows = cat_bits.shape[0]
    num_cat = len(cat_bin_num)
    decoded = np.zeros((num_rows, num_cat), dtype=np.int64)

    start = 0
    for c_idx, n_bits in enumerate(cat_bin_num):
        end = start + int(n_bits)
        col_bits = cat_bits[:, start:end].astype(np.float32)  # [N, b_c]
        codebook = valid_codebooks[c_idx]  # [K_c, b_c]
        # Squared L2 distance: [N, 1, b_c] - [1, K_c, b_c] -> [N, K_c]
        dists = ((col_bits[:, None, :] - codebook[None, :, :]) ** 2).sum(axis=-1)
        decoded[:, c_idx] = np.argmin(dists, axis=1)
        start = end

    return decoded


def decode_then_vote(
    trial_cat_bits: np.ndarray,
    cat_bin_num: np.ndarray,
    valid_codebooks: List[np.ndarray],
    tiebreak_indices: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Decode each E-step trial independently via Nearest Valid Code (L2), then majority vote.

    Args:
        trial_cat_bits: Array of shape [T, N, sum(cat_bin_num)] in denormalized bit scale.
        cat_bin_num: Array of bit lengths per categorical column.
        valid_codebooks: List of valid binary codebooks per categorical column.
        tiebreak_indices: Optional [N, num_cat] fallback from Average-then-Decode to break exact ties.

    Returns:
        Array of shape [N, num_cat] with dtype int64.
    """
    num_trials, num_rows, _ = trial_cat_bits.shape
    num_cat = len(cat_bin_num)

    # Decode every trial: [T, N, num_cat]
    all_decoded = np.stack(
        [decode_categorical_bits(trial_cat_bits[t], cat_bin_num, valid_codebooks) for t in range(num_trials)],
        axis=0,
    )

    if tiebreak_indices is None:
        mean_bits = trial_cat_bits.mean(axis=0)
        tiebreak_indices = decode_categorical_bits(mean_bits, cat_bin_num, valid_codebooks)

    voted = np.zeros((num_rows, num_cat), dtype=np.int64)
    for c_idx in range(num_cat):
        num_classes = valid_codebooks[c_idx].shape[0]
        col_trials = all_decoded[:, :, c_idx]  # [T, N]
        # Vectorized vote counting across classes: [N, num_classes]
        counts = np.zeros((num_rows, num_classes), dtype=np.int32)
        for t in range(num_trials):
            np.add.at(counts, (np.arange(num_rows), col_trials[t]), 1)

        max_count = counts.max(axis=1, keepdims=True)
        is_max = counts == max_count
        num_tied = is_max.sum(axis=1)

        winner = np.argmax(counts, axis=1)
        tied_rows = np.where(num_tied > 1)[0]
        if len(tied_rows) > 0:
            # Break exact ties using Average-then-Decode if it is among the tied winners
            tb = tiebreak_indices[tied_rows, c_idx]
            tb_valid = is_max[tied_rows, tb]
            winner[tied_rows[tb_valid]] = tb[tb_valid]

        voted[:, c_idx] = winner

    return voted


def _compute_cat_metrics(
    pred_cat_idx: np.ndarray,
    true_cat_idx: np.ndarray,
    cat_mask: np.ndarray,
) -> Dict[str, float]:
    """Compute overall Accuracy, mean per-column Macro-F1, and mean per-column Weighted-F1 on masked cells."""
    masked_true_all = true_cat_idx[cat_mask]
    masked_pred_all = pred_cat_idx[cat_mask]
    overall_acc = float((masked_pred_all == masked_true_all).mean()) if len(masked_true_all) > 0 else float("nan")

    col_f1_macros = []
    col_f1_weighteds = []
    for c_idx in range(true_cat_idx.shape[1]):
        c_mask = cat_mask[:, c_idx]
        if not np.any(c_mask):
            continue
        y_t = true_cat_idx[c_mask, c_idx]
        y_p = pred_cat_idx[c_mask, c_idx]
        col_f1_macros.append(float(f1_score(y_t, y_p, average="macro", zero_division=0)))
        col_f1_weighteds.append(float(f1_score(y_t, y_p, average="weighted", zero_division=0)))

    return {
        "acc": overall_acc,
        "f1_macro": float(np.mean(col_f1_macros)) if col_f1_macros else float("nan"),
        "f1_weighted": float(np.mean(col_f1_weighteds)) if col_f1_weighteds else float("nan"),
    }


def evaluate_imputation(
    dataname: str,
    X_recon_mean: np.ndarray,
    X_true: np.ndarray,
    truth_cat_idx: Optional[np.ndarray],
    num_num: int,
    cat_bin_num: Optional[np.ndarray],
    valid_codebooks: Optional[List[np.ndarray]],
    mask: np.ndarray,
    trial_cat_bits: Optional[np.ndarray] = None,
    oos: bool = False,
) -> Tuple[Dict[str, Optional[float]], Optional[np.ndarray], Optional[np.ndarray]]:
    """Evaluate numerical (MAE, RMSE) and categorical (Accuracy, Macro-F1, Weighted-F1) imputation.

    Returns:
        metrics: Dictionary with numerical and categorical metrics (both Decode-then-Vote & Average-then-Decode).
        pred_cat_vote: Decoded categorical indices [N, num_cat] via Decode-then-Vote (or None if numeric-only).
        pred_cat_avg: Decoded categorical indices [N, num_cat] via Average-then-Decode (or None if numeric-only).
    """
    info_path = os.path.join(DATA_DIR, "Info", f"{dataname}.json")
    with open(info_path, "r") as f:
        info = json.load(f)

    num_col_idx = info["num_col_idx"]
    cat_col_idx = info["cat_col_idx"]

    num_mask = mask[:, num_col_idx].astype(bool)
    cat_mask = mask[:, cat_col_idx].astype(bool)

    num_pred = X_recon_mean[:, :num_num]
    num_true = X_true[:, :num_num]

    if dataname == "news" and oos:
        num_mask = np.delete(num_mask, 6265, axis=0)
        num_pred = np.delete(num_pred, 6265, axis=0)
        num_true = np.delete(num_true, 6265, axis=0)

    div = num_pred[num_mask] - num_true[num_mask]
    mae = float(np.abs(div).mean())
    rmse = float(np.sqrt((div ** 2).mean()))

    metrics: Dict[str, Optional[float]] = {
        "mae": mae,
        "rmse": rmse,
        "cat_acc_vote": None,
        "cat_f1_macro_vote": None,
        "cat_f1_weighted_vote": None,
        "cat_acc_avg": None,
        "cat_f1_macro_avg": None,
        "cat_f1_weighted_avg": None,
    }

    pred_cat_vote = None
    pred_cat_avg = None

    if len(cat_col_idx) > 0 and truth_cat_idx is not None and cat_bin_num is not None and valid_codebooks is not None:
        cat_bits_mean = X_recon_mean[:, num_num:]
        pred_cat_avg = decode_categorical_bits(cat_bits_mean, cat_bin_num, valid_codebooks)
        avg_m = _compute_cat_metrics(pred_cat_avg, truth_cat_idx, cat_mask)
        metrics["cat_acc_avg"] = avg_m["acc"]
        metrics["cat_f1_macro_avg"] = avg_m["f1_macro"]
        metrics["cat_f1_weighted_avg"] = avg_m["f1_weighted"]

        if trial_cat_bits is not None:
            pred_cat_vote = decode_then_vote(
                trial_cat_bits,
                cat_bin_num,
                valid_codebooks,
                tiebreak_indices=pred_cat_avg,
            )
            vote_m = _compute_cat_metrics(pred_cat_vote, truth_cat_idx, cat_mask)
            metrics["cat_acc_vote"] = vote_m["acc"]
            metrics["cat_f1_macro_vote"] = vote_m["f1_macro"]
            metrics["cat_f1_weighted_vote"] = vote_m["f1_weighted"]
        else:
            pred_cat_vote = pred_cat_avg

    return metrics, pred_cat_vote, pred_cat_avg


def get_eval(dataname, X_recon, X_true, truth_cat_idx, num_num, cat_bin_num, mask, oos=False):
    """Backward-compatible wrapper returning (mae, rmse)."""
    metrics, _, _ = evaluate_imputation(
        dataname=dataname,
        X_recon_mean=X_recon,
        X_true=X_true,
        truth_cat_idx=truth_cat_idx,
        num_num=num_num,
        cat_bin_num=cat_bin_num,
        valid_codebooks=None,
        mask=mask,
        trial_cat_bits=None,
        oos=oos,
    )
    return metrics["mae"], metrics["rmse"]