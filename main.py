import argparse
import json
import os
import random
import time
import warnings

import numpy as np
import torch
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.utils.data import DataLoader
from tqdm import tqdm

from dataset import evaluate_imputation, load_dataset, mean_std
from diffusion_utils import impute_mask
from model import Model, VALID_VARIANTS, build_denoise_fn

warnings.filterwarnings("ignore")


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)


def save_json_atomic(payload: dict, path: str) -> None:
    """Write JSON atomically so partial/interrupted sessions never corrupt metrics.json."""
    tmp_path = f"{path}.tmp"
    with open(tmp_path, "w") as f:
        json.dump(payload, f, indent=2)
    os.replace(tmp_path, path)


def run_estep_trials(
    net: torch.nn.Module,
    X_tensor: torch.Tensor,
    mask_tensor: torch.Tensor,
    num_trials: int,
    num_steps: int,
    device: str,
    desc: str,
) -> np.ndarray:
    """Run num_trials RePaint E-step samplings with model already loaded & in eval() mode.

    Returns:
        Array of shape [num_trials, N, dim] scaled by 2 (standardized z-score space).
    """
    mask_float = mask_tensor.float().to(device)
    X_miss = ((1.0 - mask_tensor.float()) * X_tensor).to(device)
    num_samples, dim = X_tensor.shape[0], X_tensor.shape[1]

    rec_trials = []
    for _ in tqdm(range(num_trials), desc=desc):
        rec_X = impute_mask(net, X_miss, mask_tensor, num_samples, dim, num_steps, device)
        rec_X = rec_X * mask_float + X_miss * (1.0 - mask_float)
        rec_trials.append((rec_X.cpu().numpy() * 2.0).astype(np.float32))

    return np.stack(rec_trials, axis=0)  # [T, N, dim]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="D-AttEM Missing Value Imputation")
    parser.add_argument("--dataname", type=str, default="shoppers", help="Name of dataset.")
    parser.add_argument(
        "--variant",
        type=str,
        default="D",
        choices=list(VALID_VARIANTS),
        help="Ablation variant: base, A (Tokenizer), B (Attention), C (D-AttEM_noGate), D (D-AttEM).",
    )
    parser.add_argument("--gpu", type=int, default=0, help="GPU index (-1 for CPU).")
    parser.add_argument("--split_idx", type=int, default=0, help="Mask split index.")
    parser.add_argument("--max_iter", type=int, default=5, help="Maximum EM iterations.")
    parser.add_argument(
        "--end_iter",
        type=int,
        default=None,
        help="Optional exclusive stop iteration for splitting long runs across Kaggle sessions (e.g., --end_iter 3 runs iters 0,1,2).",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume from the last completed EM iteration in ckpt_dir/result_dir.",
    )
    parser.add_argument("--ratio", type=str, default="30", help="Masking ratio.")
    parser.add_argument("--hid_dim", type=int, default=1024, help="MLPDiffusion hidden dimension.")
    parser.add_argument("--mask", type=str, default="MCAR", help="Masking mechanism.")
    parser.add_argument("--num_trials", type=int, default=10, help="Number of E-step sampling trials.")
    parser.add_argument("--num_steps", type=int, default=50, help="Number of diffusion steps.")
    parser.add_argument("--seed", type=int, default=42, help="Global random seed.")
    parser.add_argument(
        "--num_workers",
        type=int,
        default=0,
        help="DataLoader worker processes (0 is fastest on Kaggle T4 x2 for in-RAM tabular datasets).",
    )
    # D-AttEM Transformer hyperparameters (fixed across A/B/C/D for clean component ablation)
    parser.add_argument("--d_model", type=int, default=32, help="Token dimension for D-AttEM.")
    parser.add_argument("--nhead", type=int, default=4, help="Attention heads for D-AttEM.")
    parser.add_argument("--num_layers", type=int, default=2, help="Transformer layers for D-AttEM.")
    parser.add_argument("--dim_ff", type=int, default=64, help="Transformer FFN hidden dimension.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    set_seed(args.seed)

    if args.gpu != -1 and torch.cuda.is_available():
        device = f"cuda:{args.gpu}"
    else:
        device = "cpu"

    dataname = args.dataname
    variant = args.variant
    split_idx = args.split_idx
    hid_dim = args.hid_dim
    mask_type = "MNAR_logistic_T2" if args.mask == "MNAR" else args.mask
    ratio = str(args.ratio)
    num_trials = args.num_trials
    num_steps = args.num_steps

    (
        train_X,
        test_X,
        ori_train_mask,
        ori_test_mask,
        train_num,
        test_num,
        train_cat_idx,
        test_cat_idx,
        train_mask,
        test_mask,
        cat_bin_num,
        valid_codebooks,
    ) = load_dataset(dataname, split_idx, mask_type, ratio)

    mean_X, std_X = mean_std(train_X, train_mask)
    in_dim = train_X.shape[1]
    len_num = train_num.shape[1]
    has_cat = train_cat_idx is not None and cat_bin_num is not None and valid_codebooks is not None

    X = torch.tensor((train_X - mean_X) / std_X / 2.0, dtype=torch.float32)
    X_test = torch.tensor((test_X - mean_X) / std_X / 2.0, dtype=torch.float32)
    mask_train = torch.tensor(train_mask, dtype=torch.bool)
    mask_test = torch.tensor(test_mask, dtype=torch.bool)

    X_true_train = (X.numpy() * 2.0).astype(np.float32)
    X_true_test = (X_test.numpy() * 2.0).astype(np.float32)

    run_tag = f"{num_trials}_{num_steps}_{variant}"
    ckpt_dir = os.path.join("ckpt", dataname, f"rate{ratio}", mask_type, str(split_idx), run_tag)
    result_dir = os.path.join("results", dataname, f"rate{ratio}", mask_type, str(split_idx), run_tag)
    os.makedirs(ckpt_dir, exist_ok=True)
    os.makedirs(result_dir, exist_ok=True)

    # Probe parameter count once
    probe_fn = build_denoise_fn(
        variant=variant,
        d_in=in_dim,
        dim_t=hid_dim,
        d_model=args.d_model,
        nhead=args.nhead,
        num_layers=args.num_layers,
        dim_feedforward=args.dim_ff,
    )
    total_params = sum(p.numel() for p in probe_fn.parameters())
    trainable_params = sum(p.numel() for p in probe_fn.parameters() if p.requires_grad)
    del probe_fn

    print(f"[D-AttEM] Dataset={dataname} | Variant={variant} | Split={split_idx} | Device={device}")
    print(f"[D-AttEM] in_dim={in_dim} (num={len_num}, has_cat={has_cat}) | Params={total_params:,}")

    history = {
        "config": {
            "dataname": dataname,
            "variant": variant,
            "split_idx": split_idx,
            "ratio": ratio,
            "mask_type": mask_type,
            "max_iter": args.max_iter,
            "num_trials": num_trials,
            "num_steps": num_steps,
            "hid_dim": hid_dim,
            "d_model": args.d_model,
            "nhead": args.nhead,
            "num_layers": args.num_layers,
            "dim_ff": args.dim_ff,
            "seed": args.seed,
            "num_workers": args.num_workers,
            "in_dim": in_dim,
            "num_numeric": len_num,
            "has_cat": has_cat,
            "total_params": total_params,
            "trainable_params": trainable_params,
        },
        "iterations": [],
    }

    result_txt_path = os.path.join(result_dir, "result.txt")
    metrics_json_path = os.path.join(result_dir, "metrics.json")

    start_iter = 0
    prev_total_runtime = 0.0

    if args.resume:
        if os.path.exists(metrics_json_path):
            with open(metrics_json_path, "r") as f:
                prev_history = json.load(f)
            prev_iters = prev_history.get("iterations", [])
            completed = 0
            for idx, rec in enumerate(prev_iters):
                npy_path = os.path.join(ckpt_dir, f"iter_{idx + 1}.npy")
                if rec.get("iteration") == idx and os.path.exists(npy_path):
                    completed += 1
                else:
                    break
            if completed > 0:
                start_iter = completed
                history["iterations"] = prev_iters[:completed]
                if completed == len(prev_iters) and "total_runtime_sec" in prev_history:
                    prev_total_runtime = float(prev_history["total_runtime_sec"])
                else:
                    prev_total_runtime = float(
                        sum(
                            it.get("train_time_sec", 0.0)
                            + it.get("sample_time_in_sec", 0.0)
                            + it.get("sample_time_oos_sec", 0.0)
                            for it in history["iterations"]
                        )
                    )
                print(
                    f"[Resume] Found metrics.json with {completed} completed iteration(s) "
                    f"(prev_runtime={prev_total_runtime:.1f}s). Resuming at iteration {start_iter}."
                )
        else:
            # Fallback for earlier interrupted runs that saved iter_{k}.npy before metrics.json existed
            for k in range(args.max_iter - 1, 0, -1):
                if os.path.exists(os.path.join(ckpt_dir, f"iter_{k}.npy")):
                    start_iter = k
                    print(
                        f"[Resume] metrics.json not found, but {os.path.join(ckpt_dir, f'iter_{k}.npy')} exists. "
                        f"Resuming directly at iteration {start_iter} (earlier iterations will not be in metrics.json)."
                    )
                    break

    end_iter = args.max_iter if args.end_iter is None else min(args.end_iter, args.max_iter)

    if start_iter >= args.max_iter:
        print(f"[Resume] All {args.max_iter} iterations already completed. Nothing to run.")
        return

    if start_iter >= end_iter:
        print(f"[Resume] Already reached start_iter={start_iter} >= end_iter={end_iter}. Nothing to run.")
        return

    if start_iter > 0:
        set_seed(args.seed + start_iter)
        if not os.path.exists(result_txt_path):
            with open(result_txt_path, "w") as f:
                f.write(
                    f"# Dataset={dataname} | Variant={variant} | Split={split_idx} | "
                    f"Seed={args.seed} | Params={total_params}\n"
                )
    else:
        with open(result_txt_path, "w") as f:
            f.write(
                f"# Dataset={dataname} | Variant={variant} | Split={split_idx} | "
                f"Seed={args.seed} | Params={total_params}\n"
            )

    total_start = time.time()

    for iteration in range(start_iter, end_iter):
        iter_dir = os.path.join(ckpt_dir, str(iteration))
        os.makedirs(iter_dir, exist_ok=True)
        best_model_path = os.path.join(iter_dir, "model.pt")

        print(f"\n--- Iteration {iteration} / {args.max_iter - 1} ({ckpt_dir}) ---")

        # ------------------------------------------------------------------
        # M-Step: Cold-Start Density Estimation
        # ------------------------------------------------------------------
        if iteration == 0:
            X_miss = (1.0 - mask_train.float()) * X
            train_data = X_miss.numpy().astype(np.float32)
        else:
            prev_path = os.path.join(ckpt_dir, f"iter_{iteration}.npy")
            print(f"Loading X_miss from {prev_path}")
            train_data = (np.load(prev_path) / 2.0).astype(np.float32)

        batch_size = 4096
        train_loader = DataLoader(
            train_data,
            batch_size=batch_size,
            shuffle=True,
            num_workers=args.num_workers,
            pin_memory=(device != "cpu"),
        )

        # Fresh Cold-Start model per EM iteration (exact apple-to-apple with DiffPuter)
        denoise_fn = build_denoise_fn(
            variant=variant,
            d_in=in_dim,
            dim_t=hid_dim,
            d_model=args.d_model,
            nhead=args.nhead,
            num_layers=args.num_layers,
            dim_feedforward=args.dim_ff,
        ).to(device)

        if iteration == start_iter:
            print(denoise_fn)

        model = Model(denoise_fn=denoise_fn, hid_dim=in_dim).to(device)
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-4, weight_decay=0)
        scheduler = ReduceLROnPlateau(optimizer, mode="min", factor=0.9, patience=50)

        model.train()
        num_epochs = 10000 + 1
        best_loss = float("inf")
        patience = 0
        epochs_run = 0

        m_start = time.time()
        pbar = tqdm(range(num_epochs), desc=f"M-step [iter {iteration}]")
        for epoch in pbar:
            epochs_run = epoch + 1
            batch_loss = 0.0
            len_input = 0

            for batch in train_loader:
                inputs = batch.float().to(device, non_blocking=(device != "cpu"))
                loss = model(inputs).mean()

                batch_loss += loss.item() * len(inputs)
                len_input += len(inputs)

                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

            curr_loss = batch_loss / len_input
            scheduler.step(curr_loss)

            if curr_loss < best_loss:
                best_loss = curr_loss
                patience = 0
                torch.save(model.state_dict(), best_model_path)
            else:
                patience += 1
                if patience == 500:
                    print(f"Early stopping at epoch {epoch}")
                    break

            pbar.set_postfix(loss=f"{curr_loss:.5f}", best=f"{best_loss:.5f}")

        train_time_sec = time.time() - m_start

        # ------------------------------------------------------------------
        # E-Step: Load best checkpoint ONCE + model.eval()
        # ------------------------------------------------------------------
        model.load_state_dict(torch.load(best_model_path, map_location=device))
        model.eval()
        net = model.denoise_fn_D
        attn_gate_val = denoise_fn.get_attn_gate()

        # 1. In-sample imputation
        e_in_start = time.time()
        rec_trials_train = run_estep_trials(
            net=net,
            X_tensor=X,
            mask_tensor=mask_train,
            num_trials=num_trials,
            num_steps=num_steps,
            device=device,
            desc=f"E-step In-sample [iter {iteration}]",
        )
        sample_time_in_sec = time.time() - e_in_start

        rec_X_train = rec_trials_train.mean(axis=0)  # [N_train, dim]
        np.save(os.path.join(ckpt_dir, f"iter_{iteration + 1}.npy"), rec_X_train)

        pred_X_train = rec_X_train.copy()
        trial_cat_bits_train = None
        if has_cat:
            pred_X_train[:, len_num:] = pred_X_train[:, len_num:] * std_X[len_num:] + mean_X[len_num:]
            trial_cat_bits_train = (
                rec_trials_train[:, :, len_num:] * std_X[None, None, len_num:] + mean_X[None, None, len_num:]
            )

        in_metrics, train_cat_vote, _ = evaluate_imputation(
            dataname=dataname,
            X_recon_mean=pred_X_train,
            X_true=X_true_train,
            truth_cat_idx=train_cat_idx,
            num_num=len_num,
            cat_bin_num=cat_bin_num,
            valid_codebooks=valid_codebooks,
            mask=ori_train_mask,
            trial_cat_bits=trial_cat_bits_train,
            oos=False,
        )

        # 2. Out-of-sample imputation
        e_oos_start = time.time()
        rec_trials_test = run_estep_trials(
            net=net,
            X_tensor=X_test,
            mask_tensor=mask_test,
            num_trials=num_trials,
            num_steps=num_steps,
            device=device,
            desc=f"E-step Out-of-sample [iter {iteration}]",
        )
        sample_time_oos_sec = time.time() - e_oos_start

        rec_X_test = rec_trials_test.mean(axis=0)  # [N_test, dim]
        pred_X_test = rec_X_test.copy()
        trial_cat_bits_test = None
        if has_cat:
            pred_X_test[:, len_num:] = pred_X_test[:, len_num:] * std_X[len_num:] + mean_X[len_num:]
            trial_cat_bits_test = (
                rec_trials_test[:, :, len_num:] * std_X[None, None, len_num:] + mean_X[None, None, len_num:]
            )

        oos_metrics, test_cat_vote, _ = evaluate_imputation(
            dataname=dataname,
            X_recon_mean=pred_X_test,
            X_true=X_true_test,
            truth_cat_idx=test_cat_idx,
            num_num=len_num,
            cat_bin_num=cat_bin_num,
            valid_codebooks=valid_codebooks,
            mask=ori_test_mask,
            trial_cat_bits=trial_cat_bits_test,
            oos=True,
        )

        # Print & log iteration metrics
        gate_str = f"{attn_gate_val:.5f}" if attn_gate_val is not None else "N/A"
        print(
            f"[Iter {iteration}] gate={gate_str} | "
            f"In-sample MAE={in_metrics['mae']:.5f}, RMSE={in_metrics['rmse']:.5f} | "
            f"OOS MAE={oos_metrics['mae']:.5f}, RMSE={oos_metrics['rmse']:.5f}"
        )
        if has_cat:
            print(
                f"          Cat(Vote) In Acc={in_metrics['cat_acc_vote']:.4f} F1-M={in_metrics['cat_f1_macro_vote']:.4f} | "
                f"OOS Acc={oos_metrics['cat_acc_vote']:.4f} F1-M={oos_metrics['cat_f1_macro_vote']:.4f} "
                f"[Avg OOS Acc={oos_metrics['cat_acc_avg']:.4f}]"
            )

        iter_record = {
            "iteration": iteration,
            "epochs_run": epochs_run,
            "best_loss": float(best_loss),
            "attn_gate": attn_gate_val,
            "train_time_sec": round(train_time_sec, 3),
            "sample_time_in_sec": round(sample_time_in_sec, 3),
            "sample_time_oos_sec": round(sample_time_oos_sec, 3),
            "in_sample": in_metrics,
            "out_of_sample": oos_metrics,
        }
        history["iterations"].append(iter_record)
        history["total_runtime_sec"] = round(prev_total_runtime + (time.time() - total_start), 3)
        save_json_atomic(history, metrics_json_path)

        with open(result_txt_path, "a") as f:
            f.write(
                f"iteration {iteration}, gate: {gate_str}, "
                f"MAE: in-sample: {in_metrics['mae']:.6f}, out-of-sample: {oos_metrics['mae']:.6f} | "
                f"RMSE: in-sample: {in_metrics['rmse']:.6f}, out-of-sample: {oos_metrics['rmse']:.6f}\n"
            )
            if has_cat:
                f.write(
                    f"iteration {iteration}, Cat-Vote: "
                    f"in-acc: {in_metrics['cat_acc_vote']:.6f}, in-f1m: {in_metrics['cat_f1_macro_vote']:.6f}, "
                    f"oos-acc: {oos_metrics['cat_acc_vote']:.6f}, oos-f1m: {oos_metrics['cat_f1_macro_vote']:.6f} | "
                    f"Cat-Avg: oos-acc: {oos_metrics['cat_acc_avg']:.6f}, oos-f1m: {oos_metrics['cat_f1_macro_avg']:.6f}\n"
                )

        # Save final decoded arrays to compressed .npz on the last EM iteration (no CSV overhead)
        if iteration == args.max_iter - 1:
            train_num_imp = (rec_X_train[:, :len_num] * std_X[:len_num] + mean_X[:len_num]).astype(np.float32)
            test_num_imp = (rec_X_test[:, :len_num] * std_X[:len_num] + mean_X[:len_num]).astype(np.float32)

            # Preserve exact observed numeric values
            train_num_obs = ~train_mask[:, :len_num].astype(bool)
            test_num_obs = ~test_mask[:, :len_num].astype(bool)
            train_num_imp[train_num_obs] = train_num[train_num_obs]
            test_num_imp[test_num_obs] = test_num[test_num_obs]

            if has_cat and train_cat_vote is not None and test_cat_vote is not None:
                # Preserve exact observed categorical indices
                info_path = os.path.join("datasets", "Info", f"{dataname}.json")
                with open(info_path, "r") as f:
                    cat_col_idx = json.load(f)["cat_col_idx"]
                train_cat_obs = ~ori_train_mask[:, cat_col_idx].astype(bool)
                test_cat_obs = ~ori_test_mask[:, cat_col_idx].astype(bool)

                train_cat_final = train_cat_vote.copy().astype(np.int64)
                test_cat_final = test_cat_vote.copy().astype(np.int64)
                train_cat_final[train_cat_obs] = train_cat_idx[train_cat_obs]
                test_cat_final[test_cat_obs] = test_cat_idx[test_cat_obs]
            else:
                train_cat_final = np.empty((train_num_imp.shape[0], 0), dtype=np.int64)
                test_cat_final = np.empty((test_num_imp.shape[0], 0), dtype=np.int64)

            npz_path = os.path.join(result_dir, "imputed_final.npz")
            np.savez_compressed(
                npz_path,
                train_num_imputed=train_num_imp,
                test_num_imputed=test_num_imp,
                train_cat_imputed=train_cat_final,
                test_cat_imputed=test_cat_final,
                has_cat=np.array(has_cat, dtype=bool),
            )
            print(f"Saved final imputed arrays to {npz_path}")

    if end_iter < args.max_iter:
        print(
            f"\nPaused cleanly after iteration {end_iter - 1}/{args.max_iter - 1}. "
            f"Run again with --resume to continue. Metrics saved to {metrics_json_path}"
        )
    else:
        print(f"\nCompleted! Metrics saved to {metrics_json_path}")


if __name__ == "__main__":
    main()