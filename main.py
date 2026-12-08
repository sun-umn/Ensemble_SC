"""Entry point: compute the base scorers, train the selectors, and write the RC
curves and AURC table for one dataset/split/seed.

    python3 main.py --data_dir DIR --dataset_name NAME --method main ...
"""
import os
import argparse

import numpy as np
import pandas as pd
import torch
from scipy.special import expit

from base_scorers import calculate_residual, calculate_score_residual, read_data
from rc_plotting import (calc_aurc_coverage, format_float_list, plot_rc_curve_demo,
                         plot_score_distributions, prepare_rc_curve_data)
from selector_training import (LARGE_CALI_MINIBATCH_THRESHOLD, train_aurc_scr, train_aurc_slr,
                               train_mlp_selector, train_sele_scr, train_sele_slr)


NORMALIZATIONS = ["median_mad", "mean_std", "minmax", "sigmoid"]


def fit_normalization(scores_raw, method):
    """Fit a per-column normalization on the calibration scores (N x K).
    Returns (normalized calibration scores, parameters for apply_normalization)."""
    if method == "sigmoid":
        return 1 / (1 + np.exp(-scores_raw)), None
    if method == "median_mad":
        med = np.median(scores_raw, axis=0, keepdims=True)
        mad = 1.4826 * np.median(np.abs(scores_raw - med), axis=0, keepdims=True) + 1e-6
        mad = np.clip(mad, 1e-3, None)
        return expit((scores_raw - med) / mad), (med, mad)
    if method == "mean_std":
        # median_mad with the median swapped for the mean and the MAD for the standard
        # deviation; 1.4826*MAD estimates sigma for Gaussian data, so the two agree on
        # a clean column and diverge only through the tails.
        mu = scores_raw.mean(axis=0, keepdims=True)
        sd = scores_raw.std(axis=0, keepdims=True) + 1e-6
        sd = np.clip(sd, 1e-3, None)
        return expit((scores_raw - mu) / sd), (mu, sd)
    if method == "minmax":
        mins = scores_raw.min(axis=0, keepdims=True)
        maxs = scores_raw.max(axis=0, keepdims=True)
        denom = (maxs - mins) + 1e-8
        return (scores_raw - mins) / denom, (mins, denom)
    raise ValueError("Unknown normalization: {}".format(method))


def apply_normalization(scores_raw, method, params):
    """Apply a normalization fitted by fit_normalization to new scores."""
    if method == "sigmoid":
        return 1 / (1 + np.exp(-scores_raw))
    if method == "median_mad":
        med, mad = params
        return expit((scores_raw - med) / mad)
    if method == "mean_std":
        mu, sd = params
        return expit((scores_raw - mu) / sd)
    if method == "minmax":
        mins, denom = params
        return (scores_raw - mins) / denom
    raise ValueError("Unknown normalization: {}".format(method))


def main(args):
    # set the random seed
    sd = args.seed
    torch.manual_seed(sd)
    np.random.seed(sd)

    def resolve_param(specific_value, fallback_value):
        return fallback_value if specific_value is None else specific_value

    tau_soft_linear = resolve_param(args.tau_soft_linear, args.tau_soft)
    tau_soft_smooth = resolve_param(args.tau_soft_smooth, args.tau_soft)
    beta_aurc_linear = resolve_param(args.beta_aurc_linear, args.beta_aurc)
    beta_aurc_smooth = resolve_param(args.beta_aurc_smooth, args.beta_aurc)
    aurc_weight_type_linear = resolve_param(args.aurc_weight_type_linear, args.aurc_weight_type)
    aurc_weight_type_smooth = resolve_param(args.aurc_weight_type_smooth, args.aurc_weight_type)

    beta_sele_linear = resolve_param(args.beta_sele_linear, args.beta_sele)
    beta_sele_smooth = resolve_param(args.beta_sele_smooth, args.beta_sele)
    temp_sele_linear = resolve_param(args.temp_sele_linear, args.temp_sele)
    temp_sele_smooth = resolve_param(args.temp_sele_smooth, args.temp_sele)

    # Learned-MLP loss variants: SELE-MLP temperature, AURC-MLP soft-rank temp + weight type.
    temp_mlp_sele = resolve_param(args.temp_mlp_sele, args.temp_sele)
    tau_soft_mlp_aurc = resolve_param(args.tau_soft_mlp_aurc, args.tau_soft)
    aurc_weight_type_mlp = resolve_param(args.aurc_weight_type_mlp, args.aurc_weight_type)
    
    
    # main_experiment.py builds the full leaf dir and passes it in as --save_root.
    # Only append repeat-N here.
    save_root = args.save_root
    if args.repeat is not None:
        save_root = os.path.join(save_root, f"repeat-{args.repeat}")
    

    
    # Create output directory
    os.makedirs(save_root, exist_ok=True)
    is_memmap = False
    if args.dataset_name == "imagenet-c":
        is_memmap = True

    
    

    load_data_root = args.data_dir
    in_logits, in_labels, in_features, last_layer_weights, last_layer_bias = read_data(load_data_root, True, is_memmap=is_memmap)
    # Get calibration set indices
    in_set_length = in_features.shape[0]
    all_indices = np.arange(in_set_length)

   
    shuffled_indices = np.random.permutation(all_indices)

    eval_size = int(in_set_length * args.eval_size)
    eval_indices = shuffled_indices[:eval_size]
    val_size = int(in_set_length * 0.1)
    val_indices = shuffled_indices[eval_size:eval_size + val_size]
    if args.cali_size <= 1:
        cali_size_abs = int(in_set_length * args.cali_size)
    else:
        cali_size_abs = int(args.cali_size)

    
    cali_indices = shuffled_indices[eval_size + val_size : eval_size + val_size + cali_size_abs]

    print(f"{args.dataset_name}: cali={len(cali_indices)}, val={len(val_indices)}, "
                f"eval={len(eval_indices)}, normalization={args.normalization}")



    mode = args.mode
    if mode == "val":
        to_use_indices = val_indices
    else:
        to_use_indices = eval_indices


    vim_dim = min(in_logits.shape[1], in_features.shape[1]-1)
    
    # Compute model predictions and ground truth (+1 / -1)
    base_model_preds = np.argmax(in_logits, axis=1)
    y_true = 2 * (base_model_preds == in_labels).astype(np.float32) - 1  # +1 or -1
    
    cali_features = in_features[cali_indices, :]
    cali_logits = in_logits[cali_indices, :]
    cali_labels = in_labels[cali_indices]

    to_use_features = in_features[to_use_indices, :]
    to_use_logits = in_logits[to_use_indices, :]
    to_use_labels = in_labels[to_use_indices]

    
    
    
    # Calculate Scores and Residuals
    function_list = args.function_list
    cali_scores_dict, _ = calculate_score_residual(
        cali_logits, cali_labels, cali_features, last_layer_weights, last_layer_bias,
        clean_set_features=cali_features, clean_set_logits=cali_logits, vim_dim=vim_dim, function_list=function_list,
        knn_exclude_self=True
    )
    eval_scores_dict, eval_residuals_dict = calculate_score_residual(
        to_use_logits, to_use_labels, to_use_features, last_layer_weights, last_layer_bias,
        clean_set_features=cali_features, clean_set_logits=cali_logits, vim_dim=vim_dim, function_list=function_list
    )
    
    # Build the Ensemble Aggregator
    methods_for_ensemble = list(eval_scores_dict.keys())
    
    # Build the raw scores matrix (N × K)
    scores_raw = np.stack([cali_scores_dict[m] for m in methods_for_ensemble], axis=1)
    X_calib_normalized, norm_params = fit_normalization(scores_raw, args.normalization)
    y_calib = y_true[cali_indices]

    scores_raw_eval = np.stack([eval_scores_dict[m] for m in methods_for_ensemble], axis=1)

    plot_score_distributions(
        X_calib_normalized,
        os.path.join(save_root, f"{args.normalization}-distribution_of_all_columns.png"))

    

    

    X_eval_normalized = apply_normalization(scores_raw_eval, args.normalization, norm_params)


    
    
    
    
    # Train ensemble using all methods for comparison


    if args.batch_size != None:
        is_minibatch = True
    else:
        is_minibatch = False
    
    # ============================================================================
    # NEW: AURC Loss Methods (Based on Zhou et al. ICML 2025)
    # ============================================================================
    
    if args.method in ["all", "main", "aurc_scr"]:
        print("Training AURC-SCR")
        
        weights_aurc_scr = train_aurc_scr(
            X_calib_normalized,
            y_calib,
            lr=args.ensemble_lr,
            num_epochs=args.ensemble_epochs,
            device=args.device,
            weight_norm=args.weight_norm,
            optimizer_type=args.optimizer,
            save_root=save_root,
            tau_soft=tau_soft_linear,
            aurc_weight_type=aurc_weight_type_linear,
            is_minibatch=is_minibatch,
            batch_size=args.batch_size
        )
        
        # Save weights
        np.savetxt(f"{save_root}/weights_aurc_scr.csv", weights_aurc_scr, delimiter=",")
        
        # Compute ensemble scores
        ensemble_scores_aurc_scr = X_eval_normalized @ weights_aurc_scr
        
        # Add to results
        eval_scores_dict["aurc_scr"] = ensemble_scores_aurc_scr
        eval_residuals_dict["aurc_scr"] = calculate_residual(base_model_preds[to_use_indices], to_use_labels)
    
    if args.method in ["all", "main", "aurc_slr"]:
        print("Training AURC-SLR")
        
        weights_aurc_slr, gamma_aurc_slr = train_aurc_slr(
            X_calib_normalized,
            y_calib,
            beta=beta_aurc_smooth,
            lr=args.ensemble_lr,
            num_epochs=args.ensemble_epochs,
            device=args.device,
            weight_norm=args.weight_norm,
            optimizer_type=args.optimizer,
            save_root=save_root,
            tau_soft=tau_soft_smooth,
            aurc_weight_type=aurc_weight_type_smooth,
            is_minibatch=is_minibatch,
            batch_size=args.batch_size
        )
        
        # Save weights and thresholds
        np.savetxt(f"{save_root}/weights_aurc_slr.csv", weights_aurc_slr, delimiter=",")
        np.savetxt(f"{save_root}/gamma_aurc_slr.csv", gamma_aurc_slr, delimiter=",")
        
        # Compute ensemble scores with tanh transformation
        ensemble_scores_aurc_slr = np.tanh((X_eval_normalized - gamma_aurc_slr) / beta_aurc_smooth) @ weights_aurc_slr
        
        # Add to results
        eval_scores_dict["aurc_slr"] = ensemble_scores_aurc_slr
        eval_residuals_dict["aurc_slr"] = calculate_residual(base_model_preds[to_use_indices], to_use_labels)

    # ============================================================================
    # End of AURC Loss Methods
    # ============================================================================

    # ============================================================================
    # SELE Loss Methods (Based on Franc, Prusa, Voracek, JMLR 2021)
    # ============================================================================

    if args.method in ["all", "main", "sele", "sele_scr"]:
        print("Training SELE-SCR")

        weights_sele_scr = train_sele_scr(
            X_calib_normalized,
            y_calib,
            lr=args.ensemble_lr,
            num_epochs=args.ensemble_epochs,
            device=args.device,
            weight_norm=args.weight_norm,
            optimizer_type=args.optimizer,
            save_root=save_root,
            is_minibatch=is_minibatch,
            batch_size=args.batch_size,
            temperature=temp_sele_linear
        )

        # Save weights
        np.savetxt(f"{save_root}/weights_sele_scr.csv", weights_sele_scr, delimiter=",")

        # Compute ensemble scores
        ensemble_scores_sele_scr = X_eval_normalized @ weights_sele_scr

        # Add to results
        eval_scores_dict["sele_scr"] = ensemble_scores_sele_scr
        eval_residuals_dict["sele_scr"] = calculate_residual(base_model_preds[to_use_indices], to_use_labels)

    if args.method in ["all", "main", "sele", "sele_slr"]:
        print("Training SELE-SLR")

        weights_sele_slr, gamma_sele_slr = train_sele_slr(
            X_calib_normalized,
            y_calib,
            beta=beta_sele_smooth,
            lr=args.ensemble_lr,
            num_epochs=args.ensemble_epochs,
            device=args.device,
            weight_norm=args.weight_norm,
            optimizer_type=args.optimizer,
            save_root=save_root,
            is_minibatch=is_minibatch,
            batch_size=args.batch_size,
            temperature=temp_sele_smooth
        )

        # Save weights and thresholds
        np.savetxt(f"{save_root}/weights_sele_slr.csv", weights_sele_slr, delimiter=",")
        np.savetxt(f"{save_root}/gamma_sele_slr.csv", gamma_sele_slr, delimiter=",")

        # Compute ensemble scores with tanh transformation
        ensemble_scores_sele_slr = np.tanh((X_eval_normalized - gamma_sele_slr) / beta_sele_smooth) @ weights_sele_slr

        # Add to results
        eval_scores_dict["sele_slr"] = ensemble_scores_sele_slr
        eval_residuals_dict["sele_slr"] = calculate_residual(base_model_preds[to_use_indices], to_use_labels)

    # ============================================================================
    # End of SELE Loss Methods
    # ============================================================================

    # ============================================================================
    # MLP Selector Baseline (feature-embedding based, BCE)
    # ============================================================================
    if args.method in ["all", "main", "mlp_selector"]:
        print("Training CE-MLP")

        cali_binary = ((y_calib + 1.0) / 2.0).astype(np.int64)  # +1 -> 1 (correct), -1 -> 0
        is_small_cali = args.dataset_name in ("sst2", "caltech")
        mlp_eval_scores = train_mlp_selector(
            cali_inputs=cali_logits,
            cali_labels_binary=cali_binary,
            eval_inputs=to_use_logits,
            device=args.device,
            is_small=is_small_cali,
            lbfgs_max_iter=500,
            adam_total_steps=3000,
            batch_size=1024,
            lr=1e-3,
            optimizer_type=args.optimizer,
            save_root=save_root,
            dataset_name=args.dataset_name,
        )
        eval_scores_dict["mlp_selector"] = mlp_eval_scores
        eval_residuals_dict["mlp_selector"] = calculate_residual(base_model_preds[to_use_indices], to_use_labels)

    # ============================================================================
    # SELE-MLP Baseline (scalar-head MLP trained with the SELE proxy)
    # ============================================================================
    if args.method in ["all", "main", "mlp_sele"]:
        print("Training SELE-MLP")

        cali_binary = ((y_calib + 1.0) / 2.0).astype(np.int64)  # +1 -> 1 (correct), -1 -> 0
        # Large cali sets fall back to minibatch Adam ('auto' + is_small=False); the O(N^2)
        # SELE loss is infeasible in full-batch LBFGS on them. Smaller sets keep full-batch LBFGS.
        is_small_cali = cali_features.shape[0] < LARGE_CALI_MINIBATCH_THRESHOLD
        mlp_sele_scores = train_mlp_selector(
            cali_inputs=cali_logits,
            cali_labels_binary=cali_binary,
            eval_inputs=to_use_logits,
            device=args.device,
            is_small=is_small_cali,
            lbfgs_max_iter=500,
            adam_total_steps=3000,
            batch_size=1024,
            lr=1e-3,
            optimizer_type="auto",
            save_root=save_root,
            dataset_name=args.dataset_name,
            loss_type="sele",
            temperature=temp_mlp_sele,
        )
        eval_scores_dict["mlp_sele"] = mlp_sele_scores
        eval_residuals_dict["mlp_sele"] = calculate_residual(base_model_preds[to_use_indices], to_use_labels)

    # ============================================================================
    # AURC-MLP Baseline (scalar-head MLP trained with the AURC digamma/harmonic/alt estimator)
    # ============================================================================
    if args.method in ["all", "main", "mlp_aurc"]:
        print("Training AURC-MLP")

        cali_binary = ((y_calib + 1.0) / 2.0).astype(np.int64)  # +1 -> 1 (correct), -1 -> 0
        # Large cali sets fall back to minibatch Adam ('auto' + is_small=False); the O(N^2)
        # AURC loss is infeasible in full-batch LBFGS on them. Smaller sets keep full-batch LBFGS.
        is_small_cali = cali_features.shape[0] < LARGE_CALI_MINIBATCH_THRESHOLD
        mlp_aurc_scores = train_mlp_selector(
            cali_inputs=cali_logits,
            cali_labels_binary=cali_binary,
            eval_inputs=to_use_logits,
            device=args.device,
            is_small=is_small_cali,
            lbfgs_max_iter=500,
            adam_total_steps=3000,
            batch_size=1024,
            lr=1e-3,
            optimizer_type="auto",
            save_root=save_root,
            dataset_name=args.dataset_name,
            loss_type="aurc",
            tau_soft=tau_soft_mlp_aurc,
            aurc_weight_type=aurc_weight_type_mlp,
        )
        eval_scores_dict["mlp_aurc"] = mlp_aurc_scores
        eval_residuals_dict["mlp_aurc"] = calculate_residual(base_model_preds[to_use_indices], to_use_labels)

    # AURC.csv rows: base scorers in computation order, then learned selectors in training order.
    method_name_list = list(eval_scores_dict)

    # Generate RC curve
    fig_name = f"{args.dataset_name}-RC-test.json"
    save_path = os.path.join(save_root, fig_name)
    prepare_rc_curve_data(
        eval_scores_dict, eval_residuals_dict, save_path,
        method_name_list=method_name_list
    )
    
    # Calculate AURC
    fig_name = f"{args.dataset_name}-RC-test.png"
    save_path = os.path.join(save_root, fig_name)
    coverage_dict, residual_dict = plot_rc_curve_demo(
        eval_scores_dict, eval_residuals_dict, save_path,
        method_name_list=method_name_list
    )
    alphas = [0.1, 0.5, 1]
    aurc_res_dict = {"alpha": alphas}
    for method_name in method_name_list:
        coverage_array, residual_array = coverage_dict[method_name], residual_dict[method_name]
        aurc_partial_list = calc_aurc_coverage(coverage_array, residual_array, alphas)
        aurc_res_dict[method_name] = format_float_list(aurc_partial_list)

    
    save_aurc_dir = os.path.join(save_root, "AURC.csv")
    df = pd.DataFrame.from_dict(aurc_res_dict).T
    df.to_csv(save_aurc_dir, index=True, header=False)
    print(f"Saved results to {save_root}")


if __name__ == "__main__":
    
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--data_dir", dest="data_dir", type=str,
        default="/scratch.global/zhan9381/EnsembleSC/collecteddata/ImageNet/collected_data",
        help="Folder where the collected logits data are located."
    )
    parser.add_argument(
        "--cali_size", dest="cali_size", type=float,
        default=0.5,
        help="Calibration data size used to determine the OOD score hyperparams."
    )
    parser.add_argument(
        "--eval_size", dest="eval_size", type=float,
        default=0.4,
        help="Evaluation data size used to determine the OOD score hyperparams."
    )
    parser.add_argument(
        "--beta_aurc", type=float, default=1.0,
        help="Temperature parameter for tanh approximation in AURC smooth method"
    )
    parser.add_argument(
        "--ensemble_lr", type=float, default=1, 
        help="Learning rate for ensemble aggregator training."
    )
    parser.add_argument(
        "--ensemble_epochs", type=int, default=10, 
        help="Number of epochs for ensemble aggregator training."
    )
    parser.add_argument(
        "--device", type=str, default="cuda", 
        help="Device for training (cpu or cuda)."
    )
    parser.add_argument(
        "--normalization", type=str, default="median_mad", choices=NORMALIZATIONS,
        help="Normalization method"
    )
    parser.add_argument(
        "--weight_norm", type=str, default="abs", choices=["sigmoid", "l1", "l2", "linf", "square", "abs", "softmax"],
        help="Weight normalization method: sigmoid (0-1), l1 (L1 norm=1), l2 (L2 norm=1), linf (L∞ norm=1), softmax (softmax)"
    )
    parser.add_argument(
        "--optimizer", type=str, default="lbfgs", 
        choices=["adam", "adamw", "lbfgs", "rmsprop", "sgd", "adamax", "nadam"],
        help="Optimizer type for ranking method. Recommendations: adamw (robust), lbfgs (fast convergence), rmsprop (stable)"
    )
    parser.add_argument(
        "--tau_soft", type=float, default=0.1,
        help="Temperature parameter for soft ranking in AURC loss. Smaller = sharper ranking approximation."
    )
    parser.add_argument(
        "--tau_soft_linear", type=float, default=None,
        help="Variant-specific tau_soft for AURC linear. Falls back to --tau_soft."
    )
    parser.add_argument(
        "--tau_soft_smooth", type=float, default=None,
        help="Variant-specific tau_soft for AURC smooth. Falls back to --tau_soft."
    )
    parser.add_argument(
        "--aurc_weight_type", type=str, default="alternative",
        choices=["digamma", "harmonic", "alternative"],
        help="AURC weight computation method: digamma (exact), harmonic (approximation), alternative (lower bound)"
    )
    parser.add_argument(
        "--aurc_weight_type_linear", type=str, default=None,
        choices=["digamma", "harmonic", "alternative"],
        help="Variant-specific AURC weight type for AURC linear. Falls back to --aurc_weight_type."
    )
    parser.add_argument(
        "--aurc_weight_type_smooth", type=str, default=None,
        choices=["digamma", "harmonic", "alternative"],
        help="Variant-specific AURC weight type for AURC smooth. Falls back to --aurc_weight_type."
    )
    parser.add_argument(
        "--beta_sele", type=float, default=1.0,
        help="Temperature parameter for the smooth SELE tanh transform; variant-specific values can override it."
    )
    parser.add_argument(
        "--temp_sele", type=float, default=1.0,
        help="Temperature parameter for SELE softplus smoothing; variant-specific values can override it."
    )
    parser.add_argument(
        "--beta_aurc_linear", type=float, default=None,
        help="Variant-specific beta for AURC linear. Only used for bookkeeping; falls back to --beta_aurc."
    )
    parser.add_argument(
        "--beta_aurc_smooth", type=float, default=None,
        help="Variant-specific beta for AURC smooth. Falls back to --beta_aurc."
    )
    parser.add_argument(
        "--beta_sele_linear", type=float, default=None,
        help="Variant-specific beta for the SELE linear family. Currently only kept for compatibility; falls back to --beta_sele."
    )
    parser.add_argument(
        "--beta_sele_smooth", type=float, default=None,
        help="Variant-specific beta for the SELE smooth tanh transform. Falls back to --beta_sele."
    )
    parser.add_argument(
        "--temp_sele_linear", type=float, default=None,
        help="Variant-specific temperature for the SELE linear softplus surrogate. Falls back to --temp_sele."
    )
    parser.add_argument(
        "--temp_sele_smooth", type=float, default=None,
        help="Variant-specific temperature for the SELE smooth softplus surrogate. Falls back to --temp_sele."
    )
    parser.add_argument(
        "--temp_mlp_sele", type=float, default=None,
        help="SELE softplus temperature for the SELE-MLP baseline. Falls back to --temp_sele."
    )
    parser.add_argument(
        "--tau_soft_mlp_aurc", type=float, default=None,
        help="Soft-rank temperature for the AURC-MLP baseline. Falls back to --tau_soft."
    )
    parser.add_argument(
        "--aurc_weight_type_mlp", type=str, default=None,
        choices=["digamma", "harmonic", "alternative"],
        help="AURC weight type for the AURC-MLP baseline (digamma/harmonic/alternative). Falls back to --aurc_weight_type."
    )
    parser.add_argument(
        "--dataset_name", type=str, default="imagenet")
    parser.add_argument(
        "--mode", type=str, default="val")
    parser.add_argument(
        "--method", type=str, default="all",
        choices=["all", "main", "sele",
                 "aurc_scr", "aurc_slr",
                 "sele_scr", "sele_slr",
                 "mlp_selector", "mlp_sele", "mlp_aurc"],
        help="Which method(s) to train. 'main' trains the 4 ensemble variants (SELE/AURC x SCR/SLR) + mlp_selector/mlp_sele/mlp_aurc."
    )
    parser.add_argument(
        "--seed", type=int, default=42,
        help="Random seed for data split and training."
    )
    parser.add_argument(
        "--repeat", type=int, default=None,
        help="Optional repeat index (used to separate outputs when averaging)."
    )
    parser.add_argument(
        "--save_root", type=str, default="/scratch.global/chen8596/check"
    )
    parser.add_argument("--function_list", nargs="+", default=None,
                    help="list of functions, e.g. --function_list max_logit max_sr doctor")
    parser.add_argument("--batch_size", type=int, default=None,
                    help="Batch size for minibatch training. If None, use full batch.")

    args = parser.parse_args()

    main(args)
