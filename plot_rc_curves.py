import sys, os
dir_path = os.path.abspath(".")
sys.path.append(dir_path)
import numpy as np
import pandas as pd
import argparse
import torch
import scipy.stats as sstats
from numpy.linalg import pinv
from sklearn.covariance import EmpiricalCovariance
from scipy.special import logsumexp
import torch.nn.functional as F
import faiss
import torch.optim as optim
from torch.optim import Adam, LBFGS, AdamW, RMSprop, SGD, Adamax, NAdam
import matplotlib.pyplot as plt
from matplotlib.ticker import FormatStrFormatter
import matplotlib.colors as mcolors
import seaborn as sns
from scipy.stats import boxcox, norm
from sklearn.preprocessing import QuantileTransformer
import sys
from torch.utils.data import DataLoader, TensorDataset, WeightedRandomSampler
from scipy.special import expit 
import json 
import pickle
sns.set_theme()
COLORS = list(mcolors.TABLEAU_COLORS)
CF_METHOD_STR_LIST = []
PLOT_SYMBOL_DICT = {}

def format_float_list(float_list):
    res = []
    for number in float_list:
        res.append("%.03f" % number)
    return res


def format_path_value(value):
    if isinstance(value, float):
        if value.is_integer():
            return str(int(value))
        return format(value, "g")
    return str(value)

def calc_aurc_coverage(coverage_array, sc_risk_array, alphas=[0.1,  0.5, 1.0]):
    total_len = len(coverage_array)
    res_list = []
    for alpha in alphas:
        end_idx = int(alpha * total_len)
        coverage_slice = coverage_array[-end_idx:]
        risk_slice = sc_risk_array[-end_idx:]
        AUC = np.sum(risk_slice) / len(coverage_slice) * 100
        res_list.append(AUC)
    return res_list

def calculate_residual(pred, label):
    pred_tensor = torch.from_numpy(pred)
    label_tensor = torch.from_numpy(label)
    predict_correct_bool = pred_tensor == label_tensor
    residual_tensor = torch.where(predict_correct_bool, 0, 1)
    return residual_tensor.cpu().numpy()

def get_sirc_params(unc_mean, unc_std):
    a = unc_mean - 3 * unc_std
    b = 1/ (unc_std + 1e-12)
    return a, b

def sirc(s1, s2, a, b, s1_max=1):
    s1_tensor = torch.from_numpy(s1)
    s2_tensor = torch.from_numpy(s2)
    soft = torch.log(torch.clamp(s1_max - s1_tensor, min=1e-7))
    additional = torch.logaddexp(
        torch.zeros(len(s2_tensor)),
        -b * (s2_tensor - a) 
    )
    score = - soft - additional  # return as confidence
    return score.cpu().numpy()

def calculate_score_residual(
    logits, labels, features, weights, bias,
    clean_set_features, clean_set_logits, vim_dim=64, function_list=None,
    knn_exclude_self=False
):

    if function_list is None:
            function_list = [
                "max_logit", "max_sr", "doctor", "entropy",
                "vim", "sirc", "energy", "knn", "raw_margin", "geo_margin"
            ]
    scores_dict = {}
    residuals_dict = {}

    # Compute weight norms etc.
    bias_aug = bias[:, np.newaxis]
    weight_aug = np.concatenate([weights, bias_aug], axis=1)
    weight_norm = np.linalg.norm(weight_aug, axis=1)

    print("1", vim_dim)

    # Prepare for some methods
    in_d_sampled_features = clean_set_features
    in_d_sampled_logits = clean_set_logits
    w, b = weights, bias
    u = -np.matmul(pinv(w), b)

    # --- Method: max_logit ---
    if "max_logit" in function_list:
        logits_tensor = torch.from_numpy(logits).to(dtype=torch.float)
        max_logit_scores = np.amax(logits, axis=1)
        max_logit_pred = np.argmax(logits, axis=1)
        max_logit_residuals = calculate_residual(max_logit_pred, labels)
        method_name = "max_logit"
        scores_dict[method_name] = max_logit_scores
        residuals_dict[method_name] = max_logit_residuals
        if method_name not in CF_METHOD_STR_LIST:
            CF_METHOD_STR_LIST.append(method_name)
            PLOT_SYMBOL_DICT[method_name] = [1, None, r"$RL_{max}$", "dashed"]

    # --- Method: max_sr ---
    if "max_sr" in function_list:
        sr = torch.softmax(logits_tensor, dim=1)
        max_sr_scores = torch.amax(sr, dim=1).numpy()
        max_sr_pred = max_logit_pred
        max_sr_residuals = calculate_residual(max_sr_pred, labels)
        method_name = "max_sr"
        scores_dict[method_name] = max_sr_scores
        residuals_dict[method_name] = max_sr_residuals
        if method_name not in CF_METHOD_STR_LIST:
            CF_METHOD_STR_LIST.append(method_name)
            PLOT_SYMBOL_DICT[method_name] = [0, "o", r"$SR_{max}$", "solid"]

    # --- Method: doctor ---
    if "doctor" in function_list:
        gx_hat_sqrt = torch.linalg.norm(sr, dim=1, ord=2)
        gx_hat = gx_hat_sqrt ** 2
        doctor_scores = - (torch.ones_like(gx_hat) - gx_hat) / gx_hat
        doctor_scores = doctor_scores.numpy()
        doctor_residuals = max_logit_residuals
        method_name = "doctor"
        scores_dict[method_name] = doctor_scores
        residuals_dict[method_name] = doctor_residuals
        if method_name not in CF_METHOD_STR_LIST:
            CF_METHOD_STR_LIST.append(method_name)
            PLOT_SYMBOL_DICT[method_name] = [1, None, r"$SR_{doctor}$", "solid"]

    # --- Method: entropy ---
    if "entropy" in function_list:
        entropy_scores = sstats.entropy(sr.cpu().numpy(), axis=1) * (-1)
        entropy_residuals = max_logit_residuals
        method_name = "entropy"
        scores_dict[method_name] = entropy_scores
        residuals_dict[method_name] = entropy_residuals
        if method_name not in CF_METHOD_STR_LIST:
            CF_METHOD_STR_LIST.append(method_name)
            PLOT_SYMBOL_DICT[method_name] = [2, None, r"$SR_{ent}$", "solid"]

    # --- Method: vim ---
    if "vim" in function_list:
        ec = EmpiricalCovariance(assume_centered=True)
        ec.fit(in_d_sampled_features - u)
        eig_vals, eigen_vectors = np.linalg.eig(ec.covariance_)
        NS = np.ascontiguousarray(
            (eigen_vectors.T[np.argsort(eig_vals * -1)[vim_dim:]]).T)
        vim_res_scores = (-1) * np.linalg.norm(np.matmul(features - u, NS), axis=-1)
        vlogit_id_train = np.linalg.norm(np.matmul(in_d_sampled_features-u, NS), axis=-1)
        alpha = in_d_sampled_logits.max(axis=-1).mean() / vlogit_id_train.mean()
        vlogit_id_val = np.linalg.norm(np.matmul(features-u, NS), axis=-1) * alpha
        energy_id_val = logsumexp(logits, axis=-1)
        vim_scores = -vlogit_id_val + energy_id_val
        vim_residuals = max_logit_residuals
        method_name = "vim"
        scores_dict[method_name] = vim_scores
        residuals_dict[method_name] = vim_residuals
        if method_name not in CF_METHOD_STR_LIST:
            CF_METHOD_STR_LIST.append(method_name)
            PLOT_SYMBOL_DICT[method_name] = [6, None, r"$ViM$", "dashed"]
    
    # --- Method: sirc ---
    if "sirc" in function_list:
        s2_mean, s2_std = np.mean(vim_res_scores), np.std(vim_res_scores)
        a, b = get_sirc_params(s2_mean, s2_std)
        sirc_scores = sirc(
            max_sr_scores, vim_res_scores, a, b, s1_max=1
        )
        sirc_residuals = max_logit_residuals
        method_name = "sirc"
        scores_dict[method_name] = sirc_scores
        residuals_dict[method_name] = sirc_residuals
        if method_name not in CF_METHOD_STR_LIST:
            CF_METHOD_STR_LIST.append(method_name)
            PLOT_SYMBOL_DICT[method_name] = [7, None, r"$SIRC$", "solid"]

    # --- Method: knn ---
    if "knn" in function_list:
        # 1-NN distance to the clean set. When the query set *is* the clean set,
        # every point matches itself at distance 0, so retrieve one extra
        # neighbour and drop that self-match.
        K = 2 if knn_exclude_self else 1
        knn_feats = F.normalize(
            torch.from_numpy(clean_set_features).to(dtype=torch.float), dim=-1, p=2
        ).cpu().numpy()
        index = faiss.IndexFlatL2(knn_feats.shape[-1])
        index.add(knn_feats)
        normed_features = F.normalize(
            torch.from_numpy(features).to(dtype=torch.float), dim=-1, p=2
        ).cpu().numpy()
        D, _ = index.search(normed_features, K)
        knn_uncertainty = torch.tensor(D[:, -1])
        knn_scores = -1 * knn_uncertainty.numpy()
        knn_residuals = max_logit_residuals
        method_name = "knn"
        scores_dict[method_name] = knn_scores
        residuals_dict[method_name] = knn_residuals
        if method_name not in CF_METHOD_STR_LIST:
            CF_METHOD_STR_LIST.append(method_name)
            PLOT_SYMBOL_DICT[method_name] = [8, None, r"$KNN$", "dashed"]

    # --- Method: energy ---
    if "energy" in function_list:
        energy_score = torch.logsumexp(
            torch.from_numpy(logits).to(dtype=torch.float), 
        dim=-1).numpy()
        energy_residuals = max_logit_residuals
        method_name = "energy"
        scores_dict[method_name] = energy_score
        residuals_dict[method_name] = energy_residuals
        if method_name not in CF_METHOD_STR_LIST:
            CF_METHOD_STR_LIST.append(method_name)
            PLOT_SYMBOL_DICT[method_name] = [9, None, r"$Energy$", "dashed"]

    # --- Method: raw_margin ---
    if "raw_margin" in function_list:
        values, indices = torch.topk(logits_tensor, 2, axis=1)
        raw_margin_scores = (values[:, 0] - values[:, 1]).cpu().numpy()
        raw_margin_pred = max_logit_pred
        raw_margin_residuals = calculate_residual(raw_margin_pred, labels)
        method_name = "raw_margin"
        scores_dict[method_name] = raw_margin_scores
        residuals_dict[method_name] = raw_margin_residuals
        if method_name not in CF_METHOD_STR_LIST:
            CF_METHOD_STR_LIST.append(method_name)
            PLOT_SYMBOL_DICT[method_name] = [4, "p", r"$RL_{conf-M}$", "solid"]
        
    # --- Method: geo_margin ---
    if "geo_margin" in function_list:
        geo_distance = logits / weight_norm[np.newaxis, :]
        geo_values, geo_indices = torch.topk(torch.from_numpy(geo_distance).to(dtype=torch.float), 2, axis=1)
        geo_margin_scores = (geo_values[:, 0] - geo_values[:, 1]).cpu().numpy()
        geo_margin_pred = geo_indices[:, 0].cpu().numpy()
        geo_margin_residuals = calculate_residual(geo_margin_pred, labels)
        method_name = "geo_margin"
        scores_dict[method_name] = geo_margin_scores
        residuals_dict[method_name] = geo_margin_residuals
        if method_name not in CF_METHOD_STR_LIST:
            CF_METHOD_STR_LIST.append(method_name)
            PLOT_SYMBOL_DICT[method_name] = [3, "p", r"$RL_{geo-M}$", "solid"]


    
    return scores_dict, residuals_dict

def read_data(dir, load_classifier_weight=False, is_memmap=False):
    if not is_memmap:
        try:
            raw_logits = np.load(os.path.join(dir, "logits.npy"))
        except:
            raw_logits = np.load(os.path.join(dir, "pred_logits.npy"))
        labels = np.load(os.path.join(dir, "labels.npy"))
        features = np.load(os.path.join(dir, "features.npy"))
    else:
        raw_logits = np.memmap(os.path.join(dir, "pred_logits.npy"),
                       dtype=np.float32, mode="r", shape=(850000, 1000))
        labels = np.memmap(os.path.join(dir, "pred_labels.npy"),
                        dtype=np.float32, mode="r",  shape=(850000, ))
        features = np.memmap(os.path.join(dir, "pred_features.npy"),
                        dtype=np.float32, mode="r",  shape=(850000, 2048))
    

    if load_classifier_weight:
        last_layer_weights = np.load(os.path.join(dir, "last_layer_weights.npy"))
        last_layer_bias = np.load(os.path.join(dir, "last_layer_bias.npy"))
    else:
        last_layer_weights = None
        last_layer_bias = None
    return raw_logits, labels, features, last_layer_weights, last_layer_bias

def RC_curve(residuals, confidence):
    curve = []
    m = len(residuals)
    idx_sorted = np.argsort(confidence)
    temp1 = residuals[idx_sorted]
    cov = len(temp1)
    acc = sum(temp1)
    curve.append((cov/ m, acc / len(temp1)))
    for i in range(0, len(idx_sorted)-1):
        cov = cov-1
        acc = acc-temp1[i]
        curve.append((cov / m, acc /(m-i)))
    curve = np.asarray(curve)
    coverage, risk = curve[:, 0], curve[:, 1]
    return coverage, risk

def select_RC_curve_points(coverage_array, risk_array, n_plot_points=40,  min_n_samples=-10):
    plot_interval = len(coverage_array) // n_plot_points
    coverage_plot, risk_plot = coverage_array[0::plot_interval].tolist(), risk_array[0::plot_interval].tolist()
    coverage_plot.append(coverage_array[min_n_samples])
    risk_plot.append(risk_array[min_n_samples])
    return coverage_plot, risk_plot

def prepare_rc_curve_data(total_scores_dict, total_residuals_dict, save_path, method_name_list=None):

    coverage_dict, risk_dict, rc_points_dict = {}, {}, {}

    if method_name_list is None:
        method_name_list = CF_METHOD_STR_LIST

    plot_n_points = 20
    min_num_samples = -10

    for method_name in method_name_list:
        coverage, sc_risk = RC_curve(
            total_residuals_dict[method_name], total_scores_dict[method_name]
        )
        coverage_dict[method_name] = coverage.tolist()
        risk_dict[method_name] = sc_risk.tolist()

        x_plot, y_plot = select_RC_curve_points(
            coverage, sc_risk, plot_n_points, min_num_samples
        )
    rc_points_dict[method_name] = {
        "coverage": x_plot,
        "risk": y_plot
    }

    save_data = {
        "coverage_dict": coverage_dict,
        "risk_dict": risk_dict,
        "rc_points_dict": rc_points_dict
    }
    print(save_path)

    with open(save_path, "w") as f:
        json.dump(save_data, f, indent=2)

    return save_data


def plot_rc_curve_demo(total_scores_dict, total_residuals_dict, fig_name, method_name_list=None):
    coverage_dict, risk_dict = {}, {}

    if method_name_list is None:
        method_name_list = CF_METHOD_STR_LIST

    for method_name in method_name_list:
        coverage, sc_risk = RC_curve(
            total_residuals_dict[method_name], total_scores_dict[method_name]
        )
        coverage_dict[method_name] = coverage
        risk_dict[method_name] = sc_risk

    plot_n_points = 20
    min_num_samples = -10
    save_path = fig_name
    line_width = 4
    markersize = 8
    alpha = 0.5

    fig, ax = plt.subplots(nrows=1, ncols=1, figsize=(8, 10))
    font_size = 19
    tick_size = 20

    y_min = 0
    y_max = 0
    for method_name in method_name_list:
        coverage_plot, sc_risk_plot = coverage_dict[method_name], risk_dict[method_name]
        x_plot, y_plot = select_RC_curve_points(coverage_plot, sc_risk_plot, plot_n_points, min_num_samples)
        y_max, y_min = max(y_plot[0], y_max), min(np.amin(y_plot), y_min)
        plot_settings = PLOT_SYMBOL_DICT[method_name]
        ax.plot(
            x_plot, y_plot,
            label=plot_settings[2], lw=line_width, alpha=alpha,
            color=COLORS[plot_settings[0]], marker=plot_settings[1], ls=plot_settings[3], markersize=markersize
        )

    ax.legend(
        loc='lower left', bbox_to_anchor=(-0.25, 1, 1.25, 0.2), mode="expand", 
        borderaxespad=0,
        ncol=3, fancybox=True, shadow=False, fontsize=font_size, framealpha=0.3
    )
    ax.tick_params(axis='x', which='major', colors='black', labelsize=tick_size)
    ax.tick_params(axis='y', which='major', colors='black', labelsize=tick_size)
    ax.set_ylabel(r"Selection Risk", fontsize=font_size)
    ax.set_xlabel(r"Coverage", fontsize=font_size)
    ax.set_ylim([y_min-0.05*y_max, 1.10*y_max])
    ax.set_xticks([0, 0.5, 1])
    ax.xaxis.set_major_formatter(FormatStrFormatter('%.1f'))
    ax.set_xlim([-0.02, 1.05])
    ax.set_yticks([y_max/2, y_max])
    ax.yaxis.set_major_formatter(FormatStrFormatter('%.2f'))
    fig.tight_layout()
    plt.savefig(save_path)
    plt.close(fig)
    return coverage_dict, risk_dict

def plot_loss_curves(total_losses, hinge_losses, regularization_losses, constraint_losses, regularization_losses_times_mu, constraint_losses_times_lambda, save_root):
    """
    Plot the training loss curves for the exact reformulation method.
    
    Args:
        total_losses: List of total loss values
        hinge_losses: List of hinge loss values
        regularization_losses: List of regularization loss values (mu * psi)
        constraint_losses: List of constraint violation values (lambda * constraint)
        save_root: Directory to save the plots
    """
    iterations = range(1, len(total_losses) + 1)
    
    # Create a figure with 2x2 subplots
    fig, axes = plt.subplots(2, 3, figsize=(15, 12))
    fig.suptitle('Training Loss Curves - Exact Reformulation Method', fontsize=16)
    
    # Total Loss
    axes[0, 0].plot(iterations, total_losses, 'b-', linewidth=2, label='Total Loss')
    axes[0, 0].set_xlabel('Iteration')
    axes[0, 0].set_ylabel('Total Loss')
    axes[0, 0].set_title('Total Loss')
    axes[0, 0].grid(True, alpha=0.3)
    axes[0, 0].legend()
    
    # Hinge Loss
    axes[0, 1].plot(iterations, hinge_losses, 'r-', linewidth=2, label='Hinge Loss')
    axes[0, 1].set_xlabel('Iteration')
    axes[0, 1].set_ylabel('Hinge Loss')
    axes[0, 1].set_title('Hinge Loss')
    axes[0, 1].grid(True, alpha=0.3)
    axes[0, 1].legend()
    
    # Regularization Loss
    axes[1, 0].plot(iterations, regularization_losses_times_mu, 'g-', linewidth=2, label='Regularization Loss (μ×ψ)')
    axes[1, 0].set_xlabel('Iteration')
    axes[1, 0].set_ylabel('Regularization Loss')
    axes[1, 0].set_title('Regularization Loss (μ×ψ)')
    axes[1, 0].grid(True, alpha=0.3)
    axes[1, 0].legend()
    
    # Constraint Loss
    axes[1, 1].plot(iterations, constraint_losses_times_lambda, 'm-', linewidth=2, label='Constraint Loss (λ×φ)')
    axes[1, 1].set_xlabel('Iteration')
    axes[1, 1].set_ylabel('Constraint Loss')
    axes[1, 1].set_title('Constraint Loss (λ×φ)')
    axes[1, 1].grid(True, alpha=0.3)
    axes[1, 1].legend()
    
    # Regularization Loss
    axes[0, 2].plot(iterations, regularization_losses, 'y-', linewidth=2, label='Regularization Loss (ψ)')
    axes[0, 2].set_xlabel('Iteration')
    axes[0, 2].set_ylabel('Regularization Loss')
    axes[0, 2].set_title('Regularization Loss (ψ)')
    axes[0, 2].grid(True, alpha=0.3)
    axes[0, 2].legend()
    
    # Constraint Loss
    axes[1, 2].plot(iterations, constraint_losses, 'c-', linewidth=2, label='Constraint Loss (φ)')
    axes[1, 2].set_xlabel('Iteration')
    axes[1, 2].set_ylabel('Constraint Loss')
    axes[1, 2].set_title('Constraint Loss (φ)')
    axes[1, 2].grid(True, alpha=0.3)
    axes[1, 2].legend()
    
    plt.tight_layout()
    
    # Save the plot
    loss_curves_path = os.path.join(save_root, "loss_curves.png")
    plt.savefig(loss_curves_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    # Also create a combined plot showing all losses on the same axes
    plt.figure(figsize=(12, 8))
    plt.plot(iterations, total_losses, 'b-', linewidth=2, label='Total Loss')
    plt.plot(iterations, hinge_losses, 'r-', linewidth=2, label='Hinge Loss')
    plt.plot(iterations, regularization_losses_times_mu, 'g-', linewidth=2, label='Regularization Loss (μ×ψ)')
    plt.plot(iterations, constraint_losses_times_lambda, 'm-', linewidth=2, label='Constraint Loss (λ×φ)')
    
    plt.xlabel('Iteration', fontsize=12)
    plt.ylabel('Loss Value', fontsize=12)
    plt.title('Training Loss Curves - All Components', fontsize=14)
    plt.legend(fontsize=11)
    plt.grid(True, alpha=0.3)
    plt.yscale('log')  # Log scale to better see all components
    
    # Save the combined plot
    combined_loss_path = os.path.join(save_root, "combined_loss_curves.png")
    plt.savefig(combined_loss_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"Loss curves saved to: {loss_curves_path}")
    print(f"Combined loss curves saved to: {combined_loss_path}")

def apply_weight_normalization(theta, norm_type='sigmoid'):
    """
    Apply different normalization methods to weights.
    
    Args:
        theta: Raw weight parameters
        norm_type: Type of normalization ('sigmoid', 'l1', 'l2', 'linf')
    
    Returns:
        Normalized weights
    """
    if norm_type == 'sigmoid':
        return torch.sigmoid(theta)
    elif norm_type == 'l1':
        # L1 normalization: |w|_1 = sum(|w_i|) = 1
        abs_theta = torch.abs(theta)
        return abs_theta / (torch.sum(abs_theta) + 1e-8)
    elif norm_type == 'l2':
        # L2 normalization: |w|_2 = sqrt(sum(w_i^2)) = 1
        abs_theta = torch.abs(theta)
        return abs_theta / (torch.norm(abs_theta, p=2) + 1e-8)
    elif norm_type == 'linf':
        # L∞ normalization: |w|_∞ = max(|w_i|) = 1
        abs_theta = torch.abs(theta)
        return abs_theta / (torch.max(abs_theta) + 1e-8)
    elif norm_type == 'square':
        return theta ** 2
    elif norm_type == 'abs':
        return torch.abs(theta)
    elif norm_type == 'softmax':
        return torch.softmax(theta, dim=0)
    else:
        raise ValueError(f"Unknown normalization type: {norm_type}")


def create_optimizer(opt_type, params, learning_rate):
        opt_type = opt_type.lower()
        if opt_type == 'lbfgs':
            return optim.LBFGS(params, lr=learning_rate, max_iter=20, line_search_fn='strong_wolfe')
        elif opt_type == 'adamw':
            return optim.AdamW(params, lr=learning_rate, weight_decay=1e-4)
        elif opt_type == 'rmsprop':
            return optim.RMSprop(params, lr=learning_rate, alpha=0.99, eps=1e-8)
        elif opt_type == 'sgd':
            return optim.SGD(params, lr=learning_rate, momentum=0.9, nesterov=True)
        elif opt_type == 'adamax':
            return optim.Adamax(params, lr=learning_rate, eps=1e-8)
        elif opt_type == 'nadam':
            return optim.NAdam(params, lr=learning_rate, eps=1e-8)
        else:  # default to Adam
            return optim.Adam(params, lr=learning_rate)


def make_balanced_loader(X, y, batch_size):
    y_np = y.cpu().numpy()
    class_sample_count = np.array([(y_np == -1).sum(), (y_np == 1).sum()])
    weights = 1. / class_sample_count
    sample_weights = np.array([weights[int((label+1)//2)] for label in y_np])
    sample_weights = torch.from_numpy(sample_weights).float()
    sampler = WeightedRandomSampler(sample_weights, num_samples=len(sample_weights), replacement=True)
    dataset = TensorDataset(X, y)
    return DataLoader(dataset, batch_size=batch_size, sampler=sampler)


# ============================================================================
# AURC Loss Related Functions (Based on Zhou et al. ICML 2025)
# ============================================================================

def soft_rank(scores, tau=0.1):
    """
    Differentiable soft ranking using sigmoid approximation.
    
    Based on: Zhou et al. "A Novel Characterization of the Population Area Under 
    the Risk Coverage Curve (AURC) and Rates of Finite Sample Estimators" ICML 2025
    
    Args:
        scores: (N,) tensor of confidence scores
        tau: Temperature parameter for sigmoid (smaller = sharper ranking)
    
    Returns:
        soft_ranks: (N,) tensor of soft ranks (1 to N, where higher rank = higher score)
    """
    n = scores.shape[0]
    # Pairwise comparison: P(score_i > score_j)
    diff = scores.unsqueeze(1) - scores.unsqueeze(0)  # [N, N]
    prob_greater = torch.sigmoid(diff / tau)
    # Rank ≈ number of samples with lower scores + 1
    soft_ranks = prob_greater.sum(dim=1)
    return soft_ranks


def compute_aurc_weights_digamma(ranks, n, device='cpu'):
    """
    Compute AURC weights using digamma function.
    
    α̂_i = ψ(n+1) - ψ(n - r_i + 1) = H_n - H_{n-r_i}
    
    Based on Equation (13) in Zhou et al. ICML 2025
    
    Args:
        ranks: (N,) tensor of ranks (can be soft ranks)
        n: Total number of samples
        device: Device for computation
    
    Returns:
        alpha: (N,) tensor of AURC weights
    """
    # Use digamma function: ψ(x) = d/dx ln(Γ(x))
    # α̂_i = ψ(n+1) - ψ(n - r_i + 1)
    psi_n_plus_1 = torch.digamma(torch.tensor(n + 1.0, device=device))
    psi_n_minus_r = torch.digamma(n - ranks + 1 + 1e-8)  # Add small epsilon for numerical stability
    alpha = psi_n_plus_1 - psi_n_minus_r
    return alpha


def compute_aurc_weights_harmonic(ranks, n, device='cpu'):
    """
    Compute AURC weights using harmonic number approximation.
    
    α̂_i ≈ ln(n+1) - ln(n - r_i + 1) for large n
    
    This is a simpler approximation that avoids digamma function.
    
    Args:
        ranks: (N,) tensor of ranks
        n: Total number of samples
        device: Device for computation
    
    Returns:
        alpha: (N,) tensor of AURC weights
    """
    # Approximate: H_n ≈ ln(n) + γ, so H_n - H_{n-r} ≈ ln(n) - ln(n-r)
    alpha = torch.log(torch.tensor(n + 1.0, device=device)) - torch.log(n - ranks + 1 + 1e-8)
    return alpha


def compute_aurc_weights_alternative(ranks, n, device='cpu'):
    """
    Alternative AURC weight estimator α̂'_i = -ln(1 - r_i/(n+1))
    
    Based on Equation (18) in Zhou et al. ICML 2025
    This provides a lower bound to the primary estimator.
    
    Args:
        ranks: (N,) tensor of ranks
        n: Total number of samples
        device: Device for computation
    
    Returns:
        alpha: (N,) tensor of AURC weights
    """
    alpha = -torch.log(1 - ranks / (n + 1) + 1e-8)
    return alpha


def train_aurc_loss(scores_matrix, y_true, lr=1e-3, num_epochs=100, device='cpu',
                    weight_norm='sigmoid', optimizer_type='adam',
                    save_root=None, tau_soft=0.1, aurc_weight_type='alternative',
                    is_minibatch=False, batch_size=1024):
    """
    Train ensemble using AURC Loss (Linear Combination).
    
    Directly optimizes the population AURC plug-in estimator:
        AURC = (1/N) Σ α̂_i · ℓ_i
    
    where α̂_i = H_n - H_{n-r_i} and ℓ_i is the 0/1 loss.
    
    Based on Zhou et al. "A Novel Characterization of the Population Area Under 
    the Risk Coverage Curve (AURC)" ICML 2025
    
    Args:
        scores_matrix: (N, K) matrix of base selector scores (normalized to [0,1])
        y_true: (N,) array of selection labels (+1 for correct, -1 for incorrect)
        lr: Learning rate
        num_epochs: Number of training epochs
        device: 'cpu' or 'cuda'
        weight_norm: Weight normalization method
        optimizer_type: Optimizer type
        save_root: Directory to save plots
        tau_soft: Temperature for soft ranking
        aurc_weight_type: 'digamma', 'harmonic', or 'alternative'
        is_minibatch: Whether to use minibatch training
        batch_size: Batch size for minibatch training
    
    Returns:
        weights: (K,) array of learned ensemble weights
    """
    X = torch.from_numpy(scores_matrix).float().to(device)  # (N, K)
    y = torch.from_numpy(y_true).float().to(device)         # (N,)
    N, K = X.shape
    
    # Convert labels to 0/1 loss: y=+1 (correct) -> loss=0, y=-1 (incorrect) -> loss=1
    losses_01 = ((1 - y) / 2).detach()  # Fixed, no gradient needed
    
    dataset = TensorDataset(X, y, losses_01)
    if is_minibatch:
        loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
    else:
        loader = [(X, y, losses_01)]
    
    # Initialize parameters
    if weight_norm == 'sigmoid':
        theta = torch.zeros(K, device=device, requires_grad=True)
    else:
        theta = torch.ones(K, device=device, requires_grad=True)
    
    optimizer = create_optimizer(optimizer_type, [theta], lr)
    requires_closure = optimizer_type.lower() == 'lbfgs'
    
    loss_history = []
    aurc_history = []
    
    if is_minibatch:
        effective_updates_per_epoch = max(1, N // batch_size)
        adjusted_epochs = max(1, num_epochs // effective_updates_per_epoch)
    else:
        adjusted_epochs = num_epochs
    
    for epoch in range(adjusted_epochs):
        epoch_loss = 0.0
        epoch_aurc = 0.0
        num_batches = 0
        
        for batch_data in loader:
            X_batch, y_batch, losses_batch = batch_data
            N_batch = len(y_batch)
            
            if requires_closure:
                logged_loss = None
                logged_aurc = None
                
                def closure():
                    nonlocal logged_loss, logged_aurc
                    optimizer.zero_grad()
                    
                    # Compute ensemble confidence scores
                    omega = apply_weight_normalization(theta, weight_norm)
                    confidence = X_batch @ omega  # (N_batch,)
                    
                    # Compute soft ranks (differentiable)
                    soft_ranks = soft_rank(confidence, tau=tau_soft)
                    
                    # Compute AURC weights
                    if aurc_weight_type == 'digamma':
                        alpha = compute_aurc_weights_digamma(soft_ranks, N_batch, device)
                    elif aurc_weight_type == 'harmonic':
                        alpha = compute_aurc_weights_harmonic(soft_ranks, N_batch, device)
                    else:  # alternative
                        alpha = compute_aurc_weights_alternative(soft_ranks, N_batch, device)
                    
                    # AURC Loss = (1/N) Σ α_i · ℓ_i
                    aurc_loss = (alpha * losses_batch).mean()
                    
                    # L2 regularization towards uniform weights
                    total_loss = aurc_loss
                    
                    logged_loss = total_loss.detach()
                    logged_aurc = aurc_loss.detach()
                    
                    total_loss.backward()
                    return total_loss
                
                optimizer.step(closure)
                batch_loss = logged_loss.item()
                batch_aurc = logged_aurc.item()
            else:
                optimizer.zero_grad()
                
                # Compute ensemble confidence scores
                omega = apply_weight_normalization(theta, weight_norm)
                confidence = X_batch @ omega
                
                # Compute soft ranks
                soft_ranks = soft_rank(confidence, tau=tau_soft)
                
                # Compute AURC weights
                if aurc_weight_type == 'digamma':
                    alpha = compute_aurc_weights_digamma(soft_ranks, N_batch, device)
                elif aurc_weight_type == 'harmonic':
                    alpha = compute_aurc_weights_harmonic(soft_ranks, N_batch, device)
                else:
                    alpha = compute_aurc_weights_alternative(soft_ranks, N_batch, device)
                
                # AURC Loss
                aurc_loss = (alpha * losses_batch).mean()
                
                # Regularization
                total_loss = aurc_loss
                
                total_loss.backward()
                torch.nn.utils.clip_grad_norm_([theta], max_norm=1.0)
                optimizer.step()
                
                batch_loss = total_loss.item()
                batch_aurc = aurc_loss.item()
            
            epoch_loss += batch_loss
            epoch_aurc += batch_aurc
            num_batches += 1
        
        avg_loss = epoch_loss / max(1, num_batches)
        avg_aurc = epoch_aurc / max(1, num_batches)
        loss_history.append(avg_loss)
        aurc_history.append(avg_aurc)
        
        if (epoch + 1) % 10 == 0:
            print(f"[AURC-Linear] Epoch {epoch+1}/{adjusted_epochs}, "
                  f"Total Loss: {avg_loss:.6f}, AURC Loss: {avg_aurc:.6f}")
    
    final_weights = apply_weight_normalization(theta.detach(), weight_norm).cpu().numpy()
    print(f"Learned weights (AURC-Linear): {final_weights}")
    
    if save_root:
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        
        axes[0].plot(range(1, len(loss_history) + 1), loss_history, 'b-', linewidth=2)
        axes[0].set_xlabel('Epoch')
        axes[0].set_ylabel('Total Loss')
        axes[0].set_title('Total Loss (AURC + Regularization)')
        axes[0].grid(True, alpha=0.3)
        
        axes[1].plot(range(1, len(aurc_history) + 1), aurc_history, 'r-', linewidth=2)
        axes[1].set_xlabel('Epoch')
        axes[1].set_ylabel('AURC Loss')
        axes[1].set_title('AURC Loss Only')
        axes[1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(os.path.join(save_root, "aurc_linear_loss_curve.png"), dpi=300, bbox_inches='tight')
        plt.close()
        print(f"Loss curve saved to: {os.path.join(save_root, 'aurc_linear_loss_curve.png')}")
    
    return final_weights


def train_aurc_with_threshold(scores_matrix, y_true, beta=1.0, lr=1e-3, num_epochs=100,
                               device='cpu', weight_norm='sigmoid',
                               optimizer_type='adam', save_root=None, tau_soft=0.1,
                               aurc_weight_type='alternative', is_minibatch=False, batch_size=1024):
    """
    Train ensemble using AURC Loss with learnable thresholds (Smooth Approximation).
    
    g(x) = Σₖ ωₖ · tanh((gₖ(x) - γₖ) / β)
    
    Optimizes:
        AURC = (1/N) Σ α̂_i · ℓ_i
    
    where the confidence is computed using tanh transformation with learnable thresholds.
    
    Args:
        scores_matrix: (N, K) matrix of base selector scores (normalized to [0,1])
        y_true: (N,) array of selection labels (+1 for correct, -1 for incorrect)
        beta: Temperature for tanh transformation
        lr: Learning rate
        num_epochs: Number of training epochs
        device: 'cpu' or 'cuda'
        weight_norm: Weight normalization method
        optimizer_type: Optimizer type
        save_root: Directory to save plots
        tau_soft: Temperature for soft ranking
        aurc_weight_type: 'digamma', 'harmonic', or 'alternative'
        is_minibatch: Whether to use minibatch training
        batch_size: Batch size for minibatch training
    
    Returns:
        weights: (K,) array of learned ensemble weights
        gamma: (K,) array of learned thresholds
    """
    X = torch.from_numpy(scores_matrix).float().to(device)  # (N, K)
    y = torch.from_numpy(y_true).float().to(device)         # (N,)
    N, K = X.shape
    
    # Convert labels to 0/1 loss
    losses_01 = ((1 - y) / 2).detach()
    
    dataset = TensorDataset(X, y, losses_01)
    if is_minibatch:
        loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
    else:
        loader = [(X, y, losses_01)]
    
    # Initialize parameters
    if weight_norm == 'sigmoid':
        theta = torch.zeros(K, device=device, requires_grad=True)
    else:
        theta = torch.ones(K, device=device, requires_grad=True)
    
    # Learnable thresholds (initialized to 0.5, will be passed through sigmoid)
    threshold = torch.zeros(K, device=device, requires_grad=True)  # sigmoid(0) = 0.5
    
    optimizer = create_optimizer(optimizer_type, [theta, threshold], lr)
    requires_closure = optimizer_type.lower() == 'lbfgs'
    
    loss_history = []
    aurc_history = []
    
    if is_minibatch:
        effective_updates_per_epoch = max(1, N // batch_size)
        adjusted_epochs = max(1, num_epochs // effective_updates_per_epoch)
    else:
        adjusted_epochs = num_epochs
    
    for epoch in range(adjusted_epochs):
        epoch_loss = 0.0
        epoch_aurc = 0.0
        num_batches = 0
        
        for batch_data in loader:
            X_batch, y_batch, losses_batch = batch_data
            N_batch = len(y_batch)
            
            if requires_closure:
                logged_loss = None
                logged_aurc = None
                
                def closure():
                    nonlocal logged_loss, logged_aurc
                    optimizer.zero_grad()
                    
                    omega = apply_weight_normalization(theta, weight_norm)
                    gamma = torch.sigmoid(threshold)  # Thresholds in [0, 1]
                    
                    # Smooth transformation with learnable thresholds
                    transformed = torch.tanh((X_batch - gamma) / beta)
                    confidence = transformed @ omega
                    
                    # Soft ranking
                    soft_ranks = soft_rank(confidence, tau=tau_soft)
                    
                    # AURC weights
                    if aurc_weight_type == 'digamma':
                        alpha = compute_aurc_weights_digamma(soft_ranks, N_batch, device)
                    elif aurc_weight_type == 'harmonic':
                        alpha = compute_aurc_weights_harmonic(soft_ranks, N_batch, device)
                    else:
                        alpha = compute_aurc_weights_alternative(soft_ranks, N_batch, device)
                    
                    # AURC Loss
                    aurc_loss = (alpha * losses_batch).mean()
                    
                    # Regularization
                    total_loss = aurc_loss
                    
                    logged_loss = total_loss.detach()
                    logged_aurc = aurc_loss.detach()
                    
                    total_loss.backward()
                    return total_loss
                
                optimizer.step(closure)
                batch_loss = logged_loss.item()
                batch_aurc = logged_aurc.item()
            else:
                optimizer.zero_grad()
                
                omega = apply_weight_normalization(theta, weight_norm)
                gamma = torch.sigmoid(threshold)
                
                # Smooth transformation
                transformed = torch.tanh((X_batch - gamma) / beta)
                confidence = transformed @ omega
                
                # Soft ranking
                soft_ranks = soft_rank(confidence, tau=tau_soft)
                
                # AURC weights
                if aurc_weight_type == 'digamma':
                    alpha = compute_aurc_weights_digamma(soft_ranks, N_batch, device)
                elif aurc_weight_type == 'harmonic':
                    alpha = compute_aurc_weights_harmonic(soft_ranks, N_batch, device)
                else:
                    alpha = compute_aurc_weights_alternative(soft_ranks, N_batch, device)
                
                # AURC Loss
                aurc_loss = (alpha * losses_batch).mean()
                
                # Regularization
                total_loss = aurc_loss
                
                total_loss.backward()
                torch.nn.utils.clip_grad_norm_([theta, threshold], max_norm=1.0)
                optimizer.step()
                
                batch_loss = total_loss.item()
                batch_aurc = aurc_loss.item()
            
            epoch_loss += batch_loss
            epoch_aurc += batch_aurc
            num_batches += 1
        
        avg_loss = epoch_loss / max(1, num_batches)
        avg_aurc = epoch_aurc / max(1, num_batches)
        loss_history.append(avg_loss)
        aurc_history.append(avg_aurc)
        
        if (epoch + 1) % 10 == 0:
            print(f"[AURC-Smooth] Epoch {epoch+1}/{adjusted_epochs}, "
                  f"Total Loss: {avg_loss:.6f}, AURC Loss: {avg_aurc:.6f}")
    
    final_weights = apply_weight_normalization(theta.detach(), weight_norm).cpu().numpy()
    final_gamma = torch.sigmoid(threshold).detach().cpu().numpy()
    
    print(f"Learned weights (AURC-Smooth): {final_weights}")
    print(f"Learned thresholds (AURC-Smooth): {final_gamma}")
    
    if save_root:
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        
        axes[0].plot(range(1, len(loss_history) + 1), loss_history, 'b-', linewidth=2)
        axes[0].set_xlabel('Epoch')
        axes[0].set_ylabel('Total Loss')
        axes[0].set_title('Total Loss (AURC + Regularization)')
        axes[0].grid(True, alpha=0.3)
        
        axes[1].plot(range(1, len(aurc_history) + 1), aurc_history, 'r-', linewidth=2)
        axes[1].set_xlabel('Epoch')
        axes[1].set_ylabel('AURC Loss')
        axes[1].set_title('AURC Loss Only')
        axes[1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(os.path.join(save_root, "aurc_smooth_loss_curve.png"), dpi=300, bbox_inches='tight')
        plt.close()
        print(f"Loss curve saved to: {os.path.join(save_root, 'aurc_smooth_loss_curve.png')}")
    
    return final_weights, final_gamma


# ============================================================================
# End of AURC Loss Functions
# ============================================================================


# ============================================================================
# SELE Loss Functions (Based on Franc, Prusa, Voracek, JMLR 2021)
# "Optimal strategies for reject option classifiers"
# ============================================================================

def compute_sele_proxy(confidence, losses_01, temperature=1.0):
    """
    Compute the smooth SELE proxy loss (Equation 27 from Franc et al.).

    Original (uncertainty-based):
        ψ_sele = (1/n²) Σ_i Σ_j ℓ_i · log(1 + exp(s(x_j) - s(x_i)))

    Adapted for confidence scores (higher = more confident):
        ψ_sele,T = (1/n²) Σ_i Σ_j ℓ_i · T log(1 + exp((conf_i - conf_j) / T))

    This penalizes misclassified samples (ℓ_i=1) having high confidence.
    The temperature-scaled softplus is the standard smoothing form:
        T * softplus(m / T)
    which approaches max(0, m) as T -> 0.

    Args:
        confidence: (N,) tensor of ensemble confidence scores
        losses_01: (N,) tensor of 0/1 losses (1 for misclassified, 0 for correct)
        temperature: Positive smoothing temperature for the softplus surrogate

    Returns:
        sele_loss: scalar tensor
    """
    temp = torch.as_tensor(temperature, dtype=confidence.dtype, device=confidence.device)
    if torch.any(temp <= 0):
        raise ValueError("SELE proxy temperature must be positive.")

    n = confidence.shape[0]
    # conf_i - conf_j for all pairs: (N, N)
    diff = confidence.unsqueeze(1) - confidence.unsqueeze(0)  # [N, N]
    # Temperature-scaled softplus: T * log(1 + exp((conf_i - conf_j) / T))
    log_terms = temp * torch.logaddexp(torch.zeros_like(diff), diff / temp)
    # Weight by ℓ_i (only misclassified samples contribute)
    # losses_01[i] * log_terms[i, j] summed over i, j
    weighted = losses_01.unsqueeze(1) * log_terms  # [N, N]
    sele_loss = weighted.sum() / (n * n)
    return sele_loss


def train_sele_loss(scores_matrix, y_true, lr=1e-3, num_epochs=100, device='cpu',
                    weight_norm='sigmoid', optimizer_type='adam',
                    save_root=None, is_minibatch=False, batch_size=1024,
                    temperature=1.0):
    """
    Train ensemble using SELE Loss - Linear Combination.

    Minimizes the smooth SELE proxy (Eq. 27 from Franc et al. JMLR 2021):
        ψ_sele,T = (1/n²) Σ_i Σ_j ℓ_i · T log(1 + exp((conf_i - conf_j) / T))

    where conf = X @ ω is the ensemble confidence score.

    SELE loss is a tight approximation of AuRC:
        Δ_sele ≤ AuRC ≤ 2·Δ_sele

    Args:
        scores_matrix: (N, K) matrix of base selector scores (normalized)
        y_true: (N,) array of selection labels (+1 for correct, -1 for incorrect)
        lr: Learning rate
        num_epochs: Number of training epochs
        device: 'cpu' or 'cuda'
        weight_norm: Weight normalization method
        optimizer_type: Optimizer type
        save_root: Directory to save plots
        is_minibatch: Whether to use minibatch training
        batch_size: Batch size for minibatch training
        temperature: Positive smoothing temperature for the SELE softplus surrogate

    Returns:
        weights: (K,) array of learned ensemble weights
    """
    X = torch.from_numpy(scores_matrix).float().to(device)
    y = torch.from_numpy(y_true).float().to(device)
    N, K = X.shape

    # Convert labels to 0/1 loss: y=+1 (correct) -> loss=0, y=-1 (incorrect) -> loss=1
    losses_01 = ((1 - y) / 2).detach()

    dataset = TensorDataset(X, y, losses_01)
    if is_minibatch:
        loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
    else:
        loader = [(X, y, losses_01)]

    if weight_norm == 'sigmoid':
        theta = torch.zeros(K, device=device, requires_grad=True)
    else:
        theta = torch.ones(K, device=device, requires_grad=True)

    optimizer = create_optimizer(optimizer_type, [theta], lr)
    requires_closure = optimizer_type.lower() == 'lbfgs'

    loss_history = []
    sele_history = []

    if is_minibatch:
        effective_updates_per_epoch = max(1, N // batch_size)
        adjusted_epochs = max(1, num_epochs // effective_updates_per_epoch)
    else:
        adjusted_epochs = num_epochs

    for epoch in range(adjusted_epochs):
        epoch_loss = 0.0
        epoch_sele = 0.0
        num_batches = 0

        for batch_data in loader:
            X_batch, y_batch, losses_batch = batch_data

            if requires_closure:
                logged_loss = None
                logged_sele = None

                def closure():
                    nonlocal logged_loss, logged_sele
                    optimizer.zero_grad()

                    omega = apply_weight_normalization(theta, weight_norm)
                    confidence = X_batch @ omega

                    sele_loss = compute_sele_proxy(
                        confidence, losses_batch, temperature=temperature
                    )

                    total_loss = sele_loss

                    logged_loss = total_loss.detach()
                    logged_sele = sele_loss.detach()

                    total_loss.backward()
                    return total_loss

                optimizer.step(closure)
                batch_loss = logged_loss.item()
                batch_sele = logged_sele.item()
            else:
                optimizer.zero_grad()

                omega = apply_weight_normalization(theta, weight_norm)
                confidence = X_batch @ omega

                sele_loss = compute_sele_proxy(
                    confidence, losses_batch, temperature=temperature
                )

                total_loss = sele_loss

                total_loss.backward()
                torch.nn.utils.clip_grad_norm_([theta], max_norm=1.0)
                optimizer.step()

                batch_loss = total_loss.item()
                batch_sele = sele_loss.item()

            epoch_loss += batch_loss
            epoch_sele += batch_sele
            num_batches += 1

        avg_loss = epoch_loss / max(1, num_batches)
        avg_sele = epoch_sele / max(1, num_batches)
        loss_history.append(avg_loss)
        sele_history.append(avg_sele)

        if (epoch + 1) % 10 == 0:
            print(f"[SELE-Linear] Epoch {epoch+1}/{adjusted_epochs}, "
                  f"Total Loss: {avg_loss:.6f}, SELE Loss: {avg_sele:.6f}")

    final_weights = apply_weight_normalization(theta.detach(), weight_norm).cpu().numpy()
    print(f"Learned weights (SELE-Linear): {final_weights}")

    if save_root:
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))

        axes[0].plot(range(1, len(loss_history) + 1), loss_history, 'b-', linewidth=2)
        axes[0].set_xlabel('Epoch')
        axes[0].set_ylabel('Total Loss')
        axes[0].set_title('Total Loss (SELE + Regularization)')
        axes[0].grid(True, alpha=0.3)

        axes[1].plot(range(1, len(sele_history) + 1), sele_history, 'r-', linewidth=2)
        axes[1].set_xlabel('Epoch')
        axes[1].set_ylabel('SELE Loss')
        axes[1].set_title('SELE Loss Only')
        axes[1].grid(True, alpha=0.3)

        plt.tight_layout()
        plt.savefig(os.path.join(save_root, "sele_linear_loss_curve.png"), dpi=300, bbox_inches='tight')
        plt.close()
        print(f"Loss curve saved to: {os.path.join(save_root, 'sele_linear_loss_curve.png')}")

    return final_weights


def train_sele_with_threshold(scores_matrix, y_true, beta=1.0, lr=1e-3, num_epochs=100,
                               device='cpu', weight_norm='sigmoid',
                               optimizer_type='adam', save_root=None,
                               is_minibatch=False, batch_size=1024,
                               temperature=1.0):
    """
    Train ensemble using SELE Loss with learnable thresholds (Smooth Approximation).

    g(x) = Σₖ ωₖ · tanh((gₖ(x) - γₖ) / β)

    Minimizes:
        ψ_sele,T = (1/n²) Σ_i Σ_j ℓ_i · T log(1 + exp((conf_i - conf_j) / T))

    where confidence is computed using tanh transformation with learnable thresholds.

    Args:
        scores_matrix: (N, K) matrix of base selector scores (normalized)
        y_true: (N,) array of selection labels (+1 for correct, -1 for incorrect)
        beta: Temperature for tanh transformation
        lr: Learning rate
        num_epochs: Number of training epochs
        device: 'cpu' or 'cuda'
        weight_norm: Weight normalization method
        optimizer_type: Optimizer type
        save_root: Directory to save plots
        is_minibatch: Whether to use minibatch training
        batch_size: Batch size for minibatch training
        temperature: Positive smoothing temperature for the SELE softplus surrogate

    Returns:
        weights: (K,) array of learned ensemble weights
        gamma: (K,) array of learned thresholds
    """
    X = torch.from_numpy(scores_matrix).float().to(device)
    y = torch.from_numpy(y_true).float().to(device)
    N, K = X.shape

    losses_01 = ((1 - y) / 2).detach()

    dataset = TensorDataset(X, y, losses_01)
    if is_minibatch:
        loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
    else:
        loader = [(X, y, losses_01)]

    if weight_norm == 'sigmoid':
        theta = torch.zeros(K, device=device, requires_grad=True)
    else:
        theta = torch.ones(K, device=device, requires_grad=True)

    threshold = torch.zeros(K, device=device, requires_grad=True)  # sigmoid(0) = 0.5

    optimizer = create_optimizer(optimizer_type, [theta, threshold], lr)
    requires_closure = optimizer_type.lower() == 'lbfgs'

    loss_history = []
    sele_history = []

    if is_minibatch:
        effective_updates_per_epoch = max(1, N // batch_size)
        adjusted_epochs = max(1, num_epochs // effective_updates_per_epoch)
    else:
        adjusted_epochs = num_epochs

    for epoch in range(adjusted_epochs):
        epoch_loss = 0.0
        epoch_sele = 0.0
        num_batches = 0

        for batch_data in loader:
            X_batch, y_batch, losses_batch = batch_data

            if requires_closure:
                logged_loss = None
                logged_sele = None

                def closure():
                    nonlocal logged_loss, logged_sele
                    optimizer.zero_grad()

                    omega = apply_weight_normalization(theta, weight_norm)
                    gamma = torch.sigmoid(threshold)

                    transformed = torch.tanh((X_batch - gamma) / beta)
                    confidence = transformed @ omega

                    sele_loss = compute_sele_proxy(
                        confidence, losses_batch, temperature=temperature
                    )

                    total_loss = sele_loss

                    logged_loss = total_loss.detach()
                    logged_sele = sele_loss.detach()

                    total_loss.backward()
                    return total_loss

                optimizer.step(closure)
                batch_loss = logged_loss.item()
                batch_sele = logged_sele.item()
            else:
                optimizer.zero_grad()

                omega = apply_weight_normalization(theta, weight_norm)
                gamma = torch.sigmoid(threshold)

                transformed = torch.tanh((X_batch - gamma) / beta)
                confidence = transformed @ omega

                sele_loss = compute_sele_proxy(
                    confidence, losses_batch, temperature=temperature
                )

                total_loss = sele_loss

                total_loss.backward()
                torch.nn.utils.clip_grad_norm_([theta, threshold], max_norm=1.0)
                optimizer.step()

                batch_loss = total_loss.item()
                batch_sele = sele_loss.item()

            epoch_loss += batch_loss
            epoch_sele += batch_sele
            num_batches += 1

        avg_loss = epoch_loss / max(1, num_batches)
        avg_sele = epoch_sele / max(1, num_batches)
        loss_history.append(avg_loss)
        sele_history.append(avg_sele)

        if (epoch + 1) % 10 == 0:
            print(f"[SELE-Smooth] Epoch {epoch+1}/{adjusted_epochs}, "
                  f"Total Loss: {avg_loss:.6f}, SELE Loss: {avg_sele:.6f}")

    final_weights = apply_weight_normalization(theta.detach(), weight_norm).cpu().numpy()
    final_gamma = torch.sigmoid(threshold).detach().cpu().numpy()

    print(f"Learned weights (SELE-Smooth): {final_weights}")
    print(f"Learned thresholds (SELE-Smooth): {final_gamma}")

    if save_root:
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))

        axes[0].plot(range(1, len(loss_history) + 1), loss_history, 'b-', linewidth=2)
        axes[0].set_xlabel('Epoch')
        axes[0].set_ylabel('Total Loss')
        axes[0].set_title('Total Loss (SELE + Regularization)')
        axes[0].grid(True, alpha=0.3)

        axes[1].plot(range(1, len(sele_history) + 1), sele_history, 'r-', linewidth=2)
        axes[1].set_xlabel('Epoch')
        axes[1].set_ylabel('SELE Loss')
        axes[1].set_title('SELE Loss Only')
        axes[1].grid(True, alpha=0.3)

        plt.tight_layout()
        plt.savefig(os.path.join(save_root, "sele_smooth_loss_curve.png"), dpi=300, bbox_inches='tight')
        plt.close()
        print(f"Loss curve saved to: {os.path.join(save_root, 'sele_smooth_loss_curve.png')}")

    return final_weights, final_gamma


# ============================================================================
# End of SELE Loss Functions
# ============================================================================


def train_linear_combination(scores_matrix, y_true, lr=1e-3, num_epochs=100, device='cpu',
                             weight_norm='sigmoid', optimizer_type='adam',
                             save_root=None, is_minibatch=False, batch_size=1024):
    """
    Algorithm 2: Ensemble Selective Classification - Linear Combination
    """

    X = torch.from_numpy(scores_matrix).float().to(device)  # (N, K)
    y = torch.from_numpy(y_true).float().to(device)         # (N,)
    N, K = X.shape

    dataset = TensorDataset(X, y)
    if is_minibatch:
        loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
    else:
        loader = [(X, y)]  


    if weight_norm == 'sigmoid':
        theta = torch.zeros(K, device=device, requires_grad=True)
    else:
        theta = torch.ones(K, device=device, requires_grad=True)

    tau = torch.tensor(0.0, device=device, requires_grad=True)
    optimizer = create_optimizer(optimizer_type, [theta, tau], lr)
    requires_closure = optimizer_type.lower() == 'lbfgs'

    losses = []

    if is_minibatch:
        effective_updates_per_epoch = max(1, N // batch_size)
        adjusted_epochs = max(1, num_epochs // effective_updates_per_epoch)
    else:
        adjusted_epochs = num_epochs

    for epoch in range(adjusted_epochs):
        epoch_loss = 0.0
        num_batches = 0

        for X_batch, y_batch in loader:
            N_batch = len(y_batch)

            if requires_closure:
                logged_loss = None

                def closure():
                    nonlocal logged_loss
                    optimizer.zero_grad()

                    omega = apply_weight_normalization(theta, weight_norm)
                    S = X_batch @ omega

                    num_pos = (y_batch == 1).sum().item()
                    num_neg = (y_batch == -1).sum().item()
                    if num_pos > 0 and num_neg > 0:
                        w_pos = N_batch / (2.0 * num_pos)
                        w_neg = N_batch / (2.0 * num_neg)
                        sample_weights = torch.where(y_batch == 1, w_pos, w_neg)
                
                        hinge_loss = (sample_weights * torch.clamp(1 - y_batch * (S - tau), min=0.0)).sum()
                    else:
                        hinge_loss = torch.tensor(0.0, device=device)

                    total_loss = hinge_loss

                    logged_loss = total_loss.detach()
                    total_loss.backward()
                    return total_loss

                optimizer.step(closure)
                batch_loss = logged_loss / N_batch
            else:
                optimizer.zero_grad()

                omega = apply_weight_normalization(theta, weight_norm)
                S = X_batch @ omega

                num_pos = (y_batch == 1).sum().item()
                num_neg = (y_batch == -1).sum().item()
                if num_pos > 0 and num_neg > 0:
                    w_pos = N_batch / (2.0 * num_pos)
                    w_neg = N_batch / (2.0 * num_neg)
                    sample_weights = torch.where(y_batch == 1, w_pos, w_neg)
                    hinge_loss = (sample_weights * torch.clamp(1 - y_batch * (S - tau), min=0.0)).sum()
                else:
                    hinge_loss = torch.tensor(0.0, device=device)

                total_loss = hinge_loss

                total_loss.backward()
                optimizer.step()
                batch_loss = total_loss.detach() / N_batch

            epoch_loss += batch_loss.item()
            num_batches += 1


        
        
        avg_loss = epoch_loss / max(1, num_batches)
        losses.append(avg_loss)

        if (epoch + 1) % 10 == 0:
            print(f"[Linear] Epoch {epoch+1}/{adjusted_epochs}, Avg Loss: {avg_loss:.4f}")

    # Final weights
    final_weights = apply_weight_normalization(theta.detach(), weight_norm).cpu().numpy()
    final_tau = tau.detach().cpu().numpy()
    print(f"Learned weights (Linear): {final_weights}")

    if save_root:
        plt.figure(figsize=(10, 6))
        plt.plot(range(1, len(losses) + 1), losses, 'r-', linewidth=2)
        plt.xlabel('Epoch')
        plt.ylabel('Avg Loss')
        plt.title('Training Loss Curve - Linear Combination')
        plt.grid(True, alpha=0.3)
        plt.savefig(os.path.join(save_root, "linear_loss_curve.png"), dpi=300, bbox_inches='tight')
        plt.close()
        print(f"Loss curve saved to: {os.path.join(save_root, 'linear_loss_curve.png')}")

    return final_weights, final_tau


def train_smooth_approximation(scores_matrix, y_true, beta=10.0, lr=1e-3, num_epochs=100,
                               device='cpu', weight_norm='sigmoid',
                               batch_size=1024, optimizer_type='adam', save_root=None,
                               is_minibatch=False):
    



    X = torch.from_numpy(scores_matrix).float().to(device)  # (N, K)
    y = torch.from_numpy(y_true).float().to(device)         # (N,)
    N, K = X.shape

    dataset = TensorDataset(X, y)
    if is_minibatch:
        loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
    else:
        loader = [(X, y)] 


    if weight_norm == 'sigmoid':
        theta = torch.zeros(K, device=device, requires_grad=True)
    else:
        theta = torch.ones(K, device=device, requires_grad=True)
    tau = torch.tensor(0.0, device=device, requires_grad=True)
    
    threshold = torch.full((K,), 0.5, device=device, requires_grad=True)

    optimizer = create_optimizer(optimizer_type, [theta, threshold, tau], lr)
    requires_closure = optimizer_type.lower() == 'lbfgs'

    losses = []
    if is_minibatch:
        effective_updates_per_epoch = max(1, N // batch_size)
        adjusted_epochs = max(1, num_epochs // effective_updates_per_epoch)
    else:
        adjusted_epochs = num_epochs

    for epoch in range(adjusted_epochs):
        epoch_loss = 0.0
        num_batches = 0

        for X_batch, y_batch in loader:
            N_batch = len(y_batch)

            if requires_closure:
                logged_loss = None

                def closure():
                    nonlocal logged_loss
                    optimizer.zero_grad()
                    gamma = torch.sigmoid(threshold)

                    omega = apply_weight_normalization(theta, weight_norm)
                    tanh_scores = torch.tanh((X_batch - gamma) / beta)
                    S = tanh_scores @ omega

        
                    num_pos = (y_batch == 1).sum().item()
                    num_neg = (y_batch == -1).sum().item()
                    if num_pos > 0 and num_neg > 0:
                        w_pos = N_batch / (2.0 * num_pos)
                        w_neg = N_batch / (2.0 * num_neg)
                        sample_weights = torch.where(y_batch == 1, w_pos, w_neg)
           
                        hinge_loss = (sample_weights * torch.clamp(1 - y_batch * (S - tau), min=0.0)).sum()
                    else:
                        hinge_loss = torch.tensor(0.0, device=device)

                    total_loss = hinge_loss
                    logged_loss = total_loss.detach()
                    total_loss.backward()
                    return total_loss

                optimizer.step(closure)
                batch_loss = logged_loss / N_batch
            else:
                optimizer.zero_grad()

                omega = apply_weight_normalization(theta, weight_norm)
                gamma = torch.sigmoid(threshold)
                tanh_scores = torch.tanh((X_batch - gamma) / beta)
                S = tanh_scores @ omega

                num_pos = (y_batch == 1).sum().item()
                num_neg = (y_batch == -1).sum().item()
                if num_pos > 0 and num_neg > 0:
                    w_pos = N_batch / (2.0 * num_pos)
                    w_neg = N_batch / (2.0 * num_neg)
                    sample_weights = torch.where(y_batch == 1, w_pos, w_neg)
                    hinge_loss = (sample_weights * torch.clamp(1 - y_batch * S, min=0.0)).sum()
                else:
                    hinge_loss = torch.tensor(0.0, device=device)

                total_loss = hinge_loss

                total_loss.backward()
                optimizer.step()
                batch_loss = total_loss.detach() / N_batch

   
            epoch_loss += batch_loss.item() 
            num_batches += 1

        avg_loss = epoch_loss / max(1, num_batches)
        losses.append(avg_loss)

        # Project gamma to [0, 1]



        if (epoch + 1) % 10 == 0:
            print(f"[Smooth] Epoch {epoch+1}/{adjusted_epochs}, Avg Loss: {avg_loss:.4f}")

    # Final params
    final_weights = apply_weight_normalization(theta.detach(), weight_norm).cpu().numpy()
    final_gamma = torch.sigmoid(threshold).detach().cpu().numpy()
    final_tau = tau.detach().cpu().numpy()


    if save_root:
        plt.figure(figsize=(10, 6))
        plt.plot(range(1, len(losses) + 1), losses, 'g-', linewidth=2)
        plt.xlabel('Epoch')
        plt.ylabel('Avg Loss')
        plt.title('Training Loss Curve - Smooth Approximation')
        plt.grid(True, alpha=0.3)
        plt.savefig(os.path.join(save_root, "smooth_loss_curve.png"), dpi=300, bbox_inches='tight')
        plt.close()
        print(f"Loss curve saved to: {os.path.join(save_root, 'smooth_loss_curve.png')}")

    return final_weights, final_gamma, final_tau



def train_ranking_surrogate(scores_matrix, y_true, lr=1e-3, num_epochs=1000, device='cpu',
                            save_root=None, weight_norm='sigmoid', optimizer_type='adam',
                            is_minibatch=False, batch_size=1024):
    """
    Algorithm 3: Ensemble Selective Classification - Ranking Surrogate Loss
    """

    X = torch.from_numpy(scores_matrix).float().to(device)  # (N, K)
    y = torch.from_numpy(y_true).float().to(device)         # (N,)
    N, K = X.shape

    loader = make_balanced_loader(X, y, batch_size) if is_minibatch else [(X, y)]

    if weight_norm == 'sigmoid':
        theta = torch.zeros(K, device=device, requires_grad=True)
    else:
        theta = torch.ones(K, device=device, requires_grad=True)

    optimizer = create_optimizer(optimizer_type, [theta], lr)
    requires_closure = optimizer_type.lower() == 'lbfgs'

    losses = []
    if is_minibatch:
        effective_updates_per_epoch = max(1, N // batch_size)
        adjusted_epochs = max(1, num_epochs // effective_updates_per_epoch)
    else:
        adjusted_epochs = num_epochs

    for epoch in range(adjusted_epochs):
        epoch_loss = 0.0
        num_batches = 0

        for X_batch, y_batch in loader:
            N_batch = len(y_batch)
            pos_indices = (y_batch == 1).nonzero(as_tuple=True)[0]
            neg_indices = (y_batch == -1).nonzero(as_tuple=True)[0]

            sample_weights = 1
            if not is_minibatch:
                num_pos = (y_batch == 1).sum().item()
                num_neg = (y_batch == -1).sum().item()
                if num_pos > 0 and num_neg > 0:
                            w_pos = N_batch / (2.0 * num_pos)
                            w_neg = N_batch / (2.0 * num_neg)
                            sample_weights = w_pos * w_neg 
      
            if requires_closure:
                logged_loss = None

                def closure():
                    nonlocal logged_loss
                    optimizer.zero_grad()

                    omega = apply_weight_normalization(theta, weight_norm)
                    S = X_batch @ omega

                    if len(pos_indices) > 0 and len(neg_indices) > 0:
                        S_pos = S[pos_indices]
                        S_neg = S[neg_indices]
                        pairwise_diff = S_pos.unsqueeze(1) - S_neg.unsqueeze(0)
                        hinge_losses = torch.clamp(1 - pairwise_diff, min=0.0)
                        ranking_loss = sample_weights * hinge_losses.mean()
                    else:
                        ranking_loss = torch.tensor(0.0, device=device)

                    total_loss = ranking_loss
                    logged_loss = total_loss.detach()

                    total_loss.backward()
                    return total_loss

                optimizer.step(closure)
                batch_loss = logged_loss
            else:
                optimizer.zero_grad()
                omega = apply_weight_normalization(theta, weight_norm)
                S = X_batch @ omega

                if len(pos_indices) > 0 and len(neg_indices) > 0:
                    S_pos = S[pos_indices]
                    S_neg = S[neg_indices]
                    pairwise_diff = S_pos.unsqueeze(1) - S_neg.unsqueeze(0)
                    hinge_losses = torch.clamp(1 - pairwise_diff, min=0.0)
                    ranking_loss = sample_weights * hinge_losses.mean()
                else:
                    ranking_loss = torch.tensor(0.0, device=device)

                total_loss = ranking_loss

                total_loss.backward()
                torch.nn.utils.clip_grad_norm_([theta], max_norm=1.0)
                optimizer.step()
                batch_loss = total_loss.detach()

            epoch_loss += batch_loss.item() / sample_weights
            num_batches += 1

        avg_loss = epoch_loss / max(1, num_batches)
        losses.append(avg_loss)

        if (epoch + 1) % 10 == 0:
            print(f"Epoch {epoch+1}/{adjusted_epochs}, Avg Ranking Loss: {avg_loss:.6f}")

    final_weights = apply_weight_normalization(theta.detach(), weight_norm).cpu().numpy()
    print(f"Learned weights: {final_weights}")

    if save_root:
        plt.figure(figsize=(10, 6))
        plt.plot(range(1, len(losses) + 1), losses, 'b-', linewidth=2)
        plt.xlabel('Epoch')
        plt.ylabel('Avg Ranking Loss')
        plt.title('Training Loss Curve - Ranking Surrogate Method')
        plt.grid(True, alpha=0.3)
        plt.savefig(os.path.join(save_root, "ranking_loss_curve.png"), dpi=300, bbox_inches='tight')
        plt.close()
        print(f"Loss curve saved to: {os.path.join(save_root, 'ranking_loss_curve.png')}")

    return final_weights

def train_hybrid_smooth_ranking(scores_matrix, y_true, beta=10.0, lr=1e-3, num_epochs=1000,
                                device='cpu', save_root=None, weight_norm='sigmoid',
                                optimizer_type='adam', alpha=0.5,
                                is_minibatch=False, batch_size=1024):
    """
    Algorithm 4: Ensemble Selective Classification - Hybrid (Smooth Tanh + Ranking)

    Args:
        scores_matrix: (N, K) matrix of base selector scores (normalized to [0,1])
        y_true: (N,) array of selection labels (+1/-1)
        beta: Temperature parameter for tanh approximation
        lr: Learning rate
        num_epochs: Number of training epochs
        device: 'cpu' or 'cuda'
        save_root: Directory to save plots
        weight_norm: Weight normalization method ('sigmoid', 'l1', 'l2', 'linf', 'softmax')
        optimizer_type: Optimizer type
        alpha: Balance parameter (not used, kept for compatibility)
        is_minibatch: Whether to use minibatch training
        batch_size: Size of minibatches if is_minibatch=True

    Returns:
        weights: (K,) array of ensemble weights
        gamma: (K,) array of thresholds
    """
    X = torch.from_numpy(scores_matrix).float().to(device)  # (N, K)
    y = torch.from_numpy(y_true).float().to(device)         # (N,)
    N, K = X.shape

    loader = make_balanced_loader(X, y, batch_size) if is_minibatch else [(X, y)]

    if weight_norm == 'sigmoid':
        theta = torch.zeros(K, device=device, requires_grad=True)
    else:
        theta = torch.ones(K, device=device, requires_grad=True)
    threshold = torch.full((K,), 0.5, device=device, requires_grad=True)

    optimizer = create_optimizer(optimizer_type, [theta, threshold], lr)
    requires_closure = optimizer_type.lower() == 'lbfgs'

    losses = []
    if is_minibatch:
        effective_updates_per_epoch = max(1, N // batch_size)
        adjusted_epochs = max(1, num_epochs // effective_updates_per_epoch)
    else:
        adjusted_epochs = num_epochs

    for epoch in range(adjusted_epochs):
        epoch_loss = 0.0
        num_batches = 0

        for X_batch, y_batch in loader:
            N_batch = len(y_batch)
            pos_indices = (y_batch == 1).nonzero(as_tuple=True)[0]
            neg_indices = (y_batch == -1).nonzero(as_tuple=True)[0]

            sample_weights = 1
            if not is_minibatch:
                num_pos = (y_batch == 1).sum().item()
                num_neg = (y_batch == -1).sum().item()
                if num_pos > 0 and num_neg > 0:
                            w_pos = N_batch / (2.0 * num_pos)
                            w_neg = N_batch / (2.0 * num_neg)
                            sample_weights = w_pos * w_neg 


            if requires_closure:
                logged_loss = None

                def closure():
                    nonlocal logged_loss
                    optimizer.zero_grad()

                    omega = apply_weight_normalization(theta, weight_norm)
                    gamma = torch.sigmoid(threshold)

                    tanh_scores = torch.tanh((X_batch - gamma) / beta)
                    S = tanh_scores @ omega

                    if len(pos_indices) > 0 and len(neg_indices) > 0:
                        S_pos, S_neg = S[pos_indices], S[neg_indices]
                        pairwise_diff = S_pos.unsqueeze(1) - S_neg.unsqueeze(0)
                        ranking_hinge = torch.clamp(1 - pairwise_diff, min=0.0)
                        ranking_loss = sample_weights * ranking_hinge.mean()
                    else:
                        ranking_loss = torch.tensor(0.0, device=device)

                    total_loss = ranking_loss

                    logged_loss = total_loss.detach()
                    total_loss.backward()
                    return total_loss

                optimizer.step(closure)
                batch_loss = logged_loss
            else:
                optimizer.zero_grad()
                omega = apply_weight_normalization(theta, weight_norm)
                gamma = torch.sigmoid(threshold)

                tanh_scores = torch.tanh((X_batch - gamma) / beta)
                S = tanh_scores @ omega

                if len(pos_indices) > 0 and len(neg_indices) > 0:
                    S_pos, S_neg = S[pos_indices], S[neg_indices]
                    pairwise_diff = S_pos.unsqueeze(1) - S_neg.unsqueeze(0)
                    ranking_hinge = torch.clamp(1 - pairwise_diff, min=0.0)
                    ranking_loss = sample_weights * ranking_hinge.mean()
                else:
                    ranking_loss = torch.tensor(0.0, device=device)

                total_loss = ranking_loss

                total_loss.backward()
                torch.nn.utils.clip_grad_norm_([theta, threshold], max_norm=1.0)

                with torch.no_grad():
                    threshold.clamp_(0.0, 1.0)

                optimizer.step()
                batch_loss = total_loss.detach()

            epoch_loss += batch_loss.item() / sample_weights
            num_batches += 1

        avg_loss = epoch_loss / max(1, num_batches)
        losses.append(avg_loss)

        if (epoch + 1) % 10 == 0:
            print(f"Epoch {epoch+1}/{adjusted_epochs}, Avg Ranking Loss: {avg_loss:.6f}")

    final_weights = apply_weight_normalization(theta.detach(), weight_norm).cpu().numpy()
    final_gamma = torch.sigmoid(threshold).detach().cpu().numpy()

    print(f"Learned weights: {final_weights}")
    print(f"Learned thresholds: {final_gamma}")

    if save_root:
        plt.figure(figsize=(10, 6))
        plt.plot(range(1, len(losses) + 1), losses, 'r-', linewidth=2)
        plt.xlabel('Epoch')
        plt.ylabel('Avg Ranking Loss')
        plt.title('Hybrid Smooth-Ranking Training (Tanh + Ranking Loss Only)')
        plt.grid(True, alpha=0.3)
        plt.savefig(os.path.join(save_root, "hybrid_smooth_ranking_loss_curve.png"),
                    dpi=300, bbox_inches='tight')
        plt.close()
        print(f"Hybrid loss curve saved to: {os.path.join(save_root, 'hybrid_smooth_ranking_loss_curve.png')}")

    return final_weights, final_gamma


# ============================================================================
# MLP Selector Baseline (learned, feature-embedding based)
# ============================================================================
def _normalize_features_median_mad(cali_features, eval_features):
    """Apply median_mad normalization (median/MAD → sigmoid) fit on cali, applied to both.

    Column-wise, so it works unchanged on either input representation (the MLP
    baselines feed it logits; see train_mlp_selector)."""
    med = np.median(cali_features, axis=0, keepdims=True)
    mad = 1.4826 * np.median(np.abs(cali_features - med), axis=0, keepdims=True) 
    mad = np.clip(mad, 1e-3, None)
    cali_norm = expit((cali_features - med) / mad)
    eval_norm = expit((eval_features - med) / mad)
    return cali_norm.astype(np.float32), eval_norm.astype(np.float32)


# Calibration sets at or above this many samples make the O(N^2) SELE/AURC pairwise
# losses infeasible in full-batch LBFGS (OOM / >2h wall on cifar10-c ~95k, openimage-o ~34k),
# so the SELE/AURC MLPs fall back to minibatch Adam. Datasets below the threshold keep the
# historical full-batch LBFGS path, so their numbers are unchanged. The CE MLP is O(N) and
# is never affected. Largest full-batch success observed: eyepacs (26,788).
LARGE_CALI_MINIBATCH_THRESHOLD = 30000


def train_mlp_selector(cali_inputs, cali_labels_binary, eval_inputs,
                       device='cpu', is_small=False,
                       lbfgs_max_iter=500,
                       adam_total_steps=3000, batch_size=1024,
                       lr=1e-3,
                       optimizer_type='auto',
                       save_root=None, dataset_name=None,
                       loss_type='ce', temperature=1.0, tau_soft=0.1,
                       aurc_weight_type='alternative'):
    """Learned MLP selector predicting a confidence score from the classifier's logits.

    Input representation: ``cali_inputs``/``eval_inputs`` are the raw logit vectors, not
    the penultimate feature embedding. Input width is therefore the number of classes,
    which varies far more across datasets than feature width did (2 for pcam/sst2, 5 for
    ade/amazon/eyepacs, 1000 for the imagenet family), so the D<=768 architecture branch
    below now applies to every dataset except the imagenet family.

    Loss variants (``loss_type``):
      - 'ce'   : cross-entropy on a 2-logit head, returns P(classifier correct). Default;
                 identical to the original BCE-style baseline (``mlp_selector``).
      - 'sele' : scalar-head MLP trained with the smooth SELE proxy
                 ``compute_sele_proxy(s, losses_01, temperature)`` (``mlp_sele``).
      - 'aurc' : scalar-head MLP trained with the AURC estimator
                 ``(weight(soft_rank(s, tau_soft)) * losses_01).mean()`` using
                 ``aurc_weight_type`` in {digamma, harmonic, alternative} (``mlp_aurc``).

    For 'sele'/'aurc' the confidence is the scalar network output ``s(x)`` (higher = more
    confident) and ``losses_01 = 1 - cali_labels_binary`` (1 for misclassified samples).
    Both are O(N^2) pairwise losses, so large calibration sets use minibatch Adam (same
    optimizer policy as the CE path). No L2 regularization (matches the AURC ensemble trainer).

    Architecture (per spec; head width = 2 for 'ce', 1 for 'sele'/'aurc'):
      - feature_dim <= 768 : Linear(D, 2D) -> ReLU -> Linear(2D, H)        (1 hidden layer)
      - feature_dim >= 1024: Linear(D, 2D) -> ReLU -> Linear(2D, D) -> ReLU -> Linear(D, H)  (2 hidden)

    Optimizer:
      - optimizer_type='auto' preserves the historical split:
        small cali -> full-batch LBFGS, large cali -> stochastic Adam.
      - optimizer_type='lbfgs' forces full-batch LBFGS regardless of cali size.
      - any other optimizer_type falls back to a stochastic optimizer over minibatches.

    Saves loss curve to {save_root}/mlp_training_curve.{json,png} when save_root given.

    Returns: (N_eval,) array of P(correct) scores.
    """
    import torch.nn as nn

    try:
        torch.set_num_threads(max(1, os.cpu_count() or 1))
    except Exception:
        pass

    cali_norm, eval_norm = _normalize_features_median_mad(cali_inputs, eval_inputs)

    if loss_type not in ("ce", "sele", "aurc"):
        raise ValueError(f"Unknown loss_type: {loss_type}")
    out_dim = 2 if loss_type == "ce" else 1

    D = cali_norm.shape[1]
    if D <= 768:
        model = nn.Sequential(
            nn.Linear(D, 2 * D),
            nn.ReLU(),
            nn.Linear(2 * D, out_dim),
        )
    else:
        model = nn.Sequential(
            nn.Linear(D, 2 * D),
            nn.ReLU(),
            nn.Linear(2 * D, D),
            nn.ReLU(),
            nn.Linear(D, out_dim),
        )
    model = model.to(device)

    X = torch.from_numpy(cali_norm).float().to(device)
    X_eval = torch.from_numpy(eval_norm).float().to(device)

    cali_binary_np = cali_labels_binary.astype(np.int64)
    if loss_type == "ce":
        # y = target class (1 = correct, 0 = wrong); trained with cross-entropy.
        y = torch.from_numpy(cali_binary_np).long().to(device)
        criterion = torch.nn.CrossEntropyLoss()
    else:
        # y = 0/1 loss (1 = misclassified) consumed by the SELE/AURC pairwise objectives.
        losses_01_np = (1 - cali_binary_np).astype(np.float32)
        y = torch.from_numpy(losses_01_np).float().to(device)
        criterion = None

    aurc_weight_fns = {
        "digamma": compute_aurc_weights_digamma,
        "harmonic": compute_aurc_weights_harmonic,
        "alternative": compute_aurc_weights_alternative,
    }
    if loss_type == "aurc" and aurc_weight_type not in aurc_weight_fns:
        raise ValueError(f"Unknown aurc_weight_type: {aurc_weight_type}")

    loss_steps = []
    loss_values = []

    def forward_loss(X_batch, y_batch):
        out = model(X_batch)
        if loss_type == "ce":
            return criterion(out, y_batch)
        confidence = out.squeeze(-1)          # scalar confidence s(x)
        losses_01 = y_batch                   # 0/1 loss labels
        if loss_type == "sele":
            return compute_sele_proxy(confidence, losses_01, temperature=temperature)
        # loss_type == "aurc"
        n_batch = confidence.shape[0]
        ranks = soft_rank(confidence, tau=tau_soft)
        alpha = aurc_weight_fns[aurc_weight_type](ranks, n_batch, device)
        return (alpha * losses_01).mean()

    def record_loss(step_idx, loss_value, prefix, total_steps=None, log_every=50):
        loss_steps.append(step_idx)
        loss_values.append(float(loss_value.item()))
        if step_idx % log_every != 0:
            return
        if total_steps is None:
            print(f"[{prefix}] step {step_idx}, loss={loss_value.item():.4f}")
        else:
            print(f"[{prefix}] step {step_idx}/{total_steps}, loss={loss_value.item():.4f}")

    optimizer_name = (optimizer_type or "auto").lower()
    use_lbfgs = optimizer_name == "lbfgs" or (optimizer_name == "auto" and is_small)

    if use_lbfgs:
        optimizer = torch.optim.LBFGS(
            model.parameters(),
            max_iter=lbfgs_max_iter,
            history_size=10,
            line_search_fn='strong_wolfe',
        )
        step_counter = [0]

        def closure():
            optimizer.zero_grad()
            loss = forward_loss(X, y)
            loss.backward()
            step_counter[0] += 1
            record_loss(step_counter[0], loss, "MLP-LBFGS", total_steps=None, log_every=50)
            return loss

        optimizer.step(closure)
        opt_name = "lbfgs"
        print(f"[MLP-LBFGS] done after {step_counter[0]} steps, final_loss={loss_values[-1]:.4f}")
    else:
        optimizer = create_optimizer(optimizer_name, model.parameters(), lr)
        dataset = TensorDataset(X, y)
        loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
        step = 0
        while step < adam_total_steps:
            for X_b, y_b in loader:
                if step >= adam_total_steps:
                    break
                optimizer.zero_grad()
                loss = forward_loss(X_b, y_b)
                loss.backward()
                optimizer.step()
                step += 1
                record_loss(step, loss, "MLP-{}".format(optimizer_name.upper()), total_steps=adam_total_steps, log_every=200)
        opt_name = optimizer_name
        print(f"[MLP-{optimizer_name.upper()}] done after {step} steps, final_loss={loss_values[-1]:.4f}")

    if save_root is not None:
        os.makedirs(save_root, exist_ok=True)
        curve_json = os.path.join(save_root, "mlp_training_curve.json")
        with open(curve_json, "w") as f:
            json.dump({
                "optimizer": opt_name,
                "is_small_cali": is_small,
                "dataset": dataset_name,
                "feature_dim": int(D),
                "n_calib": int(X.shape[0]),
                "steps": loss_steps,
                "losses": loss_values,
            }, f)
        try:
            fig, ax = plt.subplots(figsize=(6, 4))
            ax.plot(loss_steps, loss_values, linewidth=1)
            ax.set_xlabel("step")
            ax.set_ylabel(f"{loss_type.upper()} loss")
            title = f"MLP ({loss_type}) training curve ({opt_name.upper()})"
            if dataset_name:
                title = f"{dataset_name} — " + title
            ax.set_title(title)
            ax.grid(True, alpha=0.3)
            plt.tight_layout()
            fig.savefig(os.path.join(save_root, "mlp_training_curve.png"), dpi=100)
            plt.close(fig)
        except Exception as e:
            print(f"[MLP] failed to save training curve png: {e}")

    model.eval()
    with torch.no_grad():
        if loss_type == "ce":
            logits_eval = model(X_eval)
            scores = torch.softmax(logits_eval, dim=1)[:, 1]   # P(correct), higher = confident
        else:
            scores = model(X_eval).squeeze(-1)                 # scalar confidence, higher = confident
    return scores.cpu().numpy()


def main(args):
    # set the random seed
    sd = args.seed
    torch.manual_seed(sd)
    np.random.seed(sd)

    if args.function_list == None:
        method_path = "method-all_methods"
    else:
        method_path = f"method-{len(args.function_list)}"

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

    # sys.stdout = open(os.path.join(save_root, "log.txt"), 'w')
    
    

    load_data_root = args.data_dir
    in_logits, in_labels, in_features, last_layer_weights, last_layer_bias = read_data(load_data_root, True, is_memmap=is_memmap)
    print(args.dataset_name)
    print("Shape Check: ", in_logits.shape, in_labels.shape, in_features.shape)
    # Get calibration set indices
    in_set_length = in_features.shape[0]
    all_indices = np.arange(in_set_length)
    print(args.device)

   
    shuffled_indices = np.random.permutation(all_indices)

    eval_size = int(in_set_length * args.eval_size)
    eval_indices = shuffled_indices[:eval_size]
    print("0", args.cali_size)
    val_size = int(in_set_length * 0.1)
    val_indices = shuffled_indices[eval_size:eval_size + val_size]
    if args.cali_size <= 1:
        cali_size_abs = int(in_set_length * args.cali_size)
    else:
        cali_size_abs = int(args.cali_size)

    
    cali_indices = shuffled_indices[eval_size + val_size : eval_size + val_size + cali_size_abs]

    print(f"Eval size: {len(eval_indices)}")
    print(f"Validation size: {len(val_indices)}")
    print(f"Calibration size: {len(cali_indices)}")

    print("FUNC LIST", args.function_list)


    mode = args.mode
    if mode == "val":
        to_use_indices = val_indices
    else:
        to_use_indices = eval_indices


    vim_dim = min(in_logits.shape[1], in_features.shape[1]-1)
    print(vim_dim)
    print("NORALIZATION METHOD:", args.normalization)
    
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
    print("Methods for ensemble:", methods_for_ensemble)
    
    # Build the raw scores matrix (N × K)
    scores_raw = np.stack([cali_scores_dict[m] for m in methods_for_ensemble], axis=1)
    if args.normalization == "sigmoid":
        scores_matrix_normalized = 1 / (1 + np.exp(-scores_raw))
        scores_matrix = scores_raw
        norm_params = None
    elif args.normalization == "median_mad":
        med = np.median(scores_raw, axis=0, keepdims=True)
        mad = 1.4826 * np.median(np.abs(scores_raw - med), axis=0, keepdims=True) + 1e-6
        mad = np.clip(mad, 1e-3, None)
        scores_mad = (scores_raw - med) / mad
        scores_matrix_normalized = expit(scores_mad)
        scores_matrix = scores_raw
        norm_params = (med, mad)
    elif args.normalization == "mean_std":
        # Reviewer probe: median_mad with the median swapped for the mean and the
        # MAD for the standard deviation. 1.4826*MAD estimates sigma for Gaussian
        # data, so the two agree on a clean column and diverge only through the
        # tails — which is exactly the comparison being asked for. Everything
        # downstream (the sigmoid, the clip guard) is left identical.
        mu = scores_raw.mean(axis=0, keepdims=True)
        sd = scores_raw.std(axis=0, keepdims=True) + 1e-6
        sd = np.clip(sd, 1e-3, None)
        scores_matrix_normalized = expit((scores_raw - mu) / sd)
        scores_matrix = scores_raw
        norm_params = (mu, sd)
    else:  # minmax
        mins = scores_raw.min(axis=0, keepdims=True)
        maxs = scores_raw.max(axis=0, keepdims=True)
        denom = (maxs - mins) + 1e-8
        scores_matrix_normalized = (scores_raw - mins) / denom
        scores_matrix = scores_raw
        norm_params = (mins, denom)

    X_calib = scores_matrix
    X_calib_normalized = scores_matrix_normalized
    y_calib = y_true[cali_indices]

    scores_raw_eval = np.stack([eval_scores_dict[m] for m in methods_for_ensemble], axis=1)

    save_path = os.path.join(save_root, f"{args.normalization}-distribution_of_all_columns.png")
    plt.figure(figsize=(10, 18))
    for i in range(min(10, X_calib_normalized.shape[1])):
        plt.subplot(10, 1, i+1)
        plt.hist(X_calib_normalized[:, i], bins=100)
        plt.title(f"Distribution of column {i}")
        plt.tight_layout()
    plt.savefig(save_path)
    plt.close()

    

    

    if args.normalization == "sigmoid":
        X_eval_normalized = 1 / (1 + np.exp(-scores_raw_eval))
    elif args.normalization == "median_mad":
        med, mad = norm_params
        X_eval_normalized = expit((scores_raw_eval - med) / mad)
    elif args.normalization == "mean_std":
        mu, sd = norm_params
        X_eval_normalized = expit((scores_raw_eval - mu) / sd)
    else:  # minmax
        mins, denom = norm_params
        X_eval_normalized = (scores_raw_eval - mins) / denom


    
    
    
    print(f"After normalization, X_calib ranges in [{X_calib_normalized.min():.3f}, {X_calib_normalized.max():.3f}]")
    print(f"Number of +1 labels: {np.sum(y_calib == 1)}")
    print(f"Number of -1 labels: {np.sum(y_calib == -1)}")
    print(f"Using weight normalization: {args.weight_norm}")
    
    # Train ensemble using all methods for comparison
    print("\n" + "="*80)
    print("RUNNING ALL ENSEMBLE METHODS FOR COMPARISON")
    print("="*80)


    if args.batch_size != None:
        is_minibatch = True
    else:
        is_minibatch = False
    
    # Method 1: Smooth Approximation (Algorithm 1)

    if args.method in ["all", "main", "ensemble_smooth"]:
        print("\nTraining ensemble using smooth approximation (Algorithm 1)...")
        weights_smooth, gamma_smooth, tau_smooth = train_smooth_approximation(
            X_calib_normalized if args.normalization != "minmax" else X_calib,
            y_calib, 
            beta=args.beta_smooth,
            lr=args.ensemble_lr, 
            num_epochs=args.ensemble_epochs, 
            device=args.device,
            weight_norm=args.weight_norm,
            optimizer_type=args.optimizer,
            is_minibatch=is_minibatch,
            save_root=save_root,
            batch_size=args.batch_size
        )
        
        # Save weights and thresholds
        np.savetxt(f"{save_root}/weights_smooth.csv", weights_smooth, delimiter=",")
        np.savetxt(f"{save_root}/gamma_smooth.csv", gamma_smooth, delimiter=",")
        np.savetxt(f"{save_root}/tau_smooth.csv", np.array([tau_smooth]), delimiter=",")
        
        # Compute ensemble score
        ensemble_scores_smooth = np.tanh((X_eval_normalized - gamma_smooth) / args.beta_smooth) @ weights_smooth - tau_smooth

        # Add to results
        eval_scores_dict["ensemble_smooth"] = ensemble_scores_smooth
        eval_residuals_dict["ensemble_smooth"] = calculate_residual(base_model_preds[to_use_indices], to_use_labels)
        if "ensemble_smooth" not in CF_METHOD_STR_LIST:
            CF_METHOD_STR_LIST.append("ensemble_smooth")
            PLOT_SYMBOL_DICT["ensemble_smooth"] = [2, "x", r"$Ensemble_{smooth-hinge}$", "solid"]
        
    # # Method 2: Ranking Surrogate Loss (Algorithm 3)
    # if args.method in ["all", "ranking"]:
    #     print("\nTraining ensemble using ranking surrogate loss (Algorithm 3)...")
    #     weights_ranking = train_ranking_surrogate(
    #         X_calib_normalized,  # Must be normalized to [0,1]
    #         y_calib,
    #         lr=args.ensemble_lr,
    #         num_epochs=args.ensemble_epochs,
    #         device=args.device,
    #         save_root=save_root,
    #         weight_norm=args.weight_norm,
    #         optimizer_type=args.optimizer,
    #         is_minibatch=is_minibatch,
    #         batch_size=args.batch_size
    #     )
        
    #     # Save weights and thresholds
    #     np.savetxt(f"{save_root}/weights_ranking.csv", weights_ranking, delimiter=",")
        
    #     # Compute ensemble scores using the learned scoring function
    #     # S(x) = sum_k ω_k (g_k(x) - γ_k)
    #     ensemble_scores_ranking = X_eval_normalized @ weights_ranking
        
    #     # Add to results for RC curve generation
    #     eval_scores_dict["ensemble_ranking"] = ensemble_scores_ranking
    #     eval_residuals_dict["ensemble_ranking"] = calculate_residual(base_model_preds[to_use_indices], to_use_labels)
    #     if "ensemble_ranking" not in CF_METHOD_STR_LIST:
    #         CF_METHOD_STR_LIST.append("ensemble_ranking")
    #         PLOT_SYMBOL_DICT["ensemble_ranking"] = [6, "s", r"$Ensemble_{pairwise-ranking}$", "solid"]

    if args.method in ["all", "main", "ensemble_linear"]:
        print("\nTraining ensemble using linear combination...")
        weights_linear, tau_linear = train_linear_combination(
            X_calib_normalized if args.normalization != "minmax" else X_calib,
            y_calib, 
            lr=args.ensemble_lr, 
            num_epochs=args.ensemble_epochs, 
            device=args.device,
            save_root=save_root,
            weight_norm=args.weight_norm,
            optimizer_type=args.optimizer,
            is_minibatch=is_minibatch,
            batch_size=args.batch_size
        )
        
        # Save weights and thresholds
        np.savetxt(f"{save_root}/weights_linear.csv", weights_linear, delimiter=",")
        np.savetxt(f"{save_root}/tau_linear.csv", np.array([tau_linear]), delimiter=",")
        
        # Compute ensemble scores using the learned scoring function
        # S(x) = sum_k ω_k (g_k(x) - γ_k)
        ensemble_scores_linear = X_eval_normalized @ weights_linear - tau_linear
        
        # Add to results for RC curve generation
        eval_scores_dict["ensemble_linear"] = ensemble_scores_linear
        eval_residuals_dict["ensemble_linear"] = calculate_residual(base_model_preds[to_use_indices], to_use_labels)
        if "ensemble_linear" not in CF_METHOD_STR_LIST:
            CF_METHOD_STR_LIST.append("ensemble_linear")
            PLOT_SYMBOL_DICT["ensemble_linear"] = [6, "s", r"$Ensemble_{linear-combination}$", "solid"]

    if args.method in ["all", "hybrid"]:
    
        # Method 3: Hybrid Smooth-Ranking (Algorithm 4)
        print("\nTraining ensemble using hybrid smooth-ranking method (Algorithm 4)...")
        weights_hybrid, gamma_hybrid = train_hybrid_smooth_ranking(
            X_calib_normalized,  # Must be normalized to [0,1]
            y_calib,
            beta=args.beta_hybrid,
            lr=args.ensemble_lr,
            num_epochs=args.ensemble_epochs,
            device=args.device,
            save_root=save_root,
            weight_norm=args.weight_norm,
            optimizer_type=args.optimizer,
            alpha=0.5,  # Not used but kept for compatibility
            is_minibatch=is_minibatch,
            batch_size=args.batch_size
        )

        
        # Save weights and thresholds
        np.savetxt(f"{save_root}/weights_hybrid.csv", weights_hybrid, delimiter=",")
        np.savetxt(f"{save_root}/gamma_hybrid.csv", gamma_hybrid, delimiter=",")
        
        # Compute ensemble scores using the learned scoring function with tanh transformation
        # S(x) = tanh((g_k(x) - γ_k) / β) @ ω_k
        ensemble_scores_hybrid = np.tanh((X_eval_normalized - gamma_hybrid) / args.beta_hybrid) @ weights_hybrid
        
        # Add to results for RC curve generation
        eval_scores_dict["ensemble_hybrid"] = ensemble_scores_hybrid
        eval_residuals_dict["ensemble_hybrid"] = calculate_residual(base_model_preds[to_use_indices], to_use_labels)
        if "ensemble_hybrid" not in CF_METHOD_STR_LIST:
            CF_METHOD_STR_LIST.append("ensemble_hybrid")
            PLOT_SYMBOL_DICT["ensemble_hybrid"] = [8, "^", r"$Ensemble_{smooth-ranking}$", "dashed"]

    # ============================================================================
    # NEW: AURC Loss Methods (Based on Zhou et al. ICML 2025)
    # ============================================================================
    
    if args.method in ["all", "main", "ensemble_aurc_linear"]:
        print("\n" + "="*80)
        print("Training ensemble using AURC Loss - Linear (Zhou et al. ICML 2025)")
        print("="*80)
        
        weights_aurc_linear = train_aurc_loss(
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
        np.savetxt(f"{save_root}/weights_aurc_linear.csv", weights_aurc_linear, delimiter=",")
        
        # Compute ensemble scores
        ensemble_scores_aurc_linear = X_eval_normalized @ weights_aurc_linear
        
        # Add to results
        eval_scores_dict["ensemble_aurc_linear"] = ensemble_scores_aurc_linear
        eval_residuals_dict["ensemble_aurc_linear"] = calculate_residual(base_model_preds[to_use_indices], to_use_labels)
        if "ensemble_aurc_linear" not in CF_METHOD_STR_LIST:
            CF_METHOD_STR_LIST.append("ensemble_aurc_linear")
            PLOT_SYMBOL_DICT["ensemble_aurc_linear"] = [4, "D", r"$Ensemble_{AURC-linear}$", "solid"]
    
    if args.method in ["all", "main", "ensemble_aurc_smooth"]:
        print("\n" + "="*80)
        print("Training ensemble using AURC Loss - Smooth (Zhou et al. ICML 2025)")
        print("="*80)
        
        weights_aurc_smooth, gamma_aurc_smooth = train_aurc_with_threshold(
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
        np.savetxt(f"{save_root}/weights_aurc_smooth.csv", weights_aurc_smooth, delimiter=",")
        np.savetxt(f"{save_root}/gamma_aurc_smooth.csv", gamma_aurc_smooth, delimiter=",")
        
        # Compute ensemble scores with tanh transformation
        ensemble_scores_aurc_smooth = np.tanh((X_eval_normalized - gamma_aurc_smooth) / beta_aurc_smooth) @ weights_aurc_smooth
        
        # Add to results
        eval_scores_dict["ensemble_aurc_smooth"] = ensemble_scores_aurc_smooth
        eval_residuals_dict["ensemble_aurc_smooth"] = calculate_residual(base_model_preds[to_use_indices], to_use_labels)
        if "ensemble_aurc_smooth" not in CF_METHOD_STR_LIST:
            CF_METHOD_STR_LIST.append("ensemble_aurc_smooth")
            PLOT_SYMBOL_DICT["ensemble_aurc_smooth"] = [5, "v", r"$Ensemble_{AURC-smooth}$", "dashed"]

    # ============================================================================
    # End of AURC Loss Methods
    # ============================================================================

    # ============================================================================
    # SELE Loss Methods (Based on Franc, Prusa, Voracek, JMLR 2021)
    # ============================================================================

    if args.method in ["all", "main", "sele", "ensemble_sele_linear"]:
        print("\n" + "="*80)
        print("Training ensemble using SELE Loss - Linear (Franc et al. JMLR 2021)")
        print("="*80)

        weights_sele_linear = train_sele_loss(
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
        np.savetxt(f"{save_root}/weights_sele_linear.csv", weights_sele_linear, delimiter=",")

        # Compute ensemble scores
        ensemble_scores_sele_linear = X_eval_normalized @ weights_sele_linear

        # Add to results
        eval_scores_dict["ensemble_sele_linear"] = ensemble_scores_sele_linear
        eval_residuals_dict["ensemble_sele_linear"] = calculate_residual(base_model_preds[to_use_indices], to_use_labels)
        if "ensemble_sele_linear" not in CF_METHOD_STR_LIST:
            CF_METHOD_STR_LIST.append("ensemble_sele_linear")
            PLOT_SYMBOL_DICT["ensemble_sele_linear"] = [0, "h", r"$Ensemble_{SELE-linear}$", "solid"]

    if args.method in ["all", "main", "sele", "ensemble_sele_smooth"]:
        print("\n" + "="*80)
        print("Training ensemble using SELE Loss - Smooth (Franc et al. JMLR 2021)")
        print("="*80)

        weights_sele_smooth, gamma_sele_smooth = train_sele_with_threshold(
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
        np.savetxt(f"{save_root}/weights_sele_smooth.csv", weights_sele_smooth, delimiter=",")
        np.savetxt(f"{save_root}/gamma_sele_smooth.csv", gamma_sele_smooth, delimiter=",")

        # Compute ensemble scores with tanh transformation
        ensemble_scores_sele_smooth = np.tanh((X_eval_normalized - gamma_sele_smooth) / beta_sele_smooth) @ weights_sele_smooth

        # Add to results
        eval_scores_dict["ensemble_sele_smooth"] = ensemble_scores_sele_smooth
        eval_residuals_dict["ensemble_sele_smooth"] = calculate_residual(base_model_preds[to_use_indices], to_use_labels)
        if "ensemble_sele_smooth" not in CF_METHOD_STR_LIST:
            CF_METHOD_STR_LIST.append("ensemble_sele_smooth")
            PLOT_SYMBOL_DICT["ensemble_sele_smooth"] = [1, "P", r"$Ensemble_{SELE-smooth}$", "dashed"]

    # ============================================================================
    # End of SELE Loss Methods
    # ============================================================================

    # ============================================================================
    # MLP Selector Baseline (feature-embedding based, BCE)
    # ============================================================================
    if args.method in ["all", "main", "mlp_selector"]:
        print("\n" + "="*80)
        print("Training MLP selector baseline on feature embeddings")
        print("="*80)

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
        if "mlp_selector" not in CF_METHOD_STR_LIST:
            CF_METHOD_STR_LIST.append("mlp_selector")
            PLOT_SYMBOL_DICT["mlp_selector"] = [9, "*", r"$MLP$", "solid"]

    # ============================================================================
    # SELE-MLP Baseline (scalar-head MLP trained with the SELE proxy)
    # ============================================================================
    if args.method in ["all", "main", "mlp_sele"]:
        print("\n" + "="*80)
        print(f"Training SELE-MLP baseline (temperature={temp_mlp_sele})")
        print("="*80)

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
        if "mlp_sele" not in CF_METHOD_STR_LIST:
            CF_METHOD_STR_LIST.append("mlp_sele")
            PLOT_SYMBOL_DICT["mlp_sele"] = [3, "X", r"$MLP_{SELE}$", "solid"]

    # ============================================================================
    # AURC-MLP Baseline (scalar-head MLP trained with the AURC digamma/harmonic/alt estimator)
    # ============================================================================
    if args.method in ["all", "main", "mlp_aurc"]:
        print("\n" + "="*80)
        print(f"Training AURC-MLP baseline (tau_soft={tau_soft_mlp_aurc}, weight={aurc_weight_type_mlp})")
        print("="*80)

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
        if "mlp_aurc" not in CF_METHOD_STR_LIST:
            CF_METHOD_STR_LIST.append("mlp_aurc")
            PLOT_SYMBOL_DICT["mlp_aurc"] = [7, "D", r"$MLP_{AURC}$", "solid"]

    method_name_list = CF_METHOD_STR_LIST.copy()
    with open("plot_symbol_dict.pkl", "wb") as f:
        pickle.dump(PLOT_SYMBOL_DICT, f)

    # Generate RC curve with all available methods for comprehensive comparison
    method_name_list = CF_METHOD_STR_LIST.copy()

    # Add any learned methods that were trained but might not be in CF_METHOD_STR_LIST
    if args.method == "all":
        ensemble_methods = ["ensemble_smooth", "ensemble_linear",
                           "ensemble_aurc_linear", "ensemble_aurc_smooth",
                           "ensemble_sele_linear", "ensemble_sele_smooth",
                           "mlp_selector", "mlp_sele", "mlp_aurc"]
    elif args.method == "main":
        ensemble_methods = ["ensemble_smooth", "ensemble_linear",
                           "ensemble_aurc_linear", "ensemble_aurc_smooth",
                           "ensemble_sele_linear", "ensemble_sele_smooth",
                           "mlp_selector", "mlp_sele", "mlp_aurc"]
    elif args.method == "sele":
        ensemble_methods = ["ensemble_sele_linear", "ensemble_sele_smooth"]
    elif args.method in ["ensemble_smooth", "ensemble_linear",
                         "ensemble_aurc_linear", "ensemble_aurc_smooth",
                         "ensemble_sele_linear", "ensemble_sele_smooth",
                         "mlp_selector", "mlp_sele", "mlp_aurc"]:
        ensemble_methods = [args.method]
    else:
        ensemble_methods = []
        
    for ensemble_method in ensemble_methods:
        if ensemble_method in eval_scores_dict and ensemble_method not in method_name_list:
            method_name_list.append(ensemble_method)
    
    print(f"Methods included in RC curve: {method_name_list}")
    
    # Generate RC curve
    fig_name = f"{args.dataset_name}-RC-test.json"
    save_path = os.path.join(save_root, fig_name)
    save_data = prepare_rc_curve_data(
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


if __name__ == "__main__":
    print("Ensemble Selective Classification\n")
    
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
        "--beta_smooth", type=float, default=1.0,
        help="Temperature parameter for tanh approximation in smooth method"
    )
    parser.add_argument(
        "--beta_hybrid", type=float, default=1.0,
        help="Temperature parameter for tanh approximation in hybrid method"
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
        "--normalization", type=str, default="minmax", choices=["minmax", "sigmoid", "median_mad", "mean_std"],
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
                 "ensemble_smooth", "ensemble_linear",
                 "ensemble_aurc_linear", "ensemble_aurc_smooth",
                 "ensemble_sele_linear", "ensemble_sele_smooth",
                 "mlp_selector", "mlp_sele", "mlp_aurc"],
        help="Which method(s) to train. 'main' trains all 6 ensemble variants + mlp_selector/mlp_sele/mlp_aurc."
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
    print("Completed.")
