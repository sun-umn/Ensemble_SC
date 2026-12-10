"""Risk-coverage curves, AURC, and every figure the pipeline writes."""
import json

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import FormatStrFormatter
import matplotlib.colors as mcolors
import seaborn as sns

sns.set_theme()
COLORS = list(mcolors.TABLEAU_COLORS)

# method -> [color index into COLORS, marker, legend label, line style]
METHOD_STYLE = {
    "max_logit": [1, None, r"$RL_{max}$", "dashed"],
    "max_sr": [0, "o", r"$SR_{max}$", "solid"],
    "doctor": [1, None, r"$SR_{doctor}$", "solid"],
    "entropy": [2, None, r"$SR_{ent}$", "solid"],
    "vim": [6, None, r"$ViM$", "dashed"],
    "sirc": [7, None, r"$SIRC$", "solid"],
    "knn": [8, None, r"$KNN$", "dashed"],
    "energy": [9, None, r"$Energy$", "dashed"],
    "raw_margin": [4, "p", r"$RL_{conf-M}$", "solid"],
    "geo_margin": [3, "p", r"$RL_{geo-M}$", "solid"],
    "aurc_scr": [4, "D", "AURC-SCR", "solid"],
    "aurc_slr": [5, "v", "AURC-SLR", "dashed"],
    "sele_scr": [0, "h", "SELE-SCR", "solid"],
    "sele_slr": [1, "P", "SELE-SLR", "dashed"],
    "mlp_selector": [9, "*", r"$MLP$", "solid"],
    "mlp_sele": [3, "X", r"$MLP_{SELE}$", "solid"],
    "mlp_aurc": [7, "D", r"$MLP_{AURC}$", "solid"],
}


def format_float_list(float_list):
    res = []
    for number in float_list:
        res.append("%.03f" % number)
    return res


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
        method_name_list = list(total_scores_dict)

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

    with open(save_path, "w") as f:
        json.dump(save_data, f, indent=2)

    return save_data


def plot_rc_curve_demo(total_scores_dict, total_residuals_dict, fig_name, method_name_list=None):
    coverage_dict, risk_dict = {}, {}

    if method_name_list is None:
        method_name_list = list(total_scores_dict)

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
        plot_settings = METHOD_STYLE[method_name]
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


def plot_score_distributions(scores_matrix, save_path):
    """Histogram of each normalized calibration-score column (first 10 columns)."""
    plt.figure(figsize=(10, 18))
    for i in range(min(10, scores_matrix.shape[1])):
        plt.subplot(10, 1, i+1)
        plt.hist(scores_matrix[:, i], bins=100)
        plt.title(f"Distribution of column {i}")
        plt.tight_layout()
    plt.savefig(save_path)
    plt.close()


def plot_ensemble_loss_curves(loss_history, objective_history, objective, save_path):
    """Two panels: the total training loss and the objective alone, per epoch."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    axes[0].plot(range(1, len(loss_history) + 1), loss_history, 'b-', linewidth=2)
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Total Loss')
    axes[0].set_title(f'Total Loss ({objective} + Regularization)')
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(range(1, len(objective_history) + 1), objective_history, 'r-', linewidth=2)
    axes[1].set_xlabel('Epoch')
    axes[1].set_ylabel(f'{objective} Loss')
    axes[1].set_title(f'{objective} Loss Only')
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()


def plot_mlp_training_curve(loss_steps, loss_values, loss_type, opt_name, dataset_name, save_path):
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
    fig.savefig(save_path, dpi=100)
    plt.close(fig)
