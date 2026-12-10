"""Training of the learned selectors: the paper's four ensembles (SELE/AURC x
SCR/SLR) and the MLP baselines (CE / SELE / AURC)."""
import os
import json

import numpy as np
import torch
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from scipy.special import expit

from rc_plotting import plot_ensemble_loss_curves, plot_mlp_training_curve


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


def train_aurc_scr(scores_matrix, y_true, lr=1e-3, num_epochs=100, device='cpu',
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

            epoch_loss += batch_loss
            epoch_aurc += batch_aurc
            num_batches += 1
        
        avg_loss = epoch_loss / max(1, num_batches)
        avg_aurc = epoch_aurc / max(1, num_batches)
        loss_history.append(avg_loss)
        aurc_history.append(avg_aurc)
        
    
    final_weights = apply_weight_normalization(theta.detach(), weight_norm).cpu().numpy()
    
    if save_root:
        plot_ensemble_loss_curves(loss_history, aurc_history, "AURC",
                                  os.path.join(save_root, "aurc_scr_loss_curve.png"))
    
    return final_weights


def train_aurc_slr(scores_matrix, y_true, beta=1.0, lr=1e-3, num_epochs=100,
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

            epoch_loss += batch_loss
            epoch_aurc += batch_aurc
            num_batches += 1
        
        avg_loss = epoch_loss / max(1, num_batches)
        avg_aurc = epoch_aurc / max(1, num_batches)
        loss_history.append(avg_loss)
        aurc_history.append(avg_aurc)
        
    
    final_weights = apply_weight_normalization(theta.detach(), weight_norm).cpu().numpy()
    final_gamma = torch.sigmoid(threshold).detach().cpu().numpy()
    
    
    if save_root:
        plot_ensemble_loss_curves(loss_history, aurc_history, "AURC",
                                  os.path.join(save_root, "aurc_slr_loss_curve.png"))
    
    return final_weights, final_gamma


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


def train_sele_scr(scores_matrix, y_true, lr=1e-3, num_epochs=100, device='cpu',
                    weight_norm='sigmoid', optimizer_type='adam',
                    save_root=None, is_minibatch=False, batch_size=1024,
                    temperature=1.0):
    """
    Train ensemble using SELE Loss - Linear Combination.

    Minimizes the smooth SELE proxy (Eq. 27 from Franc et al. JMLR 2023):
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

            epoch_loss += batch_loss
            epoch_sele += batch_sele
            num_batches += 1

        avg_loss = epoch_loss / max(1, num_batches)
        avg_sele = epoch_sele / max(1, num_batches)
        loss_history.append(avg_loss)
        sele_history.append(avg_sele)


    final_weights = apply_weight_normalization(theta.detach(), weight_norm).cpu().numpy()

    if save_root:
        plot_ensemble_loss_curves(loss_history, sele_history, "SELE",
                                  os.path.join(save_root, "sele_scr_loss_curve.png"))

    return final_weights


def train_sele_slr(scores_matrix, y_true, beta=1.0, lr=1e-3, num_epochs=100,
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

            epoch_loss += batch_loss
            epoch_sele += batch_sele
            num_batches += 1

        avg_loss = epoch_loss / max(1, num_batches)
        avg_sele = epoch_sele / max(1, num_batches)
        loss_history.append(avg_loss)
        sele_history.append(avg_sele)


    final_weights = apply_weight_normalization(theta.detach(), weight_norm).cpu().numpy()
    final_gamma = torch.sigmoid(threshold).detach().cpu().numpy()


    if save_root:
        plot_ensemble_loss_curves(loss_history, sele_history, "SELE",
                                  os.path.join(save_root, "sele_slr_loss_curve.png"))

    return final_weights, final_gamma


# ============================================================================
# MLP selector baselines (learned on the classifier's logits)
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

    def record_loss(step_idx, loss_value):
        loss_steps.append(step_idx)
        loss_values.append(float(loss_value.item()))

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
            record_loss(step_counter[0], loss)
            return loss

        optimizer.step(closure)
        opt_name = "lbfgs"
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
                record_loss(step, loss)
        opt_name = optimizer_name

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
            plot_mlp_training_curve(loss_steps, loss_values, loss_type, opt_name, dataset_name,
                                    os.path.join(save_root, "mlp_training_curve.png"))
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
