"""Base confidence scorers (max-logit, SR, DOCTOR, entropy, ViM, SIRC, KNN, energy,
margins) and the loader for the collected logits/features."""
import os

import numpy as np
import torch
import torch.nn.functional as F
import scipy.stats as sstats
from scipy.special import logsumexp
from numpy.linalg import pinv
from sklearn.covariance import EmpiricalCovariance
import faiss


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

    # --- Method: max_sr ---
    if "max_sr" in function_list:
        sr = torch.softmax(logits_tensor, dim=1)
        max_sr_scores = torch.amax(sr, dim=1).numpy()
        max_sr_pred = max_logit_pred
        max_sr_residuals = calculate_residual(max_sr_pred, labels)
        method_name = "max_sr"
        scores_dict[method_name] = max_sr_scores
        residuals_dict[method_name] = max_sr_residuals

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

    # --- Method: entropy ---
    if "entropy" in function_list:
        entropy_scores = sstats.entropy(sr.cpu().numpy(), axis=1) * (-1)
        entropy_residuals = max_logit_residuals
        method_name = "entropy"
        scores_dict[method_name] = entropy_scores
        residuals_dict[method_name] = entropy_residuals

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

    # --- Method: energy ---
    if "energy" in function_list:
        energy_score = torch.logsumexp(
            torch.from_numpy(logits).to(dtype=torch.float), 
        dim=-1).numpy()
        energy_residuals = max_logit_residuals
        method_name = "energy"
        scores_dict[method_name] = energy_score
        residuals_dict[method_name] = energy_residuals

    # --- Method: raw_margin ---
    if "raw_margin" in function_list:
        values, indices = torch.topk(logits_tensor, 2, axis=1)
        raw_margin_scores = (values[:, 0] - values[:, 1]).cpu().numpy()
        raw_margin_pred = max_logit_pred
        raw_margin_residuals = calculate_residual(raw_margin_pred, labels)
        method_name = "raw_margin"
        scores_dict[method_name] = raw_margin_scores
        residuals_dict[method_name] = raw_margin_residuals
        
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
