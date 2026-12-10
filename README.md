# Ensemble Selective Classification

<!-- TODO: paper title, authors, venue, and link. -->

Code for learning an ensemble of confidence scorers for selective classification.
Ten base scorers (max-logit, max-softmax, DOCTOR, entropy, ViM, SIRC, KNN, energy,
and two margin scores) are computed from a pretrained classifier, normalized, and
combined by a learned selector trained to directly optimize a selective-
classification objective.

The four ensembles in the paper combine one of two objectives with one of two
combiners:

| Method | Objective | Combiner |
|---|---|---|
| SELE-SCR | SELE | Score Combiner: linear combination of the normalized scores |
| SELE-SLR | SELE | Selector Combiner: weighted sum of tanh-thresholded scores |
| AURC-SCR | AURC (soft-rank estimator) | Score Combiner |
| AURC-SLR | AURC (soft-rank estimator) | Selector Combiner |

MLP baselines trained on the classifier's logits with cross-entropy, SELE, or AURC
losses (CE-MLP, SELE-MLP, AURC-MLP) are included for comparison.

## Files

| File | Contents |
|---|---|
| `main.py` | Entry point: data split, score normalization, training, evaluation |
| `selector_training.py` | Training of the four ensembles and the MLP baselines |
| `base_scorers.py` | The ten base confidence scorers and the data loader |
| `rc_plotting.py` | Risk-coverage curves, AURC, and figures |
| `collect_feature_logits.py` | Extracts logits, features, and last-layer weights from a pretrained classifier |

## Installation

```bash
pip install -r requirements.txt
```

## 1. Collect logits and features

`main.py` reads five arrays from one directory:

| File | Shape | Contents |
|---|---|---|
| `pred_logits.npy` | (N, C) | classifier logits |
| `labels.npy` | (N,) | ground-truth labels |
| `features.npy` | (N, D) | penultimate-layer features |
| `last_layer_weights.npy` | (C, D) | weights of the final linear layer |
| `last_layer_bias.npy` | (C,) | bias of the final linear layer |

`collect_feature_logits.py` produces them for the ImageNet-2012 validation set with
a pretrained `timm` model:

```bash
python collect_feature_logits.py --dataset_dir /path/to/imagenet \
    --model eva_giant_patch14_224.clip_ft_in1k --save_dir ./data/imagenet
```

For other datasets or models, change the dataset and model blocks marked in the
script.

<!-- TODO: list the classifier used for each dataset in the paper. -->

## 2. Train and evaluate

```bash
python main.py --data_dir ./data/imagenet --dataset_name imagenet \
    --method main --cali_size 500 --mode eval --seed 42 \
    --save_root ./results/imagenet/seed-42
```

The data are split into a test split (`--eval_size`, default 40%), a validation
split (10%), and a calibration set of `--cali_size` samples (a count if > 1, a
fraction if <= 1) on which the selectors are trained. `--mode eval` reports on the
test split; `--mode val` reports on the validation split, for hyperparameter search.
The split depends on `--seed`.

`--method main` trains all four ensembles and the three MLP baselines. A single
method can be trained with `--method sele_scr | sele_slr | aurc_scr | aurc_slr |
mlp_selector | mlp_sele | mlp_aurc`.

### Main options

| Option | Default | Meaning |
|---|---|---|
| `--normalization` | `median_mad` | Per-scorer normalization fitted on the calibration set: `median_mad` (median/MAD, then sigmoid), `mean_std`, `minmax`, or `sigmoid` |
| `--optimizer` | `lbfgs` | Optimizer for the ensembles |
| `--batch_size` | full batch | Train the ensembles on minibatches of this size |
| `--temp_sele_linear`, `--temp_sele_smooth` | 1.0 | SELE temperature for SELE-SCR / SELE-SLR |
| `--beta_sele_smooth` | 1.0 | tanh temperature for SELE-SLR |
| `--tau_soft_linear`, `--tau_soft_smooth` | 0.1 | Soft-rank temperature for AURC-SCR / AURC-SLR |
| `--beta_aurc_smooth` | 1.0 | tanh temperature for AURC-SLR |
| `--temp_mlp_sele`, `--tau_soft_mlp_aurc` | 1.0, 0.1 | Temperatures for SELE-MLP / AURC-MLP |

In the paper, the temperatures were selected per dataset by grid search over
{0.1, 0.5, 1, 5, 10, 20} with `--mode val`, and results are averaged over five seeds
with `--mode eval`.

<!-- TODO: if the tuned values are released, say where. -->

## Outputs

Each run writes to `--save_root`:

| File | Contents |
|---|---|
| `AURC.csv` | AURC (x100) at coverage levels 0.1, 0.5, and 1.0 for every base scorer and learned selector |
| `<dataset>-RC-test.json` | Risk-coverage curves |
| `<dataset>-RC-test.png` | Risk-coverage plot |
| `weights_<method>.csv`, `gamma_<method>.csv` | Learned ensemble weights and, for SLR, thresholds |
| `*_loss_curve.png`, `mlp_training_curve.*` | Training curves |

## Citation

<!-- TODO: BibTeX entry. -->

## Acknowledgements

The SELE loss used by SELE-SCR, SELE-SLR, and SELE-MLP is from Franc et al. (2023),
and the AURC estimator used by AURC-SCR, AURC-SLR, and AURC-MLP is from Zhou et al.
(2025). Please cite them as well if you use these losses:

```bibtex
@article{franc2023optimal,
  title   = {Optimal Strategies for Reject Option Classifiers},
  author  = {Franc, Vojtech and Prusa, Daniel and Voracek, Vaclav},
  journal = {Journal of Machine Learning Research},
  volume  = {24},
  number  = {11},
  pages   = {1--49},
  year    = {2023}
}

@inproceedings{zhou2025novel,
  title     = {A Novel Characterization of the Population Area Under the Risk Coverage Curve ({AURC}) and Rates of Finite Sample Estimators},
  author    = {Zhou, Han and Van Landeghem, Jordy and Popordanoska, Teodora and Blaschko, Matthew B.},
  booktitle = {International Conference on Machine Learning (ICML)},
  year      = {2025}
}
```

## License

This code is released under the [MIT License](LICENSE).
