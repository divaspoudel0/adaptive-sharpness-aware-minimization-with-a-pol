# Reproduction: Adaptive Sharpness-Aware Minimization with a Polyak-type Step Size

Unofficial reproduction of the experimental claims from **"Adaptive Sharpness-Aware Minimization with a Polyak-type Step size: A Theory-Grounded Scheduler"** (ICML 2026) by Dimitris Oikonomou and Nicolas Loizou.

## Overview

This repository verifies the core empirical claims of the paper—specifically that pairing Sharpness-Aware Minimization (SAM) with a Polyak-type step size scheduler removes the need for manual learning-rate tuning while matching or outperforming standard tuned schedules.

## Repository Structure

```text
├── repro/              # Optimizer, scheduler, and experiment modules
├── config.yaml         # Experiment and hyperparameter configurations
├── repro.py            # Main script to run reproduction experiments
└── requirements.txt    # Python dependencies
```

## Quickstart

1. **Clone & install dependencies:**
   ```bash
   git clone https://github.com/divaspoudel0/adaptive-sharpness-aware-minimization-with-a-pol/
   cd adaptive-sharpness-aware-minimization-with-a-pol
   pip install -r requirements.txt
   ```

2. **Run reproduction:**
   ```bash
   python repro.py
   ```
   *(Adjust `config.yaml` to modify datasets, model architectures, or perturbation radius $\rho$.)*

## Reference

```bibtex
@inproceedings{oikonomou2026adaptive,
  title={Adaptive Sharpness-Aware Minimization with a Polyak-type Step size: A Theory-Grounded Scheduler},
  author={Oikonomou, Dimitris and Loizou, Nicolas},
  booktitle={International Conference on Machine Learning (ICML)},
  year={2026}
}
```
