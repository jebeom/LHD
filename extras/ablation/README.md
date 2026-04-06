# Ablation Study

This directory contains the source code for the ablation studies, designed to isolate and evaluate the individual contributions of each component within the LHD framework.

## Overview

The ablation study compares **THREE** methods:
1. **Gaussian Model**: Trained with pure Gaussian noise
2. **LHD (with inter-robot collision guidance)**: Trained with heat diffusion 
3. **LHD (without inter-robot collision guidance)**: Same as #2 but disables inter-robot collision term during inference

All methods are evaluated on the same randomly generated environments to ensure fair comparison.


## Evaluation

Evaluate and compare three methods:
```bash
python evaluation_ablation.py
```

## Training Gaussian Model

Train the Gaussian model:
```bash
python train_gaussian.py
```

**Console Output:**
```
======================================================================
ABLATION STUDY RESULTS
======================================================================

Gaussian Model
  Success Rate: 5.00% (6/120)

Heat Model (without collision guidance):
  Success Rate: 19% (23/120)

Heat Model (with collision guidance):
  Success Rate: 100.00% (120/120)

======================================================================
Improvements:
  Heat vs Gaussian: +95%
  Inter-Robot Collision Guidance Effect: +81%

======================================================================
```
