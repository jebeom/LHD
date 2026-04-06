# Visual Shift Evaluation

This directory contains evaluation scripts to test the robustness of LHD under different visual backgrounds (visual shift). 

- **Original Model**: Trained on origin background only, tested on various backgrounds to evaluate visual robustness
- **Variance Model**: Trained with diverse background augmentation, tested to evaluate improved robustness

## Usage

### Option 1: Original Model

Run visual shift evaluation with the original model

```bash
python3 evaluation_visual_shift.py --robot_counts {ROBOT_COUNTS} --background {BACKGROUND}
```

**Parameters:**
- **`--robot_counts`**: Number of robots (goals) to test
  - Available options: `3`, `6`, `9`
  
- **`--background`**: Background type to evaluate
  - Available options: `origin`, `light`, `dark`, `clutter`, `texture`

**Example:**
```bash
# Evaluate with original model (3 robots, texture background)
python3 evaluation_visual_shift.py --robot_counts 3 --background light

# Evaluate with original model (9 robots, original background)
python3 evaluation_visual_shift.py --robot_counts 9 --background origin
```

### Option 2: Variance Model

Run visual shift evaluation with the variance model (trained with differnet background):

```bash
python3 evaluation_visual_shift.py --use_background_variance --background {BACKGROUND}
```

**Parameters:**
- **`--use_background_variance`**: Use variance model checkpoint (`ckpt/visual_shift/6goal.pt`)
  - When this flag is set, `--robot_counts` is not needed (fixed to 6)
  
- **`--background`**: Background type to evaluate
  - Available options: `origin`, `light`, `dark`, `clutter`, `texture`

**Example:**
```bash
# Evaluate variance model with different texture background
python evaluation_visual_shift.py --use_background_variance --background texture
```

#### Training from scratch

Train your own variance model using `train_visual_shift.py`:

```bash
python train_visual_shift.py 
```

## Output

Results will be saved in:

**Original Model:**
- **Visualizations**: `visual_shift_results/{N}goal/{background}/visualizations/traj_{N}robots_trial{XXX}.png`
- **Videos**: `visual_shift_results/{N}goal/{background}/videos/video_{N}robots_trial{XXX}.mp4`

**Variance Model:**
- **Visualizations**: `visual_shift_results/variance_model/{background}/visualizations/traj_6robots_trial{XXX}.png`
- **Videos**: `visual_shift_results/variance_model/{background}/videos/video_6robots_trial{XXX}.mp4`

