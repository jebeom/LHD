<div align="center">

# Multi-Robot Motion Planning from Vision and Language using Heat-Inspired Diffusion

[![IEEE Xplore](https://img.shields.io/badge/IEEE%20Xplore-11488547-00629B?logo=ieee&labelColor=555555)](https://ieeexplore.ieee.org/abstract/document/11488547)
[![arXiv](https://img.shields.io/badge/arXiv-2512.13090-b31b1b?logo=arxiv&labelColor=555555)](https://arxiv.org/abs/2512.13090)
[![Project Page](https://img.shields.io/badge/Project_Page-Website-7ea629?logo=googlechrome&labelColor=555555)](https://jebeom.github.io/lhd_project_page/)

**Accepted by IEEE Robotics and Automation Letters (RA-L) 2026**

</div>

---

This repository provides the official implementation of **[Language-conditioned Heat-inspired Diffusion](https://jebeom.github.io/lhd_project_page/)**.


## Installation
```bash
conda create -n lhd python=3.9
conda activate lhd
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt
```

## Using Pretrained Model & Evaluation

Please download the 'ckpt' folder from [this link](https://drive.google.com/file/d/1GXWNvCvssjEWkl34Yq4X9L2c4mltjwzm/view?usp=drive_link) and place it in the project root directory.

Once the pretrained models are downloaded, run comprehensive evaluations:

```bash
./evaluation.sh
```

By default, this will evaluate selected maps (`drop`, `conveyor`, `room`, `shelf`) with all robot configurations (3, 6, 9 robots).

### Customizing Evaluation

You can modify the `evaluation.sh` file to test specific scenarios:

**Example 1: Evaluate drop and conveyor maps with 6 robots**
```bash
# In evaluation.sh, modify to:
MAPS=("drop" "conveyor") 
GOAL_CONFIGS=(6)
```

**Example 2: Evaluate shelf map with 6 and 9 robots**
```bash
# In evaluation.sh, modify to:
MAPS=("shelf") 
GOAL_CONFIGS=(6 9)
```

### Out-of-Distribution (OOD) Evaluation

For the "ood" map, you need to adjust the evaluation parameters:

```bash
# In evaluation.sh, modify to:
MAPS=("ood")
GOAL_CONFIGS=(3 6 9)
OBSTACLE_VARIATIONS=1
POSITION_VARIATIONS=50
```

### Visualization

To enable trajectory visualization, set `VISUALIZE_ENABLE` to `true` in `evaluation.sh` (default is `true`):

```bash
VISUALIZE_ENABLE=true
```

This will generate:
- `evaluation_results/failure_videos/`: MP4 videos of failed cases for debugging
- `evaluation_results/visualizations/`: Trajectory visualizations


## Training from scratch

Train your own model using `train.py`:

```bash
# Example: Train on drop map with 6 goals
python train.py --map drop --num_goals 6

# Example: Train on shelf map with 9 goals
python train.py --map shelf --num_goals 9
```

**Arguments:**
- `--map`: Map name (options: `drop`, `conveyor`, `room`, `shelf` `ood`)
- `--num_goals`: Number of goals(robots) (options: `3`, `6`, `9`)

**Monitor training progress:**

Monitor the training progress and analyze logs via TensorBoard:

```bash
tensorboard --logdir=./runs/multi_robot
```

## Additional Experiments

For further details and code regarding additional experiments—such as **scalability**, **visual domain shift**, and **ablation studies**—please refer to the [`extras`](./extras) directory.


## NVIDIA Isaac Simulation

We provide the code to validate our method in a high-fidelity simulation environment (NVIDIA Isaac Sim). To access it, please switch to the [`isaac`](https://github.com/jebeom/LHD/tree/isaac) branch.


## Citation

```bibtex
@ARTICLE{chae2026multi,
	author={Chae, Jebeom and Chang, Junwoo and Yeom, Seungho and Kim, Yujin and Choi, Jongeun},
	journal={IEEE Robotics and Automation Letters},
	title={Multi-Robot Motion Planning From Vision and Language Using Heat-Inspired Diffusion},
	year={2026},
	volume={11},
	number={6},
	pages={7118-7125},
	doi={10.1109/LRA.2026.3685932}
}
```