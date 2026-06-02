<div align="center">

# Multi-Robot Motion Planning from Vision and Language using Heat-Inspired Diffusion

### 🤖 Isaac Simulation Setup

[![Isaac Sim](https://img.shields.io/badge/Isaac_Sim-4.2-76b900?logo=nvidia&labelColor=555555)](https://docs.isaacsim.omniverse.nvidia.com/4.2.0/installation/install_workstation.html)
[![Isaac Lab](https://img.shields.io/badge/Isaac_Lab-1.3.0-76b900?logo=nvidia&labelColor=555555)](https://isaac-sim.github.io/IsaacLab/v1.3.0/source/setup/installation/index.html)

</div>

---


This branch provides the official simulation setup for validating **"Language-conditioned Heat-inspired Diffusion"** within high-fidelity simulation environments.



## Prerequisites

### Isaac Sim 4.2

Install Isaac Sim 4.2 by following NVIDIA’s official documentation (workstation or Docker):

- Isaac Sim 4.2 docs:  
  https://docs.isaacsim.omniverse.nvidia.com/4.2.0/installation/install_workstation.html

### Isaac Lab 1.3.0

Install Isaac Lab 1.3.0, which is targeting Isaac Sim 4.2:

- Isaac Lab installation guide (binaries):  
  https://isaac-sim.github.io/IsaacLab/v1.3.0/source/setup/installation/index.html



## Install Instructions and Python Dependencies

You must extract the folders **into the Isaac Lab root folder**, not into a subdirectory.

```bash
cd /path/to/IsaacLab
pip install -r requirements.txt
```

Expected directory layout after unpacking:

```text
IsaacLab/
  assets/
  src/
  usd/
  ...
```

## External Assets

Download these two archives:

- [`isaac-sim-assets.zip`](https://drive.google.com/file/d/1DV1cyhDN-5hmPQhHvlhLeldhW30joc8-/view?usp=sharing) – extra USD scenes and assets.
- [`pt_file.zip`](https://drive.google.com/file/d/1Zn6_UyRr-9EIm8qXGBPU0QGpkGLJZpMr/view?usp=sharing) – planner checkpoints.

From the Isaac Lab root:

```bash
cd /path/to/IsaacLab

# 1) Unpack scene/assets bundle into the project root
unzip isaac-sim-assets.zip

# 2) Unpack checkpoints into the assets directory
cd assets
unzip pt_file.zip
```

Expected directory layout after unpacking:

```text
IsaacLab/
  isaac-sim-assets/
  assets/
    pt_file/
      drop/
        6goal.pt
      ood/
        ...
      shelf/
        ...
        ...
```

## Running the Simulation

You can choose one of the maps: **drop**, **conveyor**, **shelf**, **room** or **ood**.

From the Isaac Lab root:

```bash
# (Optional) activate your Isaac Lab conda env: isaaclab
source _isaac_sim/setup_conda_env.sh

# Example: drop map with 6 robots
python3 sim_eval.py --map_name drop
```

## 🖥️ Computational Resource Consumption
Tested on **NVIDIA RTX 3080 (10GB VRAM)**.

### Performance Profile
| Operation Mode | VRAM Usage | GPU Utilization |
| :--- | :--- | :--- |
| **Inference Only** | ~2.1 GB | 70% - 80% |
| **Simulation** | ~7.0 GB | 40% - 50% |
