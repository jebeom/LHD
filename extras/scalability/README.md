# Scalability Evaluation

This directory contains evaluation scripts to test the scalability of LHD with larger numbers of robots (15-30 robots).

## Demo Videos

| Drop-Region Map (25 Robots) | Conveyor Map (25 Robots) |
|:--------------------:|:------------------------:|
| ![Drop 25 Robots](videos/drop25.gif) | ![Conveyor 25 Robots](videos/conveyor25.gif) |

## Usage

Run scalability evaluation with the following command:

```bash
python3 evaluation_scalability.py --map {MAP} --robot_counts {ROBOT_COUNTS}
```

### Parameters

- **`--map`**: Map type to evaluate
  - Available options: `drop`, `conveyor`, `room`, `shelf`
  
- **`--robot_counts`**: Number of robots to test (can specify multiple)
  - Available options: `15`, `20`, `25`, `30`

### Example

**Evaluate conveyor map with 25 robots:**
```bash
python3 evaluation_scalability.py --map conveyor --robot_counts 25
```


## Output
Results will be saved in:
- **Videos**: `scalability_results/{map}/videos_{N}robots/video_{N}robots_obs{X}_pos{Y}.mp4`
- **Trajectory Visualization**: `scalability_results/{map}/visualizations_{N}robots/traj_{N}robots_obs{X}_pos{Y}.png`
- **Results JSON**: `scalability_results/{map}/scalability_metrics.json`