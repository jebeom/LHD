from pathlib import Path
from typing import Any, Dict
from src.eval.eval_utils import visualize_final_trajectories, create_trajectory_video

import json
import pandas as pd

def save_visualization(final_trajectories, background, viz_path: str, viz_config: Dict[str, Any]):
    viz_path = Path(viz_path)
    viz_path.parent.mkdir(parents=True, exist_ok=True)
    visualize_final_trajectories(
        trajectories=final_trajectories,
        background_img=background,
        output_path=str(viz_path),
        line_width=viz_config.get('line_width', 3),
        start_dot_size=viz_config.get('start_dot_size', viz_config.get('dot_size', 14)),
        end_dot_size=viz_config.get('end_dot_size', viz_config.get('dot_size', 14)),
        agent_colors=viz_config.get('agent_colors', None)
    )


def save_failure_video(trajectory_history, background, video_path: str, viz_config: Dict[str, Any]):
    video_path = Path(video_path)
    video_path.parent.mkdir(parents=True, exist_ok=True)
    create_trajectory_video(
        trajectory_history=trajectory_history,
        background_img=background,
        output_path=str(video_path),
        dot_size=viz_config.get('dot_size', 10),
        fps=viz_config.get('fps', 50),
        repeat_frames=viz_config.get('repeat_frames', 3)
    )


def save_results_and_summary(results, output_dir, args, do_print: bool = True):

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    df = pd.DataFrame(results)
    output_file = output_dir / f"{args.map}_{args.num_goals}goal_results.csv"
    df.to_csv(output_file, index=False)

    success_rate = df['success'].mean()
    avg_planning_time = df['planning_time'].mean()
    avg_path_length = df['path_length'].mean()
    avg_collisions = df['n_collide'].mean()
    avg_not_reached = df['n_not_reached'].mean()
    num_failures = (df['success'] == 0).sum().item()

    avg_energy = df['energy_consumption'].mean()
    avg_smoothness = df['smoothness'].mean()
    avg_min_dist_obs = df['min_dist_to_obstacles'].mean()
    avg_min_dist_robots = df['min_dist_to_robots'].mean()

    collision_only_failures = (((df['n_collide'] > 0) & (df['n_not_reached'] == 0)).sum()).item()
    goal_not_reached_only = (((df['n_collide'] == 0) & (df['n_not_reached'] > 0)).sum()).item()
    both_failures = (((df['n_collide'] > 0) & (df['n_not_reached'] > 0)).sum()).item()

    summary = {
        "map": args.map,
        "num_goals": args.num_goals,
        "total_runs": len(results),
        "success_rate": success_rate,
        "num_failures": num_failures,
        "collision_only_failures": collision_only_failures,
        "goal_not_reached_only": goal_not_reached_only,
        "both_failures": both_failures,
        "avg_planning_time": avg_planning_time,
        "avg_path_length": avg_path_length,
        "avg_collisions": avg_collisions,
        "avg_not_reached": avg_not_reached,
        "avg_energy_consumption": avg_energy,
        "avg_smoothness": avg_smoothness,
        "avg_min_dist_to_obstacles": avg_min_dist_obs,
        "avg_min_dist_to_robots": avg_min_dist_robots,
        "obstacle_variations": args.obstacle_variations,
        "position_variations": args.position_variations
    }

    summary_file = output_dir / f"{args.map}_{args.num_goals}goal_summary.json"
    with open(summary_file, 'w') as f:
        json.dump(summary, f, indent=2)
    
    metrics = {
        "map": args.map,
        "num_goals": args.num_goals,
        "success_rate": float(success_rate),
        "avg_planning_time": float(avg_planning_time),
        "avg_path_length": float(avg_path_length),
        "avg_energy_consumption": float(avg_energy),
        "avg_smoothness": float(avg_smoothness),
        "avg_min_dist_to_obstacles": float(avg_min_dist_obs),
        "avg_min_dist_to_robots": float(avg_min_dist_robots)
    }
    
    metrics_file = output_dir / f"{args.map}_{args.num_goals}goal_metrics.json"
    with open(metrics_file, 'w') as f:
        json.dump(metrics, f, indent=2)

    if do_print:
        total_runs_print = summary.get('total_runs', len(results))
        print("\n" + "="*70)
        print("EVALUATION COMPLETE")
        print("="*70)
        print(f"Map: {args.map}")
        print(f"Number of Goals: {args.num_goals}")
        print(f"Total Runs: {total_runs_print}")
        print(f"Success Rate: {success_rate:.2%}")
        print("\nFailure Analysis:")
        print(f"  Total Failures: {num_failures} (videos saved)")
        print(f"  - Collision only: {collision_only_failures}")
        print(f"  - Goal not reached only: {goal_not_reached_only}")
        print(f"  - Both: {both_failures}")
        print("\nMetrics:")
        print(f"  Average Planning Time: {avg_planning_time:.3f}s")
        print(f"  Average Path Length: {avg_path_length:.3f}")
        print(f"  Average Energy Consumption: {avg_energy:.3f}")
        print(f"  Average Smoothness: {avg_smoothness:.3f}")
        print(f"  Average Min Distance to Obstacles: {avg_min_dist_obs:.3f}")
        print(f"  Average Min Distance to Robots: {avg_min_dist_robots:.3f}")
        print(f"  Average Collisions: {avg_collisions:.2f}")
        print(f"  Average Goals Not Reached: {avg_not_reached:.2f}")
        print(f"\nResults saved to: {str(output_file)}")
        print(f"Summary saved to: {str(summary_file)}")
        print(f"Metrics saved to: {str(metrics_file)}")

    return str(output_file), str(summary_file), summary
