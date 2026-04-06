#!/usr/bin/env python3
"""
Evaluation Script 
"""

import os
import sys
import argparse
import torch
import pandas as pd
from pathlib import Path
from tqdm import tqdm

# Add project root to path
current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = current_dir
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from src.eval.eval_utils import str2bool
from src.eval.reporting import save_visualization, save_failure_video, save_results_and_summary
from src.eval.eval_setup import prepare_resources
from src.eval.runner import run_evaluation

def main():
    parser = argparse.ArgumentParser(description='LHD Evaluation')
    parser.add_argument('--map', type=str, required=True, 
                       choices=['drop', 'conveyor', 'shelf', 'room', 'ood'],
                       help='Map name')
    parser.add_argument('--num_goals', type=int, required=True, choices=[3, 6, 9],
                       help='Number of goals')
    parser.add_argument('--device', type=str, default='cuda', help='Device (cuda/cpu)')
    parser.add_argument('--output_dir', type=str, default='evaluation_results',
                       help='Output directory for results')
    parser.add_argument('--obstacle_variations', type=int, default=12,
                       help='Number of obstacle variations')
    parser.add_argument('--position_variations', type=int, default=10,
                       help='Number of position variations')
    parser.add_argument('--seed', type=int, default=42,
                       help='Base random seed')
    parser.add_argument('--config', type=str, default='configs/evaluation_config.yaml',
                       help='Path to evaluation config file')
    parser.add_argument('--visualize', type=str2bool, default=True,
                        help='Whether to save visualizations (true/false)')
    parser.add_argument('--do_print', type=str2bool, default=True,
                        help='Whether to print summary to stdout (true/false)')
    args = parser.parse_args()
    
    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    print(f"Map: {args.map}, Goals: {args.num_goals}")

    print("Preparing resources...")
    resources = prepare_resources(args, project_root)
    eval_config = resources['eval_config']
    tokenizer = resources['tokenizer']
    text_encoder = resources['text_encoder']
    bg_image = resources['bg_image']
    goal_images_resized = resources['goal_images_resized']
    goal_prompts = resources['goal_prompts']
    obstacle_tensors = resources['obstacle_tensors']
    obstacle_ood = resources['obstacle_ood']
    model = resources['model']
    diffusion = resources['diffusion']
    img_size = resources['img_size']
    goal_bounds = resources['goal_bounds']
    
    results = []
    total_runs = args.obstacle_variations * args.position_variations
    
    print(f"\nStarting evaluation: {total_runs} total runs")
    print(f"({args.obstacle_variations} obstacle variations × {args.position_variations} position variations)")
    
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    viz_dir = output_dir / "visualizations" / f"{args.map}_{args.num_goals}goal"
    viz_dir.mkdir(parents=True, exist_ok=True)
    
    video_dir = output_dir / "failure_videos" / f"{args.map}_{args.num_goals}goal"
    video_dir.mkdir(parents=True, exist_ok=True)
    
    with tqdm(total=total_runs, desc="Evaluation") as pbar:
        for obs_idx in range(args.obstacle_variations):
            for pos_idx in range(args.position_variations):
                result = run_evaluation(
                    args.map, args.num_goals, obs_idx, pos_idx,
                    model, diffusion, obstacle_tensors, goal_images_resized, goal_prompts,
                    bg_image, img_size, goal_bounds, device, tokenizer, text_encoder, 
                    obstacle_ood, eval_config,
                    seed_base=args.seed + 1000
                )
                
                trajectory = result.pop('trajectory')
                background = result.pop('background')
                final_trajectories = torch.stack(trajectory).permute(1, 2, 0, 3).flip(dims=[2])
                
                # Save visualization 
                if args.visualize:
                    viz_path = viz_dir / f"traj_{args.map}_{args.num_goals}goal_obs{obs_idx:02d}_pos{pos_idx:02d}.png"
                    viz_config = eval_config['visualization']
                    save_visualization(final_trajectories, background, str(viz_path), viz_config)

                # Generate video for failed cases 
                if not result['success'] and args.visualize:
                    video_path = video_dir / f"fail_{args.map}_{args.num_goals}goal_obs{obs_idx:02d}_pos{pos_idx:02d}.mp4"
                    viz_config = eval_config['visualization']
                    save_failure_video(trajectory, background, str(video_path), viz_config)
                
                results.append(result)
                pbar.update(1)
                
                if len(results) > 0:
                    current_success_rate = sum(r['success'] for r in results) / len(results)
                    pbar.set_description(f"Eval (Success: {current_success_rate:.2%})")
    
    save_results_and_summary(results, output_dir, args, do_print=args.do_print)


if __name__ == "__main__":
    main()
