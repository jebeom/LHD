import os
import sys
import argparse
import torch
from pathlib import Path
from tqdm import tqdm

current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(os.path.dirname(current_dir))
sys.path.insert(0, project_root)

from transformers import CLIPTokenizer, CLIPTextModel
from PIL import Image

from src.eval.eval_utils import (
    str2bool, load_obstacle_mask_from_config, create_model_from_checkpoint
)
from src.models.ddpm.denoising_diffusion import Unet
from src.models.heat.heat_diffusion import HeatDiffusion

from scalability_setup import load_configs, prepare_scalability_goals
from scalability_runner import run_scalability_evaluation, save_scalability_results
from scalability_viz import save_trajectory_visualization, create_trajectory_video


def main():
    parser = argparse.ArgumentParser(description='LHD Scalability Evaluation')
    parser.add_argument('--map', type=str, default='drop', 
                       choices=['drop', 'conveyor', 'room', 'shelf'],
                       help='Map to test (drop, conveyor, room, shelf)')
    parser.add_argument('--device', type=str, default='cuda', help='Device (cuda/cpu)')
    parser.add_argument('--output_dir', type=str, default='scalability_results',
                       help='Output directory for results')
    parser.add_argument('--obstacle_variations', type=int, default=12,
                       help='Number of obstacle variations')
    parser.add_argument('--position_variations', type=int, default=10,
                       help='Number of position variations')
    parser.add_argument('--seed', type=int, default=42, help='Base random seed')
    parser.add_argument('--robot_counts', type=str, default='15,20,25,30',
                       help='Comma-separated list of robot counts to test')
    parser.add_argument('--visualize', type=str2bool, default=True,
                       help='Whether to save visualizations')
    args = parser.parse_args()
    
    robot_counts = [int(x) for x in args.robot_counts.split(',')]
    
    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    print(f"Testing map: {args.map}")
    print(f"Testing robot counts: {robot_counts}")
    
    scalability_config_path = os.path.join(current_dir, "scalability_config.yaml")
    eval_config, scalability_config = load_configs(project_root, scalability_config_path)
    
    map_config = scalability_config['maps'][args.map]
    num_goals = map_config['num_goals']
    checkpoint_key = map_config['checkpoint_key']
    
    img_size = eval_config['image_size']
    goal_bounds = eval_config['goal_bounds']
    
    print("Loading CLIP model...")
    tokenizer = CLIPTokenizer.from_pretrained("openai/clip-vit-base-patch32")
    text_encoder = CLIPTextModel.from_pretrained("openai/clip-vit-base-patch32")
    
    bg_path = os.path.join(project_root, eval_config['background_map'])
    bg_image = Image.open(bg_path).convert('RGB')
    bg_size = eval_config['visualization']['background_size']
    if bg_image.size != (bg_size, bg_size):
        bg_image = bg_image.resize((bg_size, bg_size), Image.LANCZOS)
    
    print(f"Loading obstacle masks for {args.map}...")
    obstacle_tensors = load_obstacle_mask_from_config(
        args.map, img_size, device, eval_config, project_root
    )
    
    print(f"Loading model ({args.map} {num_goals}goal checkpoint)...")
    checkpoint_path = os.path.join(project_root, eval_config['model_checkpoints'][checkpoint_key][num_goals])
    model = create_model_from_checkpoint(img_size, device, checkpoint_path, Unet)
    
    diff_config = eval_config['diffusion']
    diffusion = HeatDiffusion(
        image_size=img_size,
        u0=diff_config['u0'],
        noise_steps=diff_config['noise_steps'],
        min_heat_step=diff_config['min_heat_step'],
        max_heat_step=diff_config['max_heat_step'],
        time_type=diff_config['time_type'],
        device=device,
    )
    
    output_dir = Path(args.output_dir) / args.map
    output_dir.mkdir(parents=True, exist_ok=True)
    
    results_dict = {}
    
    for num_robots in robot_counts:
        print(f"\n{'='*60}")
        print(f"EVALUATING WITH {num_robots} ROBOTS")
        print(f"{'='*60}")
        
        goal_images, goal_type_prompts, robot_prompts = prepare_scalability_goals(
            scalability_config, args.map, num_robots, project_root
        )
        print(f"Goal images: {len(goal_images)} (fixed map goals)")
        print(f"Robot prompts: {len(robot_prompts)} ({num_robots} robots)")
        
        results = []
        total_runs = args.obstacle_variations * args.position_variations
        
        viz_dir = output_dir / f"visualizations_{num_robots}robots"
        video_dir = output_dir / f"videos_{num_robots}robots"

        if args.visualize:
            viz_dir.mkdir(parents=True, exist_ok=True)
            video_dir.mkdir(parents=True, exist_ok=True)
        
        with tqdm(total=total_runs, desc=f"{num_robots} robots") as pbar:
            for obs_idx in range(args.obstacle_variations):
                for pos_idx in range(args.position_variations):
                    result = run_scalability_evaluation(
                        args.map, num_goals, num_robots, obs_idx, pos_idx,
                        model, diffusion, obstacle_tensors, goal_images, goal_type_prompts, robot_prompts,
                        bg_image, img_size, goal_bounds, device, tokenizer, text_encoder,
                        eval_config, seed_base=args.seed + 1000
                    )
                    
                    trajectory = result.pop('trajectory')
                    background = result.pop('background')
                    
                    if args.visualize:
                        final_trajectories = torch.stack(trajectory).permute(1, 2, 0, 3).flip(dims=[2])
                        viz_path = viz_dir / f"traj_{num_robots}robots_obs{obs_idx:02d}_pos{pos_idx:02d}.png"
                        viz_config = eval_config['visualization']
                        
                        save_trajectory_visualization(
                            final_trajectories, robot_prompts, background, viz_path, viz_config
                        )
                        
                        video_path = video_dir / f"video_{num_robots}robots_obs{obs_idx:02d}_pos{pos_idx:02d}.mp4"
                        
                        create_trajectory_video(
                            trajectory, robot_prompts, background, video_path, viz_config
                        )
                              
                    results.append(result)
                    pbar.update(1)
                    
                    if len(results) > 0:
                        current_success_rate = sum(r['success'] for r in results) / len(results)
                        pbar.set_description(f"{num_robots} robots (Success: {current_success_rate:.2%})")
        
        results_dict[num_robots] = results
    
    save_scalability_results(results_dict, output_dir)
    
    print("\n" + "="*60)
    print("SCALABILITY EVALUATION COMPLETE")
    print("="*60)


if __name__ == "__main__":
    main()
