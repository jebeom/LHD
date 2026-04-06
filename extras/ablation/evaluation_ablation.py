import os
import sys
import yaml
import torch
import argparse
from pathlib import Path
from tqdm import tqdm
from PIL import Image

current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(os.path.dirname(current_dir))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from transformers import CLIPTokenizer, CLIPTextModel

from src.eval.eval_setup import load_and_merge_configs
from src.eval.runner import run_evaluation
from src.eval.eval_utils import create_model_from_checkpoint, load_obstacle_mask_from_config
from src.eval.reporting import save_visualization, save_failure_video
from src.models.ddpm.denoising_diffusion import Unet
from src.models.heat.heat_diffusion import HeatDiffusion


def main():
    parser = argparse.ArgumentParser(description='Ablation Study: Gaussian vs Heat Diffusion')
    parser.add_argument('--config', type=str, default='configs/evaluation_config.yaml',
                        help='Path to evaluation config file')
    parser.add_argument('--device', type=str, default='cuda', help='Device to use')
    parser.add_argument('--obstacle_variations', type=int, default=12, help='Number of obstacle variations')
    parser.add_argument('--position_variations', type=int, default=10, help='Number of position variations')
    args = parser.parse_args()
    
    gaussian_config_path = os.path.join(current_dir, 'gaussian_config.yaml')
    with open(gaussian_config_path, 'r') as f:
        gaussian_config = yaml.safe_load(f)
    
    base_config_path = os.path.join(project_root, "configs", "base_config.yaml")
    eval_config_path = os.path.join(project_root, args.config)
    eval_config = load_and_merge_configs(base_config_path, eval_config_path)
    
    num_goals = 6
    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    
    print("=" * 70)
    print("Ablation Study: Gaussian vs Heat Diffusion")
    print("=" * 70)
    print(f"Goals: {num_goals}")
    print(f"Device: {device}")
    
    img_size = eval_config['image_size']
    goal_bounds = eval_config['goal_bounds']
    
    gaussian_checkpoint = os.path.join(project_root, f'ckpt/extras/ablation/{num_goals}goal.pt')
    heat_checkpoint = os.path.join(project_root, f'ckpt/drop/{num_goals}goal.pt')
    
    if not os.path.exists(gaussian_checkpoint):
        print(f"⚠️  Gaussian checkpoint not found: {gaussian_checkpoint}")
        return
    
    if not os.path.exists(heat_checkpoint):
        print(f"⚠️  Heat checkpoint not found: {heat_checkpoint}")
        return
    
    print(f"\n✓ Gaussian checkpoint: {gaussian_checkpoint}")
    print(f"✓ Heat checkpoint: {heat_checkpoint}")
    
    tokenizer = CLIPTokenizer.from_pretrained("openai/clip-vit-base-patch32")
    text_encoder = CLIPTextModel.from_pretrained("openai/clip-vit-base-patch32")
    
    bg_size = eval_config['visualization']['background_size']
    
    print("\nLoading models...")
    gaussian_model = create_model_from_checkpoint(img_size, device, gaussian_checkpoint, Unet)
    heat_model = create_model_from_checkpoint(img_size, device, heat_checkpoint, Unet)
    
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
    
    goal_config = eval_config['goal_configs'][num_goals]
    goal_image_paths = [os.path.join(project_root, p) for p in goal_config["images"]]
    goal_images = [Image.open(p) for p in goal_image_paths]
    goal_prompts = goal_config["prompts"]
    
    bg_path = os.path.join(project_root, eval_config['background_map'])
    bg_image = Image.open(bg_path).convert('RGB').resize((bg_size, bg_size), Image.LANCZOS)
    
    obstacle_tensors = load_obstacle_mask_from_config(
        "drop", img_size, device, eval_config, project_root
    )
    
    output_dir = Path(current_dir) / 'ablation_results'
    output_dir.mkdir(parents=True, exist_ok=True)
    
    gaussian_viz_dir = output_dir / "gaussian" / "visualizations"
    gaussian_viz_dir.mkdir(parents=True, exist_ok=True)
    gaussian_video_dir = output_dir / "gaussian" / "videos"
    gaussian_video_dir.mkdir(parents=True, exist_ok=True)
    
    heat_viz_dir = output_dir / "heat" / "visualizations"
    heat_viz_dir.mkdir(parents=True, exist_ok=True)
    heat_video_dir = output_dir / "heat" / "videos"
    heat_video_dir.mkdir(parents=True, exist_ok=True)
    
    heat_no_collision_viz_dir = output_dir / "heat_no_collision" / "visualizations"
    heat_no_collision_viz_dir.mkdir(parents=True, exist_ok=True)
    heat_no_collision_video_dir = output_dir / "heat_no_collision" / "videos"
    heat_no_collision_video_dir.mkdir(parents=True, exist_ok=True)

    gaussian_successes = 0
    heat_successes = 0
    heat_no_collision_successes = 0
    
    gaussian_step_size = gaussian_config['gaussian_ablation']['inference']['step_size']
    seed_base = eval_config.get('seed', 42)
    
    total_runs = args.obstacle_variations * args.position_variations
    trial_idx = 0
    
    viz_config = eval_config['visualization']
    
    with tqdm(total=total_runs, desc="Evaluation") as pbar:
        for obs_idx in range(args.obstacle_variations):
            for pos_idx in range(args.position_variations):
                gaussian_result = run_evaluation(
                    'drop', num_goals,
                    obstacle_var_idx=obs_idx,
                    position_var_idx=pos_idx,
                    model=gaussian_model,
                    diffusion=diffusion,
                    obstacle_tensors=obstacle_tensors,
                    goal_images=goal_images,
                    goal_prompts=goal_prompts,
                    bg_image=bg_image,
                    img_size=img_size,
                    goal_bounds=goal_bounds,
                    device=device,
                    tokenizer=tokenizer,
                    text_encoder=text_encoder,
                    obstacle_ood=None,
                    eval_config=eval_config,
                    seed_base=seed_base + 1000,
                    use_gaussian=True,
                    step_size=gaussian_step_size
                )
                
                gaussian_trajectory = gaussian_result.pop('trajectory')
                gaussian_background = gaussian_result.pop('background')

                gaussian_final_traj = torch.stack(gaussian_trajectory).permute(1, 2, 0, 3).flip(dims=[2])
                gaussian_viz_path = gaussian_viz_dir / f"traj_obs{obs_idx:02d}_pos{pos_idx:02d}.png"
                save_visualization(gaussian_final_traj, gaussian_background, str(gaussian_viz_path), viz_config)
                
                gaussian_video_path = gaussian_video_dir / f"video_obs{obs_idx:02d}_pos{pos_idx:02d}.mp4"
                save_failure_video(gaussian_trajectory, gaussian_background, str(gaussian_video_path), viz_config)
                
                if gaussian_result['success'] > 0.5:
                    gaussian_successes += 1
                
                heat_no_collision_result = run_evaluation(
                    'drop', num_goals,
                    obstacle_var_idx=obs_idx,
                    position_var_idx=pos_idx,
                    model=heat_model,
                    diffusion=diffusion,
                    obstacle_tensors=obstacle_tensors,
                    goal_images=goal_images,
                    goal_prompts=goal_prompts,
                    bg_image=bg_image,
                    img_size=img_size,
                    goal_bounds=goal_bounds,
                    device=device,
                    tokenizer=tokenizer,
                    text_encoder=text_encoder,
                    obstacle_ood=None,
                    eval_config=eval_config,
                    seed_base=seed_base + 1000,
                    use_inter_robot_collision=False
                )
                
                heat_no_collision_trajectory = heat_no_collision_result.pop('trajectory')
                heat_no_collision_background = heat_no_collision_result.pop('background')
                
                heat_no_collision_final_traj = torch.stack(heat_no_collision_trajectory).permute(1, 2, 0, 3).flip(dims=[2])
                heat_no_collision_viz_path = heat_no_collision_viz_dir / f"traj_obs{obs_idx:02d}_pos{pos_idx:02d}.png"
                save_visualization(heat_no_collision_final_traj, heat_no_collision_background, str(heat_no_collision_viz_path), viz_config)
                
                heat_no_collision_video_path = heat_no_collision_video_dir / f"video_obs{obs_idx:02d}_pos{pos_idx:02d}.mp4"
                save_failure_video(heat_no_collision_trajectory, heat_no_collision_background, str(heat_no_collision_video_path), viz_config)
                
                if heat_no_collision_result['success'] > 0.5:
                    heat_no_collision_successes += 1
                
                heat_result = run_evaluation(
                    'drop', num_goals,
                    obstacle_var_idx=obs_idx,
                    position_var_idx=pos_idx,
                    model=heat_model,
                    diffusion=diffusion,
                    obstacle_tensors=obstacle_tensors,
                    goal_images=goal_images,
                    goal_prompts=goal_prompts,
                    bg_image=bg_image,
                    img_size=img_size,
                    goal_bounds=goal_bounds,
                    device=device,
                    tokenizer=tokenizer,
                    text_encoder=text_encoder,
                    obstacle_ood=None,
                    eval_config=eval_config,
                    seed_base=seed_base + 1000
                )
                
                heat_trajectory = heat_result.pop('trajectory')
                heat_background = heat_result.pop('background')
                
                heat_final_traj = torch.stack(heat_trajectory).permute(1, 2, 0, 3).flip(dims=[2])
                heat_viz_path = heat_viz_dir / f"traj_obs{obs_idx:02d}_pos{pos_idx:02d}.png"
                save_visualization(heat_final_traj, heat_background, str(heat_viz_path), viz_config)
                
                heat_video_path = heat_video_dir / f"video_obs{obs_idx:02d}_pos{pos_idx:02d}.mp4"
                save_failure_video(heat_trajectory, heat_background, str(heat_video_path), viz_config)
                
                if heat_result['success'] > 0.5:
                    heat_successes += 1
                    
                    
                trial_idx += 1
                gaussian_sr = gaussian_successes / trial_idx
                heat_sr = heat_successes / trial_idx
                heat_no_coll_sr = heat_no_collision_successes / trial_idx
                pbar.update(1)
                pbar.set_description(f"G: {gaussian_sr:.0%} | H: {heat_sr:.0%} | H_NC: {heat_no_coll_sr:.0%}")
    
    gaussian_success_rate = gaussian_successes / total_runs
    heat_success_rate = heat_successes / total_runs
    heat_no_collision_success_rate = heat_no_collision_successes / total_runs
    improvement_heat_vs_gaussian = heat_success_rate - gaussian_success_rate
    improvement_collision_guidance = heat_success_rate - heat_no_collision_success_rate
    
    results = {
        'num_trials': total_runs,
        'obstacle_variations': args.obstacle_variations,
        'position_variations': args.position_variations,
        'gaussian_success_rate': float(gaussian_success_rate),
        'heat_success_rate': float(heat_success_rate),
        'heat_no_collision_success_rate': float(heat_no_collision_success_rate),
        'improvement_heat_vs_gaussian': float(improvement_heat_vs_gaussian),
        'improvement_collision_guidance': float(improvement_collision_guidance)
    }
    
    results_path = output_dir / 'results.yaml'
    with open(results_path, 'w') as f:
        yaml.dump(results, f, default_flow_style=False)
    
    print(f"\n{'=' * 70}")
    print(f"ABLATION STUDY RESULTS")
    print(f"{'=' * 70}")
    print(f"\nGaussian Model")
    print(f"  Success Rate: {gaussian_success_rate:.0%} ({gaussian_successes}/{total_runs})")
    print(f"\nHeat Model (without collision guidance):")
    print(f"  Success Rate: {heat_no_collision_success_rate:.0%} ({heat_no_collision_successes}/{total_runs})")
    print(f"\nHeat Model (with collision guidance):")
    print(f"  Success Rate: {heat_success_rate:.0%} ({heat_successes}/{total_runs})")
    print(f"\n{'=' * 70}")
    print(f"Improvements:")
    print(f"  Heat vs Gaussian: {improvement_heat_vs_gaussian:+.0%}")
    print(f"  Inter-Robot Collision Guidance Effect: {improvement_collision_guidance:+.0%}")
    print(f"\n{'=' * 70}")
    print(f"\n✓ Results saved to: {results_path}")
    print(f"✓ Visualizations saved to: {output_dir}")
    print(f"\n✓ Evaluation completed!")


if __name__ == "__main__":
    main()