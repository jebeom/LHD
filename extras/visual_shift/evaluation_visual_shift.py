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

from src.eval.eval_setup import load_and_merge_configs
from src.eval.runner import run_evaluation
from src.eval.eval_utils import create_model_from_checkpoint
from src.eval.reporting import save_visualization, save_failure_video
from src.utils.utils import randgen_obstacle_mask
from src.models.ddpm.denoising_diffusion import Unet
from src.models.heat.heat_diffusion import HeatDiffusion
from transformers import CLIPTokenizer, CLIPTextModel


def main():
    parser = argparse.ArgumentParser(description='Visual Shift Evaluation')
    parser.add_argument('--robot_counts', type=int, 
                        help='Number of robots (goals) to test: 3, 6, or 9 (not used if --use_heavy_model is set)')
    parser.add_argument('--background', type=str, required=True, 
                        choices=['origin', 'light', 'dark', 'clutter', 'texture'],
                        help='Background type to evaluate')
    parser.add_argument('--use_background_variance', action='store_true',
                        help='Use background variance model (ckpt/extras/visual_shift/6goal.pt) instead of original model')
    args = parser.parse_args()
    
    if args.use_background_variance and args.robot_counts is not None:
        parser.error("--robot_counts cannot be used with --use_background_variance (automatically set to 6)")
    
    if args.use_background_variance:
        num_goals = 9 
        model_type = 'variance'
        print("Using background variance model (fixed to 9 goals)")
    else:
        if args.robot_counts is None:
            parser.error("--robot_counts is required when not using --use_background_variance")
        num_goals = args.robot_counts
        model_type = 'original'
    
    bg_type = args.background
    
    print("=" * 70)
    print("Visual Shift Evaluation")
    print("=" * 70)
    print(f"Model type: {model_type}")
    print(f"Robot counts: {num_goals}")
    print(f"Background: {bg_type}")

    vs_config_path = os.path.join(current_dir, 'visual_shift_config.yaml')
    with open(vs_config_path, 'r') as f:
        vs_config = yaml.safe_load(f)
    
    base_config = load_and_merge_configs(
        os.path.join(project_root, 'configs/base_config.yaml'),
        os.path.join(project_root, 'configs/evaluation_config.yaml')
    )
    
    eval_settings = vs_config['evaluation']
    num_trials = eval_settings['num_trials']
    seed = eval_settings['seed']
    
    bg_map = {
        'origin': 'assets/map/top_down_view_scene.png',
        'light': 'extras/visual_shift/background/top_down_view_scene_light.png',
        'dark': 'extras/visual_shift/background/top_down_view_scene_dark.png',
        'clutter': 'extras/visual_shift/background/top_down_view_scene_clutter.png',
        'texture': 'extras/visual_shift/background/top_down_view_scene_texture.png'
    }
    
    background_path = bg_map[bg_type]
    
    device = torch.device(eval_settings['device'])
    img_size = base_config['image_size']
    goal_bounds = base_config['goal_bounds']
    
    if model_type == 'variance':
        checkpoint_path = os.path.join(project_root, f'ckpt/extras/visual_shift/{num_goals}goal.pt')
    else:
        checkpoint_path = os.path.join(project_root, f'ckpt/ood/{num_goals}goal.pt')

    if not os.path.exists(checkpoint_path):
        print(f"⚠️  Checkpoint not found: {checkpoint_path}")
        return
    
    tokenizer = CLIPTokenizer.from_pretrained("openai/clip-vit-base-patch32")
    text_encoder = CLIPTextModel.from_pretrained("openai/clip-vit-base-patch32")
    
    bg_size = base_config['visualization']['background_size']
    
    print("\nLoading model...")
    model = create_model_from_checkpoint(img_size, device, checkpoint_path, Unet)
    
    diff_config = base_config['diffusion']
    diffusion = HeatDiffusion(
        image_size=img_size,
        u0=diff_config['u0'],
        noise_steps=diff_config['noise_steps'],
        min_heat_step=diff_config['min_heat_step'],
        max_heat_step=diff_config['max_heat_step'],
        time_type=diff_config['time_type'],
        device=device,
    )
    
    goal_config = base_config['goal_configs'][num_goals]
    goal_image_paths = [os.path.join(project_root, p) for p in goal_config["images"]]
    goal_images = [Image.open(p) for p in goal_image_paths]  
    goal_prompts = goal_config["prompts"]
    
    if model_type == 'variance':
        output_dir = Path('visual_shift_results') / 'variance_model' / bg_type
    else:
        output_dir = Path('visual_shift_results') / f"{num_goals}goal" / bg_type
    output_dir.mkdir(parents=True, exist_ok=True)
    
    viz_dir = output_dir / "visualizations"
    viz_dir.mkdir(parents=True, exist_ok=True)

    video_dir = output_dir / "videos"
    video_dir.mkdir(parents=True, exist_ok=True)
    
    bg_only_dir = output_dir / "backgrounds"
    bg_only_dir.mkdir(parents=True, exist_ok=True)

    bg_path = os.path.join(project_root, background_path)
    bg_image = Image.open(bg_path).convert('RGB').resize((bg_size, bg_size), Image.LANCZOS)
    
    successes = 0
    
    with tqdm(total=num_trials, desc=f"{bg_type}") as pbar:
        for trial_idx in range(num_trials):
            obstacle_mask = randgen_obstacle_mask(
                batch_size=1,
                image_size=img_size,
                seed=seed + trial_idx,
                device=device
            )
            obstacle_tensors = obstacle_mask.unsqueeze(1)
            
            result = run_evaluation(
                'visual_shift', num_goals,
                obstacle_var_idx=0,
                position_var_idx=trial_idx,
                model=model,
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
                eval_config=base_config,
                seed_base=seed + 1000
            )
            
            trajectory = result.pop('trajectory')
            background = result.pop('background')
            
            bg_only_path = bg_only_dir / f"background_trial{trial_idx:03d}.png"
            background.save(str(bg_only_path))
            
            final_trajectories = torch.stack(trajectory).permute(1, 2, 0, 3).flip(dims=[2])
            viz_path = viz_dir / f"traj_{num_goals}robots_trial{trial_idx:03d}.png"
            viz_config = base_config['visualization']
            save_visualization(final_trajectories, background, str(viz_path), viz_config)
            

            video_path = video_dir / f'video_{num_goals}robots_trial{trial_idx:03d}.mp4'
            save_failure_video(trajectory, background, str(video_path), viz_config)
            
            if result['success'] > 0.5:
                successes += 1
            
            pbar.update(1)
            pbar.set_description(f"{bg_type} (Success: {successes/(trial_idx+1):.2%})")
    
    success_rate = successes / num_trials
    
    print(f"\n{'=' * 70}")
    print(f"RESULTS FOR {num_goals} GOALS - {bg_type.upper()}")
    print(f"{'=' * 70}")
    print(f"Success Rate: {success_rate:.2%}")
    print(f"\n✓ Evaluation completed!")


if __name__ == "__main__":
    main()

