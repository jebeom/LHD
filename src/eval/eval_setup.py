import os
import yaml
from PIL import Image
import torch
from transformers import CLIPTokenizer, CLIPTextModel

from src.eval.eval_utils import (
    load_obstacle_mask_from_config,
    create_mask_from_binary_csv,
    create_model_from_checkpoint,
)
from src.models.ddpm.denoising_diffusion import Unet
from src.models.heat.heat_diffusion import HeatDiffusion


def load_and_merge_configs(base_config_path, eval_config_path):
    with open(base_config_path, 'r') as f:
        base_config = yaml.safe_load(f)
    
    with open(eval_config_path, 'r') as f:
        eval_config = yaml.safe_load(f)
    
    merged = {**base_config, **eval_config}
    
    return merged


def prepare_resources(args, project_root):
    base_config_path = os.path.join(project_root, "configs", "base_config.yaml")
    eval_config_path = os.path.join(project_root, args.config)
    eval_config = load_and_merge_configs(base_config_path, eval_config_path)

    img_size = eval_config['image_size']  
    goal_bounds = eval_config['goal_bounds']

    # Load CLIP
    tokenizer = CLIPTokenizer.from_pretrained("openai/clip-vit-base-patch32")
    text_encoder = CLIPTextModel.from_pretrained("openai/clip-vit-base-patch32")

    bg_path = os.path.join(project_root, eval_config['background_map'])
    bg_image = Image.open(bg_path).convert('RGB')
    bg_size = eval_config['visualization']['background_size']
    if bg_image.size != (bg_size, bg_size):
        bg_image = bg_image.resize((bg_size, bg_size), Image.LANCZOS)

    goal_config = eval_config['goal_configs'][args.num_goals]
    goal_image_paths = [os.path.join(project_root, path) for path in goal_config["images"]]
    goal_images = [Image.open(path) for path in goal_image_paths]
    base_size = goal_images[0].size
    goal_images_resized = [img.resize(base_size, Image.LANCZOS) for img in goal_images]
    goal_prompts = goal_config["prompts"]

    obstacle_tensors = load_obstacle_mask_from_config(
        args.map, img_size, 
        torch.device(args.device if torch.cuda.is_available() else 'cpu'), 
        eval_config, project_root
    )

    ood_empty_path = os.path.join(project_root, eval_config['mask_paths']['ood_empty'])
    obstacle_ood = create_mask_from_binary_csv(
        csv_path=ood_empty_path, 
        img_size=img_size, 
        device=torch.device(args.device if torch.cuda.is_available() else 'cpu')
    )

    # Model
    checkpoint_path = os.path.join(
        project_root, 
        eval_config['model_checkpoints'][args.map][args.num_goals]
    )
    model = create_model_from_checkpoint(
        img_size, 
        torch.device(args.device if torch.cuda.is_available() else 'cpu'), 
        checkpoint_path, 
        Unet
    )

    # Diffusion
    diff_config = eval_config['diffusion']
    diffusion = HeatDiffusion(
        image_size=img_size,
        u0=diff_config['u0'],
        noise_steps=diff_config['noise_steps'],
        min_heat_step=diff_config['min_heat_step'],
        max_heat_step=diff_config['max_heat_step'],
        time_type=diff_config['time_type'],
        device=torch.device(args.device if torch.cuda.is_available() else 'cpu'),
    )

    return {
        'eval_config': eval_config,
        'tokenizer': tokenizer,
        'text_encoder': text_encoder,
        'bg_image': bg_image,
        'goal_images_resized': goal_images_resized,
        'goal_prompts': goal_prompts,
        'obstacle_tensors': obstacle_tensors,
        'obstacle_ood': obstacle_ood,
        'model': model,
        'diffusion': diffusion,
        'img_size': img_size,
        'goal_bounds': goal_bounds,
    }

