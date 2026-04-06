import os
import yaml
from PIL import Image
import torch
from transformers import CLIPTokenizer, CLIPTextModel

from src.train.train_utils import Unet2D
from src.models.heat.heat_diffusion import HeatDiffusion

def load_configs(base_config_path, train_config_path):
    with open(base_config_path, 'r') as f:
        base_config = yaml.safe_load(f)
    
    with open(train_config_path, 'r') as f:
        train_config = yaml.safe_load(f)
    
    config = {**base_config, **train_config}
    
    return config


def prepare_goal_resources(config, num_goals, project_root):
    goal_config = config['goal_configs'].get(num_goals)
    if goal_config is None:
        raise ValueError(f"No goal configuration found for {num_goals} goals")
    
    goal_image_paths = [
        os.path.join(project_root, path) 
        for path in goal_config['images']
    ]
    goal_images = [Image.open(path).convert('RGBA') for path in goal_image_paths]
    
    base_size = goal_images[0].size
    goal_images_resized = [
        img.resize(base_size, Image.LANCZOS) 
        for img in goal_images
    ]
    
    goal_prompts = goal_config['prompts']
    
    return {
        'goal_images_resized': goal_images_resized,
        'goal_prompts': goal_prompts,
    }


def prepare_background(config, project_root):
    bg_path = os.path.join(project_root, config['background_map'])
    return Image.open(bg_path)


def prepare_model(config, device):
    img_size = config['image_size']
    diffusion_config = config['diffusion']
    model_config = config.get('model', {})
    
    model = Unet2D(
        dim=img_size,
        out_dim=model_config.get('out_dim', 2),
        dim_mults=tuple(model_config.get('dim_mults', [1, 2, 4, 8]))
    ).to(device)
    
    diffusion = HeatDiffusion(
        image_size=img_size,
        u0=diffusion_config['u0'],
        noise_steps=diffusion_config['noise_steps'],
        min_heat_step=diffusion_config['min_heat_step'],
        max_heat_step=diffusion_config['max_heat_step'],
        time_type=diffusion_config['time_type'],
        device=device,
    )
    
    return {
        'model': model,
        'diffusion': diffusion,
    }


def prepare_train_resources(args, project_root):
    base_config_path = os.path.join(project_root, args.config)
    train_config_path = os.path.join(
        project_root, 
        getattr(args, 'train_config', 'configs/train_config.yaml')
    )
    
    config = load_configs(base_config_path, train_config_path)
    
    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    
    goal_resources = prepare_goal_resources(config, args.num_goals, project_root)
    bg_image = prepare_background(config, project_root)
    model_resources = prepare_model(config, device)
    
    tokenizer = CLIPTokenizer.from_pretrained("openai/clip-vit-base-patch32")
    text_encoder = CLIPTextModel.from_pretrained("openai/clip-vit-base-patch32").to(device).eval()
    
    map_configs = config.get('map_configs', {})
    map_config = map_configs.get(args.map, map_configs.get('default', {}))
    
    return {
        'config': config,
        'device': device,
        'goal_images_resized': goal_resources['goal_images_resized'],
        'goal_prompts': goal_resources['goal_prompts'],
        'bg_image': bg_image,
        'model': model_resources['model'],
        'diffusion': model_resources['diffusion'],
        'tokenizer': tokenizer,
        'text_encoder': text_encoder,
        'map_config': map_config,
        'img_size': config['image_size'],
        'goal_bounds': config['goal_bounds'],
        'project_root': project_root,
    }

