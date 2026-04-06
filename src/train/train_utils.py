import os
import torch
from typing import Optional

from src.models.ddpm.denoising_diffusion import Unet
from src.utils.diffusion_utils import bilinear_interpolate_samples
from src.utils.utils import (
    create_mask_from_binary_csv,
    apply_random_obstacle_variations_fix_seed,
    apply_shelf_obstacle_variations_fix_seed,
    apply_room_obstacle_variations_fix_seed
)

class Unet2D(Unet):
    
    def __init__(self, dim, out_dim, dim_mults=(1, 2, 4, 8)):
        super().__init__(dim=dim, out_dim=out_dim, dim_mults=dim_mults)

    def forward(self, obs, t, prompt, x_t: Optional[torch.Tensor] = None):
        score_field = super().forward(obs, t, prompt=prompt)
        
        if x_t is not None:
            score = bilinear_interpolate_samples(score_field, x_t)
            return score, score_field.permute(0, 2, 3, 1)
        else:
            return score_field.permute(0, 2, 3, 1)


def load_checkpoint(model, optimizer, scaler, checkpoint_path, device):
    ckpt = torch.load(checkpoint_path, map_location=device)
    
    if isinstance(ckpt, dict) and 'model' in ckpt:
        model.load_state_dict(ckpt['model'])
        optimizer.load_state_dict(ckpt.get('optimizer', {}))
        scaler.load_state_dict(ckpt.get('scaler', {}))
        start_iter = ckpt.get('iter', 0) + 1
    else:
        model.load_state_dict(ckpt)
        start_iter = 0
    
    print(f"✓ Loaded checkpoint from {checkpoint_path}")
    print(f"  Resuming from iteration {start_iter}")
    
    return start_iter


def save_checkpoint(model, optimizer, scaler, iteration, save_path):
    ckpt_data = {
        'iter': iteration,
        'model': model.state_dict(),
        'optimizer': optimizer.state_dict(),
        'scaler': scaler.state_dict(),
    }
    torch.save(ckpt_data, save_path)
    print(f"✓ Checkpoint saved at iteration {iteration} to {save_path}")


def load_train_obstacle_masks(map_name, batch_size, img_size, device, config, project_root):
    mask_paths = config['mask_paths']
    
    if map_name == 'drop':
        csv_path = os.path.join(project_root, mask_paths['drop'])
        base_mask = create_mask_from_binary_csv(csv_path, img_size, device)
        varied_masks = apply_random_obstacle_variations_fix_seed(
            base_mask, batch_size, device, seed=42,
            scale_range=(0.9, 1.1), offset_range_pixels=3,
            min_obstacle_area_ratio=0.005, min_dist_between_obstacles=15
        )
        return varied_masks
    
    elif map_name == 'conveyor':
        csv_path = os.path.join(project_root, mask_paths['conveyor'])
        base_mask = create_mask_from_binary_csv(csv_path, img_size, device)
        varied_masks = apply_random_obstacle_variations_fix_seed(
            base_mask, batch_size, device, seed=42,
            scale_range=(0.9, 1.1), offset_range_pixels=3,
            min_obstacle_area_ratio=0.005, min_dist_between_obstacles=15
        )
        return varied_masks
    
    elif map_name == 'shelf':
        csv_path = os.path.join(project_root, mask_paths['shelf'])
        base_mask = create_mask_from_binary_csv(csv_path, img_size, device)
        
        cropped_mask = base_mask.clone()
        cropped_mask[0, 10:13, 23:36] = 0
        cropped_mask[0, 83:86, 23:36] = 0
        cropped_mask[0, 10:13, 60:73] = 0
        cropped_mask[0, 83:86, 60:73] = 0
        
        varied_masks = apply_shelf_obstacle_variations_fix_seed(
            base_obstacle_mask_tensor=cropped_mask,
            num_variations=batch_size,
            device=device,
            seed=42,
            scale_range=(0.9, 1.0),
            offset_range_pixels=3,
            min_obstacle_area_ratio=0.005,
            num_special_variations=0,
            special_vertical_offset=20
        )
        return varied_masks.squeeze(1)
    
    elif map_name == 'room':
        h_path = os.path.join(project_root, mask_paths['room_horizontal'])
        v_path = os.path.join(project_root, mask_paths['room_vertical'])
        
        h_mask = create_mask_from_binary_csv(h_path, img_size, device)
        v_mask = create_mask_from_binary_csv(v_path, img_size, device)
        
        varied_masks = apply_room_obstacle_variations_fix_seed(
            horizontal_mask_tensor=h_mask,
            vertical_mask_tensor=v_mask,
            num_variations=batch_size,
            device=device,
            seed=42,
            scale_range=(1.0, 1.1),
            offset_range_pixels=10,
            min_obstacle_area_ratio=0.005
        )
        return varied_masks.squeeze(1)
    
    elif map_name == 'ood':
        map_config = config.get('map_configs', {}).get('ood', {})
        if 'obstacle_generation' in map_config:
            func_name = map_config['obstacle_generation']['function']
            kwargs = map_config['obstacle_generation'].get('kwargs', {})
            
            try:
                from src.utils.utils import randgen_obstacle_mask
                return randgen_obstacle_mask(
                    batch_size, img_size, device=device, **kwargs
                )
            except ImportError:
                print(f"Warning: Could not import {func_name}, using empty obstacles")
                return torch.zeros(batch_size, img_size, img_size, device=device)
        else:
            print("Warning: No obstacle generation config for OOD, using empty obstacles")
            return torch.zeros(batch_size, img_size, img_size, device=device)
    
    else:
        raise ValueError(f"Unknown map name: {map_name}")


