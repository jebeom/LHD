import os
import sys
import yaml
import torch
from tqdm import tqdm
from torch.utils.tensorboard import SummaryWriter

current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(os.path.dirname(current_dir))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from src.train.train_setup import prepare_model, prepare_goal_resources, prepare_background
from src.train.train_utils import save_checkpoint
from src.train.runner import train_step  
from src.utils.utils import draw_obstacles_pixel, gen_goals, overlay_goals
from visual_shift_utils import apply_visual_augmentation, randgen_obstacle_mask
from transformers import CLIPTokenizer, CLIPTextModel

def load_config(project_root):
    base_config_path = os.path.join(project_root, 'configs/base_config.yaml')
    train_config_path = os.path.join(project_root, 'configs/train_config.yaml')
    visual_shift_config_path = os.path.join(current_dir, 'visual_shift_config.yaml')
    
    with open(base_config_path, 'r') as f:
        base_config = yaml.safe_load(f)
    
    with open(train_config_path, 'r') as f:
        train_config = yaml.safe_load(f)
    
    with open(visual_shift_config_path, 'r') as f:
        visual_shift_config = yaml.safe_load(f)
    
    config = {**base_config, **train_config}
    config['visual_shift'] = visual_shift_config
    return config


def run_visual_shift_training(project_root):
    config = load_config(project_root)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    goal_resources = prepare_goal_resources(config, num_goals=6, project_root=project_root)
    goal_images_resized = goal_resources['goal_images_resized']
    goal_prompts = goal_resources['goal_prompts']

    bg_image = prepare_background(config, project_root)
    
    model_resources = prepare_model(config, device)
    model = model_resources['model']
    diffusion = model_resources['diffusion']
    
    tokenizer = CLIPTokenizer.from_pretrained("openai/clip-vit-base-patch32")
    text_encoder = CLIPTextModel.from_pretrained("openai/clip-vit-base-patch32").to(device).eval()

    train_config = config.get('training', {})
    iterations = train_config.get('iterations', 40000)
    batch_size = train_config.get('batch_size', 48)
    learning_rate = train_config.get('learning_rate', 0.0001)
    sample_num = train_config.get('sample_num', 3)
    sample_goal = train_config.get('sample_goal', 1)
    save_interval = train_config.get('save_interval', 1000)
    
    img_size = config['image_size']
    goal_size = config.get('goal_size', 16)
    goal_bounds = config['goal_bounds']
    noise_steps = config['diffusion']['noise_steps']
    
    optimizer = torch.optim.Adam(params=model.parameters(), lr=learning_rate)
    scaler = torch.amp.GradScaler('cuda')
    
    vs_config = config['visual_shift']
    goal_dist = vs_config['goal_generation']['min_distance']
    clearance = vs_config['goal_generation']['obstacle_clearance_pixels']
    
    log_dir = './runs/extras/visual_shift/6goal'
    writer = SummaryWriter(log_dir)
    print(f"TensorBoard logging to: {log_dir}")
    
    with torch.no_grad():
        tokens = tokenizer(
            goal_prompts,
            padding="max_length",
            max_length=10,
            return_tensors="pt"
        ).to(device)
        outputs = text_encoder(**tokens)
        preencoded_prompts = outputs.last_hidden_state
    
    print(f"\nStarting visual shift training:")
    print(f"  Iterations: 0 → {iterations}")
    print(f"  Batch size: {batch_size}")
    print(f"  Visual augmentation: enabled")
    
    for iteration in tqdm(
        range(0, iterations),
        initial=0,
        total=iterations,
        desc="Training"
    ):
        num_batches = batch_size * sample_goal
        
        obstacle_masks = randgen_obstacle_mask(
            num_batches, 
            img_size, 
            device=device
        )
        
        sel_idx = torch.multinomial(
            torch.ones(batch_size, 6, device=device),
            num_samples=sample_goal,
            replacement=False
        )
        flat_sel = sel_idx.reshape(-1)
        batch_ids = torch.arange(batch_size, device=device) \
            .unsqueeze(1).expand(-1, sample_goal).reshape(-1)
        
        multi_goals = gen_goals(
            goal_bounds,
            (6, batch_size),
            img_size,
            dist=goal_dist,
            obstacles=obstacle_masks,
            device=device,
            obstacle_clearance_pixels=clearance
        )
        
        multi_goal = (
            torch.rand(batch_size, 6, 2, device=device, dtype=torch.float32) 
            * 0.2 - 0.1
        ) * 0.05 + multi_goals
        
        background = draw_obstacles_pixel(bg_image, obstacle_masks)
        
        background = [
            apply_visual_augmentation(bg)
            for bg in background
        ]
        
        obs_all = overlay_goals(
            background,
            img_size,
            goal_images_resized,
            multi_goal,
            goal_size=goal_size
        )
        
        obs = obs_all[batch_ids]

        goal = multi_goal[batch_ids, flat_sel].unsqueeze(1)
        prompt = preencoded_prompts[flat_sel]

        metrics = train_step(
            model=model,
            diffusion=diffusion,
            obs=obs,
            goal=goal,
            prompt=prompt,
            obstacle_masks=obstacle_masks,
            noise_steps=noise_steps,
            sample_num=sample_num,
            optimizer=optimizer,
            scaler=scaler,
            device=device
        )
        
        if writer is not None:
            writer.add_scalar("Loss/train", metrics['loss'], iteration)
            writer.add_scalar("Norm/target_score", metrics['target_norm'], iteration)
            writer.add_scalar("Norm/pred_score", metrics['pred_norm'], iteration)
            writer.add_scalar("Similarity/dot_product", metrics['dot_product'], iteration)
            writer.add_scalar("Similarity/cosine_similarity", metrics['cosine_similarity'], iteration)
        
        if iteration > 0 and (iteration % save_interval == 0 or iteration == iterations - 1):
            save_dir = writer.log_dir if writer else './checkpoints'
            os.makedirs(save_dir, exist_ok=True)
            save_path = os.path.join(save_dir, f'model_params_{iteration}.pt')
            save_checkpoint(model, optimizer, scaler, iteration, save_path)
    
    if writer is not None:
        writer.close()
    
    print("\n✓ Visual shift training completed!")

if __name__ == "__main__":
    print("=" * 70)
    print("Visual Shift Training")
    print("=" * 70)
    
    run_visual_shift_training(project_root)

