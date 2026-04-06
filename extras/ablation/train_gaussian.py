import os
import sys
import yaml
import math
import torch
import torch.nn.functional as F
from tqdm import tqdm
from torch.utils.tensorboard import SummaryWriter

current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(os.path.dirname(current_dir))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from src.train.train_setup import prepare_model, prepare_goal_resources, prepare_background, load_configs
from src.train.train_utils import save_checkpoint, load_train_obstacle_masks
from src.utils.utils import draw_obstacles_pixel, gen_goals, overlay_goals
from transformers import CLIPTokenizer, CLIPTextModel


def train_step_gaussian(
    model,
    obs,
    goal,
    prompt,
    noise_steps,
    noise_variance,
    optimizer,
    scaler,
    device
):
    batch_size = obs.size(0)
    noise_std = math.sqrt(noise_variance)
    
    optimizer.zero_grad(set_to_none=True)
    
    loss_vals = []
    tgt_norm_vals = []
    pred_norm_vals = []
    dot_vals = []
    cos_vals = []
    
    x0 = goal.repeat_interleave(2, dim=1)  
    
    for step in range(1, noise_steps + 1):
        t = torch.full((batch_size,), step, dtype=torch.long, device=device)
        
        noise = torch.randn(batch_size, 2, 2, device=device, dtype=torch.float32) * noise_std
        x = torch.clamp(x0 + noise, -1.0, 1.0)
        
        target_score_normalized = (x0 - x) 
        
        with torch.amp.autocast('cuda', dtype=torch.float16):
            pred_score, _ = model(obs, t, prompt, x)
        
        loss = (pred_score - target_score_normalized).pow(2).sum(dim=(-1, -2)).mean()
        
        scaler.scale(loss).backward()
        
        with torch.no_grad():
            loss_vals.append(loss.item())
            
            tgt_detached = target_score_normalized.detach()
            pred_detached = pred_score.detach()
            
            tgt_n = tgt_detached.norm(dim=(-1, -2)).mean().item()
            pred_n = pred_detached.norm(dim=(-1, -2)).mean().item()
            
            dot = (pred_detached * tgt_detached).sum(dim=(-1, -2)).mean().item()
            
            cosine = F.cosine_similarity(
                pred_detached.flatten(start_dim=1),
                tgt_detached.flatten(start_dim=1),
                dim=-1
            ).mean().item()
            
            tgt_norm_vals.append(tgt_n)
            pred_norm_vals.append(pred_n)
            dot_vals.append(dot)
            cos_vals.append(cosine)

    
    scaler.step(optimizer)
    scaler.update()
    
    return {
        'loss': sum(loss_vals) / len(loss_vals),
        'target_norm': sum(tgt_norm_vals) / len(tgt_norm_vals),
        'pred_norm': sum(pred_norm_vals) / len(pred_norm_vals),
        'dot_product': sum(dot_vals) / len(dot_vals),
        'cosine_similarity': sum(cos_vals) / len(cos_vals),
    }


def run_gaussian_training(project_root):
    base_config_path = os.path.join(project_root, 'configs/base_config.yaml')
    train_config_path = os.path.join(project_root, 'configs/train_config.yaml')
    gaussian_config_path = os.path.join(current_dir, 'gaussian_config.yaml')
    
    config = load_configs(base_config_path, train_config_path)
    
    with open(gaussian_config_path, 'r') as f:
        gaussian_config = yaml.safe_load(f)
    
    config['gaussian_ablation'] = gaussian_config['gaussian_ablation']
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    goal_resources = prepare_goal_resources(config, num_goals=6, project_root=project_root)
    goal_images_resized = goal_resources['goal_images_resized']
    goal_prompts = goal_resources['goal_prompts']

    bg_image = prepare_background(config, project_root)
    
    model_resources = prepare_model(config, device)
    model = model_resources['model']
    
    tokenizer = CLIPTokenizer.from_pretrained("openai/clip-vit-base-patch32")
    text_encoder = CLIPTextModel.from_pretrained("openai/clip-vit-base-patch32").to(device).eval()

    train_config = config.get('training', {})
    iterations = train_config.get('iterations', 40000)
    batch_size = train_config.get('batch_size', 48)
    learning_rate = train_config.get('learning_rate', 0.0001)
    sample_goal = train_config.get('sample_goal', 1)
    save_interval = train_config.get('save_interval', 1000)
    
    img_size = config['image_size']
    goal_size = config.get('goal_size', 16)
    goal_bounds = config['goal_bounds']
    noise_steps = config['diffusion']['noise_steps']
    
    goal_dist = gaussian_config['goal_generation']['min_distance']
    clearance = gaussian_config['goal_generation']['obstacle_clearance_pixels']
    gauss_config = config['gaussian_ablation']
    noise_variance = gauss_config['noise']['variance']
    
    optimizer = torch.optim.Adam(params=model.parameters(), lr=learning_rate)
    scaler = torch.amp.GradScaler('cuda')
    
    log_dir = './runs/extras/ablation/gaussian_6goal'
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
    
    print(f"\nStarting Gaussian noise training (Ablation):")
    print(f"  Iterations: 0 → {iterations}")
    print(f"  Batch size: {batch_size}")
    print(f"  Training method: Pure Gaussian noise")
    
    for iteration in tqdm(
        range(0, iterations),
        initial=0,
        total=iterations,
        desc="Training"
    ):
        num_batches = batch_size * sample_goal

        obstacle_masks = load_train_obstacle_masks(
            "drop", 
            num_batches, 
            img_size, 
            device, 
            config,
            project_root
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

        metrics = train_step_gaussian(
            model=model,
            obs=obs,
            goal=goal,
            prompt=prompt,
            noise_steps=noise_steps,
            noise_variance=noise_variance,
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
    
    print("\n✓ Gaussian noise training completed!")


if __name__ == "__main__":
    print("=" * 70)
    print("Ablation Study: Gaussian Noise Training")
    print("=" * 70)
    
    run_gaussian_training(project_root)
