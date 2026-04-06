import os
import torch
from tqdm import tqdm
from torch.utils.tensorboard import SummaryWriter

from src.utils.utils import draw_obstacles_pixel, gen_goals, overlay_goals
from src.train.train_utils import save_checkpoint, load_train_obstacle_masks

def prepare_batch_data(
    batch_size, 
    num_goals,
    sample_goal,
    goal_images_resized,
    preencoded_prompts,
    bg_image,
    img_size,
    goal_size,
    goal_bounds,
    obstacle_masks,
    map_config,
    device
):
    goal_dist = map_config.get('goal_generation', {}).get('min_distance', 0.1)
    clearance = map_config.get('goal_generation', {}).get('obstacle_clearance_pixels', 5)
    
    sel_idx = torch.multinomial(
        torch.ones(batch_size, num_goals, device=device),
        num_samples=sample_goal,
        replacement=False
    )
    flat_sel = sel_idx.reshape(-1)
    batch_ids = torch.arange(batch_size, device=device) \
        .unsqueeze(1).expand(-1, sample_goal).reshape(-1)
    
    multi_goals = gen_goals(
        goal_bounds,
        (num_goals, batch_size),
        img_size,
        dist=goal_dist,
        obstacles=obstacle_masks,
        device=device,
        obstacle_clearance_pixels=clearance
    )
    
    multi_goal = (
        torch.rand(batch_size, num_goals, 2, device=device, dtype=torch.float32) 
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
    
    return {
        'obs': obs,
        'goal': goal,
        'prompt': prompt,
        'obstacle_masks': obstacle_masks
    }


def train_step(
    model,
    diffusion,
    obs,
    goal,
    prompt,
    obstacle_masks,
    noise_steps,
    sample_num,
    optimizer,
    scaler,
    device
):
    with torch.no_grad():
        all_ut_steps = diffusion.compute_all_ut_steps(
            heat_sources=goal,
            obstacle_masks=obstacle_masks
        )
    
    optimizer.zero_grad(set_to_none=True)
    
    loss_vals = []
    tgt_norm_vals = []
    pred_norm_vals = []
    dot_vals = []
    cos_vals = []
    
    for step in range(1, noise_steps + 1):
        t = torch.full((obs.size(0),), step, dtype=torch.long, device=device)
        
        with torch.no_grad():
            ut = all_ut_steps[step - 1]
            x_t_pixel = diffusion.sample_from_heat(ut, sample_num)
            score = diffusion.score(ut, x_t_pixel)
            x_t = diffusion.convert_space(x_t_pixel, 'norm')
        
        with torch.amp.autocast('cuda', dtype=torch.float32):
            pred_score, _ = model(obs, t, prompt, x_t)
        
        tgt = score * diffusion.std[step - 1]
        loss = (pred_score - tgt).pow(2).sum(-1).mean()
        
        scaler.scale(loss).backward(retain_graph=False)
        
        with torch.no_grad():
            loss_vals.append(loss.item())
            
            cosine = torch.nn.functional.cosine_similarity(
                pred_score.detach(), 
                tgt.detach(), 
                dim=-1
            ).mean().item()
            
            tgt_n = tgt.detach().norm(dim=-1).mean().item()
            pred_n = pred_score.detach().norm(dim=-1).mean().item()
            dot = (pred_score.detach() * tgt.detach()).sum(-1).mean().item()
            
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


def run_training(args, resources, start_iter=0):
    config = resources['config']
    device = resources['device']
    model = resources['model']
    diffusion = resources['diffusion']
    tokenizer = resources['tokenizer']
    text_encoder = resources['text_encoder']
    goal_images_resized = resources['goal_images_resized']
    goal_prompts = resources['goal_prompts']
    bg_image = resources['bg_image']
    img_size = resources['img_size']
    goal_bounds = resources['goal_bounds']
    project_root = resources['project_root']
    
    train_config = config.get('training', {})
    
    iterations = train_config.get('iterations', 40000)
    batch_size = train_config.get('batch_size', 48)
    learning_rate = train_config.get('learning_rate', 0.0001)
    sample_num = train_config.get('sample_num', 3)
    sample_goal = train_config.get('sample_goal', 1)
    save_interval = train_config.get('save_interval', 1000)
    goal_size = config.get('goal_size', 16)
    
    noise_steps = config['diffusion']['noise_steps']
    
    optimizer = torch.optim.Adam(params=model.parameters(), lr=learning_rate)
    scaler = torch.amp.GradScaler('cuda')
    
    writer = None
    tb_config = config.get('tensorboard', {})
    if tb_config.get('enabled', True):
        log_dir = os.path.join(
            tb_config.get('log_dir', './runs/multi_robot'),
            f'{args.map}_{args.num_goals}goal'
        )
        writer = SummaryWriter(log_dir)
        print(f"TensorBoard logging to: {log_dir}")
    
    map_configs = config.get('map_configs', {})
    map_config = map_configs.get(args.map, map_configs.get('default', {}))
    
    with torch.no_grad():
        tokens = tokenizer(
            goal_prompts,
            padding="max_length",
            max_length=10,
            return_tensors="pt"
        ).to(device)
        outputs = text_encoder(**tokens)
        preencoded_prompts = outputs.last_hidden_state
    
    pregenerated_obstacles = None
    if args.map != 'ood':
        print(f"Pre-generating obstacle masks for {args.map}...")
        num_batches = batch_size * sample_goal
        pregenerated_obstacles = load_train_obstacle_masks(
            args.map, 
            num_batches, 
            img_size, 
            device, 
            config,
            project_root
        )
    
    print(f"\nStarting training:")
    print(f"  Map: {args.map}")
    print(f"  Goals: {args.num_goals}")
    print(f"  Iterations: {start_iter} → {iterations}")
    print(f"  Batch size: {batch_size}")
    print(f"  Learning rate: {learning_rate}")

    for iteration in tqdm(
        range(start_iter, iterations),
        initial=start_iter,
        total=iterations,
        desc="Training"
    ):
        if pregenerated_obstacles is not None:
            obstacle_masks = pregenerated_obstacles
        else:
            num_batches = batch_size * sample_goal
            obstacle_masks = load_train_obstacle_masks(
                args.map, 
                num_batches, 
                img_size, 
                device, 
                config,
                project_root
            )
        
        batch_data = prepare_batch_data(
            batch_size=batch_size,
            num_goals=args.num_goals,
            sample_goal=sample_goal,
            goal_images_resized=goal_images_resized,
            preencoded_prompts=preencoded_prompts,
            bg_image=bg_image,
            img_size=img_size,
            goal_size=goal_size,
            goal_bounds=goal_bounds,
            obstacle_masks=obstacle_masks,
            map_config=map_config,
            device=device
        )
        
        metrics = train_step(
            model=model,
            diffusion=diffusion,
            obs=batch_data['obs'],
            goal=batch_data['goal'],
            prompt=batch_data['prompt'],
            obstacle_masks=batch_data['obstacle_masks'],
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
    
    print("\n✓ Training completed!")

