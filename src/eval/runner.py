import time
import torch

from src.eval.eval_utils import *
from src.utils.diffusion_utils import bilinear_interpolate_samples

def run_evaluation(
    map_name, num_goals, obstacle_var_idx, position_var_idx,
    model, diffusion, obstacle_tensors, goal_images, goal_prompts,
    bg_image, img_size, goal_bounds, device, tokenizer, text_encoder, 
    obstacle_ood, eval_config, seed_base=None, use_gaussian=False, step_size=0.025,
    use_inter_robot_collision=True
):
    position_seed = make_position_seed(seed_base, obstacle_var_idx, position_var_idx)
    set_global_seed(position_seed)
    torch.set_grad_enabled(False)

    obstacle_tensor = obstacle_tensors.squeeze(1)[obstacle_var_idx].unsqueeze(0) 

    multi_goals, background_with_obstacle = generate_multi_goals_and_background(
        map_name, num_goals, goal_prompts, bg_image, obstacle_tensor,
        obstacle_ood, goal_bounds, img_size, eval_config, device
    )
    
    goal_size = eval_config['goal_size']  
    obs1, _, background_origin = overlay_goals_with_prompts_add_background(
        background_with_obstacle.copy(), img_size, goal_images, multi_goals, goal_prompts, goal_size=goal_size
    )
    obs1 = obs1.to(device)

    agent_dist = eval_config['evaluation']['agent_initialization']['min_agent_distance']
    agent_clearance = eval_config['evaluation']['obstacle_clearance_pixels']
    agent_goal_dist = eval_config['evaluation']['agent_initialization']['min_distance_to_goals']
    x_T = gen_agents(
        goal_bounds, (num_goals, 1), img_size, dist=agent_dist,
        obstacles=obstacle_tensor, seed=position_seed, obstacle_clearance_pixels=agent_clearance, 
        goals_to_avoid=multi_goals, min_goal_dist=agent_goal_dist
    ).to(device)
    
    B, N, D = x_T.shape
    frozen = torch.zeros((B, N), dtype=torch.bool, device=device)
    
    prompt_list = [get_text_embeds(p, tokenizer, text_encoder, device) for p in goal_prompts]
    
    start_time = time.time()
    
    x_final, frozen_final, trajectory = inference_combined(
        model, diffusion, obs1, prompt_list, x_T, obstacle_tensor,
        frozen, img_size, device, bilinear_interpolate_samples,
        eval_config, seed=position_seed + 1, use_gaussian=use_gaussian, step_size=step_size,
        use_inter_robot_collision=use_inter_robot_collision
    )
    
    planning_time = time.time() - start_time

    final_trajectories = torch.stack(trajectory).permute(1, 2, 0, 3)  
    
    REAL_WORLD_METERS = 18.0
    
    path_lengths = compute_path_length_from_pos(final_trajectories, real_world_meters=REAL_WORLD_METERS)  
    avg_path_length = path_lengths.mean().item()
    
    resampled_trajectories = resample_trajectory_constant_velocity(final_trajectories, num_samples=64)
    
    smoothness = compute_trajectory_smoothness(resampled_trajectories, real_world_meters=REAL_WORLD_METERS)
    avg_smoothness = smoothness.mean().item()
    
    energy_consumption = compute_energy_consumption(resampled_trajectories, real_world_meters=REAL_WORLD_METERS)
    avg_energy = energy_consumption.mean().item()
    
    robot_diameter = eval_config['evaluation']['robot_diameter']
    robot_radius = robot_diameter / 2.0
    min_dist_to_obs, min_dist_to_robots = compute_safety_margins(
        final_trajectories, obstacle_tensor, robot_radius=robot_radius, img_size=img_size, 
        real_world_meters=REAL_WORLD_METERS
    )
    
    no_collision = (~frozen_final).all(dim=-1)
    n_collide = int(frozen_final.sum().item())
    
    x_final_np = x_final[0].cpu().numpy()  
    goals_np = multi_goals[0].cpu().numpy() 

    goal_reached_mask = []
    general_goal_tolerance = eval_config['evaluation']['general_goal_tolerance_pixels']
    apple_tolerance_pixels = eval_config['evaluation']['apple_tolerance_pixels']

    agent_pixels = normalized_to_pixel(x_final_np, img_size)
    goal_pixels = normalized_to_pixel(goals_np, img_size)

    apple_indices = [i for i, p in enumerate(goal_prompts) if "apple" in p.lower()]

    apple_match_indices = apple_indices.copy()
    if map_name == "ood":
        try:
            fixed_pos = eval_config['ood'].get('apple_fixed_position', None)
            position_tolerance = eval_config['evaluation']['position_comparison_tolerance']
            if fixed_pos is not None:
                for ai in apple_indices:
                    gx, gy = goals_np[ai][0], goals_np[ai][1]
                    if abs(float(gx) - float(fixed_pos[0])) < position_tolerance and abs(float(gy) - float(fixed_pos[1])) < position_tolerance:
                        if ai in apple_match_indices:
                            apple_match_indices.remove(ai)
                        break
        except Exception:
            pass

    apple_goal_pixels = [goal_pixels[idx] for idx in apple_match_indices]

    for i in range(num_goals):
        goal_prompt = goal_prompts[i].lower()
        if "apple" in goal_prompt:
            if len(apple_goal_pixels) == 0:
                goal_reached_mask.append(False)
                continue

            apx, apy = int(agent_pixels[i, 0]), int(agent_pixels[i, 1])
            matched = False
            for gp in apple_goal_pixels:
                gpx, gpy = int(gp[0]), int(gp[1])
                dx = apx - gpx
                dy = apy - gpy
                if (dx*dx + dy*dy) ** 0.5 <= apple_tolerance_pixels:
                    matched = True
                    break
            goal_reached_mask.append(matched)
            continue

        dx = int(agent_pixels[i, 0]) - int(goal_pixels[i, 0])
        dy = int(agent_pixels[i, 1]) - int(goal_pixels[i, 1])
        distance = (dx * dx + dy * dy) ** 0.5
        goal_reached_mask.append(distance <= general_goal_tolerance)
    
    all_goals_reached = all(goal_reached_mask)
    
    success = 1.0 if (no_collision.item() and all_goals_reached) else 0.0
    n_not_reached = sum(1 for reached in goal_reached_mask if not reached)
    
    return {
        "map": map_name,
        "num_goals": num_goals,
        "obstacle_var": obstacle_var_idx,
        "position_var": position_var_idx,
        "success": success,
        "n_collide": n_collide,
        "n_not_reached": n_not_reached,
        "planning_time": planning_time,
        "path_length": avg_path_length,
        "energy_consumption": avg_energy,
        "smoothness": avg_smoothness,
        "min_dist_to_obstacles": min_dist_to_obs,
        "min_dist_to_robots": min_dist_to_robots,
        "trajectory": trajectory,
        "background": background_origin[0],
        "has_collision": n_collide > 0,
        "all_goals_reached": all_goals_reached
    }
