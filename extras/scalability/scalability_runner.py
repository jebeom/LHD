import time
import torch
from pathlib import Path
import json

from src.eval.eval_utils import (
    make_position_seed, set_global_seed,
    gen_agents, get_text_embeds, generate_multi_goals_and_background,
    overlay_goals_with_prompts_add_background, inference_combined, normalized_to_pixel
)
from src.utils.diffusion_utils import bilinear_interpolate_samples


def run_scalability_evaluation(
    map_name, num_goals, num_robots, obstacle_var_idx, position_var_idx,
    model, diffusion, obstacle_tensors, goal_images, goal_type_prompts, robot_prompts,
    bg_image, img_size, goal_bounds, device, tokenizer, text_encoder,
    eval_config, seed_base=None
):
    position_seed = make_position_seed(seed_base, obstacle_var_idx, position_var_idx)
    set_global_seed(position_seed)
    torch.set_grad_enabled(False)
    
    obstacle_tensor = obstacle_tensors.squeeze(1)[obstacle_var_idx].unsqueeze(0)
    
    multi_goals, background_with_obstacle = generate_multi_goals_and_background(
        map_name, num_goals, goal_type_prompts, bg_image, obstacle_tensor,
        None, goal_bounds, img_size, eval_config, device
    )
    
    goal_size = eval_config['goal_size']
    obs1, _, background_origin = overlay_goals_with_prompts_add_background(
        background_with_obstacle.copy(), img_size, goal_images, 
        multi_goals, goal_type_prompts, goal_size=goal_size
    )
    obs1 = obs1.to(device)
    
    agent_dist = eval_config['evaluation']['agent_initialization']['min_agent_distance']
    agent_clearance = eval_config['evaluation']['obstacle_clearance_pixels']
    agent_goal_dist = eval_config['evaluation']['agent_initialization']['min_distance_to_goals']
    
    x_T = gen_agents(
        goal_bounds, (num_robots, 1), img_size, dist=agent_dist,
        obstacles=obstacle_tensor, seed=position_seed, obstacle_clearance_pixels=agent_clearance,
        goals_to_avoid=multi_goals, min_goal_dist=agent_goal_dist
    ).to(device)
    
    B, N, D = x_T.shape
    frozen = torch.zeros((B, N), dtype=torch.bool, device=device)
    
    prompt_list = [get_text_embeds(p, tokenizer, text_encoder, device) for p in robot_prompts]
    
    start_time = time.time()
    
    x_final, frozen_final, trajectory = inference_combined(
        model, diffusion, obs1, prompt_list, x_T, obstacle_tensor,
        frozen, img_size, device, bilinear_interpolate_samples,
        eval_config, seed=position_seed + 1
    )
    
    planning_time = time.time() - start_time
    
    no_collision = (~frozen_final).all(dim=-1)
    n_collide = int(frozen_final.sum().item())
    
    x_final_np = x_final[0].cpu().numpy()
    goals_np = multi_goals[0].cpu().numpy()
    
    agent_pixels = normalized_to_pixel(x_final_np, img_size)
    goal_pixels = normalized_to_pixel(goals_np, img_size)
    
    goal_tolerance = eval_config['evaluation'].get('apple_tolerance_pixels', 8)
    
    goal_reached_mask = []
    for i in range(num_robots):
        robot_prompt = robot_prompts[i].lower()

        matching_goal_indices = []
        for j, gp in enumerate(goal_type_prompts):
            if gp.lower() == robot_prompt:
                matching_goal_indices.append(j)
        
        matched = False
        for goal_idx in matching_goal_indices:
            dx = int(agent_pixels[i, 0]) - int(goal_pixels[goal_idx, 0])
            dy = int(agent_pixels[i, 1]) - int(goal_pixels[goal_idx, 1])
            distance = (dx * dx + dy * dy) ** 0.5
            if distance <= goal_tolerance:
                matched = True
                break
        goal_reached_mask.append(matched)
    
    all_goals_reached = all(goal_reached_mask)
    n_not_reached = sum(1 for reached in goal_reached_mask if not reached)
    
    success = 1.0 if (no_collision.item() and all_goals_reached) else 0.0
    
    return {
        "num_robots": num_robots,
        "obstacle_var": obstacle_var_idx,
        "position_var": position_var_idx,
        "success": success,
        "n_collide": n_collide,
        "n_not_reached": n_not_reached,
        "planning_time": planning_time,
        "trajectory": trajectory,
        "background": background_origin[0],
        "has_collision": n_collide > 0,
        "all_goals_reached": all_goals_reached
    }


def save_scalability_results(results_dict, output_dir):
    """Save scalability evaluation results to JSON."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    summary = {}
    
    for num_robots, results in results_dict.items():
        success_rate = sum(r['success'] for r in results) / len(results)
        avg_planning_time = sum(r['planning_time'] for r in results) / len(results)
        
        summary[num_robots] = {
            "num_robots": num_robots,
            "total_runs": len(results),
            "success_rate": success_rate,
            "avg_planning_time": avg_planning_time
        }
        
        print(f"\n{'='*60}")
        print(f"SCALABILITY EVALUATION: {num_robots} ROBOTS")
        print(f"{'='*60}")
        print(f"Total Runs: {len(results)}")
        print(f"Success Rate: {success_rate:.2%}")
        print(f"Avg Planning Time: {avg_planning_time:.3f}s")
        
    metrics_file = output_dir / "scalability_metrics.json"
    with open(metrics_file, 'w') as f:
        json.dump(summary, f, indent=2)
    print(f"\nMetrics saved to: {metrics_file}")
    
    return summary
