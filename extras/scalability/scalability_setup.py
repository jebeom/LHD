import os
import yaml
from PIL import Image


def load_configs(project_root, scalability_config_path):
    base_config_path = os.path.join(project_root, "configs", "base_config.yaml")
    eval_config_path = os.path.join(project_root, "configs", "evaluation_config.yaml")
    
    with open(base_config_path, 'r') as f:
        base_config = yaml.safe_load(f)
    with open(eval_config_path, 'r') as f:
        eval_config = yaml.safe_load(f)
    with open(scalability_config_path, 'r') as f:
        scalability_config = yaml.safe_load(f)
    
    merged = {**base_config, **eval_config}
    
    if 'evaluation' in scalability_config:
        if 'evaluation' not in merged:
            merged['evaluation'] = {}
        
        for key, value in scalability_config['evaluation'].items():
            if isinstance(value, dict) and key in merged['evaluation']:
                merged['evaluation'][key] = {**merged['evaluation'][key], **value}
            else:
                merged['evaluation'][key] = value
    
    return merged, scalability_config


def prepare_scalability_goals(scalability_config, map_name, num_robots, project_root):
    goal_dist = scalability_config['scalability_configs'][map_name][num_robots]['goal_distribution']
    
    goal_images = []
    goal_type_prompts = []
    
    for item in goal_dist:
        img_path = os.path.join(project_root, item['image'])
        img = Image.open(img_path)
        
        if 'apple' in item['prompt'].lower():
            goal_images.append(img.copy())
            goal_images.append(img.copy())
            goal_type_prompts.append(item['prompt'])
            goal_type_prompts.append(item['prompt'])
        else:
            goal_images.append(img.copy())
            goal_type_prompts.append(item['prompt'])
    
    robot_prompts = []
    for item in goal_dist:
        for _ in range(item['count']):
            robot_prompts.append(item['prompt'])
    
    base_size = goal_images[0].size
    goal_images_resized = [img.resize(base_size, Image.LANCZOS) for img in goal_images]
    
    return goal_images_resized, goal_type_prompts, robot_prompts
