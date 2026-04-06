import numpy as np
import imageio
from PIL import ImageDraw

def get_prompt_based_colors(robot_prompts):
    color_palette = [
        "red", "green", "blue", "orange", "purple", 
        "cyan", "magenta", "yellow", "brown", "pink",
        "lime", "navy", "teal", "maroon", "olive"
    ]
    
    unique_prompts = []
    prompt_to_color = {}
    
    for prompt in robot_prompts:
        if prompt not in prompt_to_color:
            color_idx = len(unique_prompts) % len(color_palette)
            prompt_to_color[prompt] = color_palette[color_idx]
            unique_prompts.append(prompt)
    
    robot_colors = [prompt_to_color[prompt] for prompt in robot_prompts]
    
    return robot_colors


def visualize_trajectories_by_prompt(
    trajectories, 
    robot_prompts,
    background_img, 
    output_path,
    line_width=3,
    start_dot_size=14,
    end_dot_size=14
):
    agent_colors = get_prompt_based_colors(robot_prompts)
    
    mapp = background_img.copy()
    draw = ImageDraw.Draw(mapp)
    
    B, N, T, _ = trajectories.shape
    img_height, img_width = mapp.size

    agent_trajectories = trajectories[0].cpu().numpy()

    for i in range(N):
        color = agent_colors[i]
        
        path_points = agent_trajectories[i]
        h_coords = (path_points[:, 0] + 1) / 2 * img_height
        w_coords = (path_points[:, 1] + 1) / 2 * img_width
        pixel_path = list(zip(w_coords, h_coords))
        
        if len(pixel_path) > 1:
            draw.line(pixel_path, fill=color, width=line_width)
        
        start_x, start_y = pixel_path[0]
        end_x, end_y = pixel_path[-1]
        
        draw.ellipse(
            [(start_x - start_dot_size/2, start_y - start_dot_size/2),
             (start_x + start_dot_size/2, start_y + start_dot_size/2)],
            fill="white", outline=color, width=2
        )
        
        draw.ellipse(
            [(end_x - end_dot_size/2, end_y - end_dot_size/2),
             (end_x + end_dot_size/2, end_y + end_dot_size/2)],
            fill=color, outline="black", width=2
        )
        
    mapp.save(output_path)



def save_trajectory_visualization(
    final_trajectories, robot_prompts, background, viz_path, viz_config
):
    visualize_trajectories_by_prompt(
        trajectories=final_trajectories,
        robot_prompts=robot_prompts,
        background_img=background,
        output_path=str(viz_path),
        line_width=viz_config.get('line_width', 3),
        start_dot_size=viz_config.get('start_dot_size', 14),
        end_dot_size=viz_config.get('end_dot_size', 14)
    )


def create_trajectory_video(
    trajectory, robot_prompts, background, video_path, viz_config
):
    robot_colors = get_prompt_based_colors(robot_prompts)
    
    frames = []
    for x in trajectory:
        frame_img = background.copy()
        draw = ImageDraw.Draw(frame_img)
        img_width, img_height = frame_img.size
        
        if x.dim() == 3:
            points = x[0].cpu().numpy()
        else:
            points = x.cpu().numpy()
        
        h_coords = (points[:, 0] + 1) / 2 * (img_height - 1)
        w_coords = (points[:, 1] + 1) / 2 * (img_width - 1)
        
        dot_size = viz_config.get('video_dot_size', 12)
        
        for i in range(points.shape[0]):
            xc, yc = w_coords[i], h_coords[i]
            color = robot_colors[i]
            
            bbox = [
                (xc - dot_size / 2, yc - dot_size / 2),
                (xc + dot_size / 2, yc + dot_size / 2)
            ]
            draw.ellipse(bbox, fill=color)
        
        frames.append(np.array(frame_img))
    
    slow_frames = []
    repeat_frames = viz_config.get('video_repeat_frames', 3)
    for f in frames:
        slow_frames.extend([f] * repeat_frames)
    
    imageio.mimsave(
        str(video_path), slow_frames, 
        fps=viz_config.get('video_fps', 50), 
        codec='libx264', quality=8
    )
