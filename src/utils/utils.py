import os
import glob
import einops
import matplotlib.pyplot as plt
import cv2
import numpy as np
import torch
from torchvision import transforms
from PIL import Image, ImageDraw
import requests
from typing import Optional, Union
import random
from io import BytesIO
from tqdm import tqdm
import yaml
import math 
import random

def get_target_orientation(prompts, goals, device='cuda'):
    """
    goals: (B, 1, 2) 텐서, (y, x) 순서
    """
    batch_size = len(prompts)
    orient_rad = torch.full((batch_size, 1), float('nan'), device=device)
    
    y_coords = goals[:, 0, 0]
    x_coords = goals[:, 0, 1]

    for i, p_text in enumerate(prompts):
        p_lower = p_text.lower()
        
        if "apple" in p_lower or "사과" in p_lower:
            if x_coords[i] < 0:
                 orient_rad[i] = 0 # 0도
            else:
                 orient_rad[i] = np.pi # 180도
        elif "banana" in p_lower or "바나나" in p_lower:
            if y_coords[i] < 0:
                orient_rad[i] = np.pi / 2 # 90도
            else:
                orient_rad[i] = 3 * np.pi / 2 # 270도
        elif "clock" in p_lower or "시계" in p_lower:
            orient_rad[i] = np.pi / 4 # 45도
        else:
            raise ValueError(f"Unknown prompt keyword in '{p_text}'. Cannot assign orientation.")
            
    if torch.isnan(orient_rad).any():
        raise ValueError("Some orientations were not assigned.")
            
    orientation_0 = torch.cat([torch.cos(orient_rad), torch.sin(orient_rad)], dim=-1)
    return orientation_0.unsqueeze(1)

def log_num_check(path):
    log_num = 0
    file_type = path.split('.')[-1]
    while True:
        new_path = path[:-3] + '_' + str(log_num) + '.' + file_type
        check = os.path.exists(new_path)
        if check:
            log_num += 1
        else:
            return new_path
    
def visualize(obs):
    obs = einops.rearrange(obs, 'c h w -> h w c')
    plt.imshow(obs)
    plt.show()
    raise

def save_obs(obs):
    if obs.shape[0] == 3:
        obs = einops.rearrange(obs, 'c h w -> h w c')
    if obs.shape[0] != 500:
        cv2.resize(obs, (500,500),interpolation=cv2.INTER_NEAREST)
    img_path = './logs/imgs/img'
    img = log_num_check(img_path)
    
    plt.imsave(img, obs)
    
def clear_imgs(path):
    if not os.path.exists(path):
        print("No images in the directory")
    else:
        for file in glob.glob(os.path.join(path, "*.jpg")):
            os.remove(file)
        print("Images deleted successfully.")
        
def random_rgb(goal, num):
    rand_rgbs = []
    while True:
        rand_rgb = np.random.randint(0, 256, size=(3,)).tolist()
        if rand_rgb != goal:
            rand_rgbs = rand_rgbs.append(rand_rgb)
        else:
            continue
        
        if len(rand_rgbs) == num:
            return rand_rgbs
        
def get_distance(a, b):
    return torch.sqrt((a[0] - b[0])**2 + (a[1] - b[1])**2)

def draw_obstacles_pil(img, pos):
    assert len(pos[0]) == 4
    
    draw = ImageDraw.Draw(img)
    
    for p in pos:
        top_left = (p[0], p[1])
        bottom_right = (p[2], p[3])

        draw.rectangle([top_left, bottom_right], fill='black')
    return [img]

def draw_obs(bg_img, mask):
    assert isinstance(bg_img, Image.Image)
    img = bg_img.copy()
    draw = ImageDraw.Draw(img)
    
    bg_width, bg_height = img.size 
    mask_height, mask_width = mask.shape

    x_scale = bg_width / mask_width
    y_scale = bg_height / mask_height

    for y in range(mask_height):
        for x in range(mask_width):
            if mask[y, x]: 
                scaled_x = round(x * x_scale)
                scaled_y = round(y * y_scale)
                draw.rectangle([(scaled_x, scaled_y), 
                                (scaled_x + round(x_scale), scaled_y + round(y_scale))], fill='black')
                
    return img

def draw_obstacles_pixel(bg, obstacle_masks):
    batch_size, _, _ = obstacle_masks.shape
    batched_images = []
    for i in range(batch_size):
        background = bg.copy()
        batched_images.append(draw_obs(background, obstacle_masks[i]))
    return batched_images      

def convert_to_obstacle_masks(batch_size, bg_size, img_size, pos):
    masks = torch.zeros((batch_size, img_size, img_size), dtype=torch.bool, device='cuda')
    
    for p in pos:
        masks[:, int(p[1]*img_size/bg_size[1]):int(p[3]*img_size/bg_size[1]), \
              int(p[0]*img_size/bg_size[0]):int(p[2]*img_size/bg_size[0])] = 1
    return masks


def convert_to_obstacle_masks_from_pixels(noise_steps: int, background_size: tuple, grid_size: int, obstacles_pixels: list) -> torch.Tensor:
    """
    픽셀 좌표로 정의된 장애물 정보를 바탕으로 마스크 텐서를 생성합니다.

    Args:
        noise_steps (int): 생성할 마스크의 개수
        background_size (tuple): 원본 배경 이미지 크기 (width, height)
        grid_size (int): 마스크의 해상도 (e.g., 96)
        obstacles_pixels (list): 픽셀 좌표 리스트. [[x_start, y_start, x_end, y_end], ...]
    """
    masks = torch.zeros((noise_steps, grid_size, grid_size), dtype=torch.float32)
    bg_w, bg_h = background_size

    for obs_pixels in obstacles_pixels:
        # 💡 [x_start, y_start, x_end, y_end] 순서로 변수를 할당합니다.
        x_start_pix, y_start_pix, x_end_pix, y_end_pix = obs_pixels

        # 픽셀 좌표를 grid_size에 맞게 스케일링하여 그리드 인덱스로 변환
        col_start = int(x_start_pix * (grid_size / bg_w))
        col_end = int(x_end_pix * (grid_size / bg_w))
        row_start = int(y_start_pix * (grid_size / bg_h))
        row_end = int(y_end_pix * (grid_size / bg_h))
        
        # 후략... (이하 로직은 동일)
        col_start = max(0, col_start)
        col_end = min(grid_size, col_end)
        row_start = max(0, row_start)
        row_end = min(grid_size, row_end)

        if row_start < row_end and col_start < col_end:
            masks[:, row_start:row_end, col_start:col_end] = 1.0

    return masks




def is_valid_obstacles(mask, x_start, x_size, y_start, y_size, min_distance):
    x_end, y_end = x_start + x_size, y_start + y_size
    
    x_safe_start = max(0, x_start - min_distance)
    y_safe_start = max(0, y_start - min_distance)
    x_safe_end = min(mask.shape[0], x_end + min_distance)
    y_safe_end = min(mask.shape[1], y_end + min_distance)
    
    if torch.sum(mask[x_safe_start:x_safe_end, y_safe_start:y_safe_end]) > 0:
        return False
    return True

def randgen_obstacle_masks(batch_size, image_size, seed:Optional[int]=None, device='cuda'):
    if seed is not None:
        torch.manual_seed(seed)
        random.seed(seed)
    
    # total_obstacle_area = int(image_size**2 * 0.4) # 4800 when 128
    # max_length = int(image_size*3/5) # 80 when 128 32
    # min_length = int(image_size/4) # 30 when 128 16
    # min_distance = int(image_size/5) # 30

    total_obstacle_area = int(image_size**2 * 0.3) # 2700 when 96
    max_length = int(image_size*3/6) # 48 
    min_length = int(image_size/5) # 19
    min_distance = int(image_size/15) # 6
    max_attempts = 30

    masks = torch.zeros(batch_size, image_size, image_size, dtype=torch.bool, device=device)

    for i in range(batch_size):
        num_obstacles = torch.randint(1, 6, (1,)).item()
        areas = torch.tensor(total_obstacle_area // num_obstacles, device=device).repeat(num_obstacles)

        for area in areas:
            attempts = 0
            while attempts < max_attempts:
                possible_x_sizes = [x for x in range(min_length, max_length + 1) if min_length <= (area // x) <= max_length]
                if not possible_x_sizes:
                    area = (area * 0.8).long()
                    attempts += 1
                    continue

                x_size = random.choice(possible_x_sizes)
                y_size = area // x_size

                x_start = torch.randint(0, image_size - x_size + 1, (1,)).item()
                y_start = torch.randint(0, image_size - y_size + 1, (1,)).item()

                if is_valid_obstacles(masks[i], x_start, x_size, y_start, y_size, min_distance):
                    masks[i, x_start:x_start + x_size, y_start:y_start + y_size] = 1
                    break
                attempts += 1
    return masks

def randgen_obstacle_masks_for_sim(batch_size, image_size, seed:Optional[int]=None, device='cuda'):
    if seed is not None:
        torch.manual_seed(seed)
        random.seed(seed)
    
    # total_obstacle_area = int(image_size**2 * 0.4) # 4800 when 128
    # max_length = int(image_size*3/5) # 80 when 128 32
    # min_length = int(image_size/4) # 30 when 128 16
    # min_distance = int(image_size/5) # 30

    min_area_ratio = 0.07
    max_area_ratio = 0.2
    random_ratio = random.uniform(min_area_ratio, max_area_ratio)
    
    total_obstacle_area = int(image_size**2 * random_ratio) 
    max_length = int(image_size*3/5) 
    min_length = int(image_size*2/15) 
    min_distance = int(image_size/15) # 6
    max_attempts = 50

    masks = torch.zeros(batch_size, image_size, image_size, dtype=torch.bool, device=device)

    for i in range(batch_size):
        num_obstacles = torch.randint(2, 5, (1,)).item()
        areas = torch.tensor(total_obstacle_area // num_obstacles, device=device).repeat(num_obstacles)

        for area in areas:
            attempts = 0
            while attempts < max_attempts:
                possible_x_sizes = [x for x in range(min_length, max_length + 1) if min_length <= (area // x) <= max_length]
                if not possible_x_sizes:
                    area = (area * 0.8).long()
                    attempts += 1
                    continue

                x_size = random.choice(possible_x_sizes)
                y_size = area // x_size

                x_start = torch.randint(0, image_size - x_size + 1, (1,)).item()
                y_start = torch.randint(0, image_size - y_size + 1, (1,)).item()

                if is_valid_obstacles(masks[i], x_start, x_size, y_start, y_size, min_distance):
                    masks[i, x_start:x_start + x_size, y_start:y_start + y_size] = 1
                    break
                attempts += 1
    return masks


def randgen_obstacle_masks_for_sim_smd(batch_size, image_size, seed:Optional[int]=None, device='cuda'):
    if seed is not None:
        torch.manual_seed(seed)
        random.seed(seed)
    
    # total_obstacle_area = int(image_size**2 * 0.4) # 4800 when 128
    # max_length = int(image_size*3/5) # 80 when 128 32
    # min_length = int(image_size/4) # 30 when 128 16
    # min_distance = int(image_size/5) # 30

    min_area_ratio = 0.07
    max_area_ratio = 0.3
    random_ratio = random.uniform(min_area_ratio, max_area_ratio)
    
    total_obstacle_area = int(image_size**2 * random_ratio) 
    max_length = int(image_size*5/6) 
    min_length = int(image_size*2/15) 
    min_distance = int(image_size/15) # 6
    max_attempts = 50

    masks = torch.zeros(batch_size, image_size, image_size, dtype=torch.bool, device=device)

    for i in range(batch_size):
        num_obstacles = torch.randint(2, 5, (1,)).item()
        areas = torch.tensor(total_obstacle_area // num_obstacles, device=device).repeat(num_obstacles)

        for area in areas:
            attempts = 0
            while attempts < max_attempts:
                possible_x_sizes = [x for x in range(min_length, max_length + 1) if min_length <= (area // x) <= max_length]
                if not possible_x_sizes:
                    area = (area * 0.8).long()
                    attempts += 1
                    continue

                x_size = random.choice(possible_x_sizes)
                y_size = area // x_size

                x_start = torch.randint(0, image_size - x_size + 1, (1,)).item()
                y_start = torch.randint(0, image_size - y_size + 1, (1,)).item()

                if is_valid_obstacles(masks[i], x_start, x_size, y_start, y_size, min_distance):
                    masks[i, x_start:x_start + x_size, y_start:y_start + y_size] = 1
                    break
                attempts += 1
    return masks

def randgen_fix_obstacle_masks(batch_size: int, image_size: int, seed: Optional[int] = None, device: str = "cuda"):
    if seed is not None:
        torch.manual_seed(seed)
        random.seed(seed)
        
    side = max(1, image_size // 6)

    # 두 장애물이 서로 25픽셀이상 떨어져 있어 붙을 수 없음. 딱 붙게 하는 경우도 생기게 하려면 min_distance를 0으로
    # evaluation을 할 때, OOD 즉, 두 장애물이 겹쳐져 있는 map에서도 실험해보기 위함임
    min_distance = image_size // 5
    max_attempts = 200

    masks = torch.zeros(batch_size, image_size, image_size, dtype=torch.bool, device=device)

    for i in range(batch_size):
        num_obstacles = torch.randint(1, 6, (1,)).item()

        placed = 0
        attempts = 0

        while placed < num_obstacles and attempts < max_attempts:
            # Random top‑left coordinate within bounds
            x_start = torch.randint(0, image_size - side + 1, (1,)).item()
            y_start = torch.randint(0, image_size - side + 1, (1,)).item()

            if is_valid_obstacles(
                masks[i], x_start, side, y_start, side, min_distance
            ):
                masks[i, x_start : x_start + side, y_start : y_start + side] = True
                placed += 1
            attempts += 1

    return masks


def visualize_final_trajectories(
    trajectories, 
    goals, 
    background_img, 
    goal_imgs, 
    output_path,
    line_width=3,
    state_dot_size=8, # 중간 상태 점들의 크기
    start_dot_size=12,
    end_dot_size=12,
    goal_size=5,
):
    """
    한 이미지 위에 모든 에이전트의 경로를 '점+선'으로 그립니다.
    - trajectories: (B, N, T, 2) 형태의 전체 경로
    - background_img: 배경으로 사용할 PIL Image 객체
    - output_path: 저장할 이미지 파일 경로
    """
    mapp = background_img.copy()
    draw = ImageDraw.Draw(mapp)
    
    B, N, T, _ = trajectories.shape
    img_height, img_width = mapp.size

    if goals.dim() == 3:
        goals_np = goals[0].cpu().numpy() 
    else:
        goals_np = goals.cpu().numpy()
    goal_width = int(img_width / goal_size)
    goal_height = int(img_height / goal_size)
    goal_imgs_resized = [img.resize((goal_width, goal_height), Image.LANCZOS) for img in goal_imgs]
    pos_pix_goals = ((goals_np + 1) / 2) * np.array([img_height - 1, img_width - 1])
    for i, goal in enumerate(pos_pix_goals):
        py, px = int(round(goal[0])), int(round(goal[1]))
        pos = (px - goal_width // 2, py - goal_height // 2)
        mapp.paste(goal_imgs_resized[i], pos, goal_imgs_resized[i])

    agent_colors = ["red", "green", "blue", "orange", "purple", "cyan", "magenta"]
    agent_trajectories = trajectories[0].cpu().numpy()

    for i in range(N):
        color = agent_colors[i % len(agent_colors)]
        
        path_points = agent_trajectories[i]
        h_coords = (path_points[:, 0] + 1) / 2 * img_height
        w_coords = (path_points[:, 1] + 1) / 2 * img_width
        pixel_path = list(zip(w_coords, h_coords))
 
        if len(pixel_path) > 1:
            draw.line(pixel_path, fill=color, width=line_width)
        

        for point in pixel_path:
            px, py = point
            draw.ellipse(
                [(px - state_dot_size/2, py - state_dot_size/2),
                 (px + state_dot_size/2, py + state_dot_size/2)],
                fill=color
            )
        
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
    

def is_valid_goals(pixel_x, pixel_y, obstacles, batch_idx, clearance=3):
    x_start, x_end = max(0, pixel_x-clearance), min(obstacles.shape[1], pixel_x+clearance)
    y_start, y_end = max(0, pixel_y-clearance), min(obstacles.shape[2], pixel_y+clearance)
    return torch.sum(obstacles[batch_idx, x_start:x_end, y_start:y_end]) == 0

    
def gen_goals(
    bounds, 
    n:Union[tuple, int], 
    img_size: int,
    dist:Optional[float]=0.25, 
    obstacles:Optional[torch.Tensor]=None,
    seed: Optional[int]=None,
    device='cuda'
):
    if seed is not None:
        torch.manual_seed(seed)
    
    assert len(bounds) == 4, f'Unappropriate map bound: {bounds}'
    if isinstance(n, int):
        M = 1
        N = n
    else:
        M, N = n
        
    goals = []
    for batch_idx in range(N):
        while True:
            x = bounds[0] + (bounds[1] - bounds[0]) * torch.rand((M, 1), dtype=torch.float32, device=device)
            y = bounds[2] + (bounds[3] - bounds[2]) * torch.rand((M, 1), dtype=torch.float32, device=device)

            if obstacles is not None:
                pixel_x = [((xi + 1) * 0.5 * (img_size - 1)).long() for xi in x]
                pixel_y = [((yi + 1) * 0.5 * (img_size - 1)).long() for yi in y]

                valid_locations = [is_valid_goals(xi.item(), yi.item(), obstacles, batch_idx) for xi, yi in zip(pixel_x, pixel_y)]
                if not all(valid_locations):
                    continue                
            
            if dist is None:
                goals.append(torch.cat((x, y), dim=1))
                break
            else:
                valid=True
                for i in range(M):
                    for j in range(i+1, M):
                        if get_distance([x[i],y[i]], [x[j], y[j]]) < dist:
                            valid = False
                            break
                    if not valid:
                        break
                if valid:
                    goals.append(torch.cat((x, y), dim=1))
                    break
    return torch.stack(goals)


def gen_goals_no_batch(
    bounds, 
    n:Union[tuple, int], 
    img_size: int,
    dist:Optional[float]=0.25, 
    obstacles:Optional[torch.Tensor]=None,
    seed: Optional[int]=None,
    device='cuda'
):
    if seed is not None:
        torch.manual_seed(seed)
    
    assert len(bounds) == 4, f'Unappropriate map bound: {bounds}'
    if isinstance(n, int):
        M = 1
        N = n
    else:
        M, N = n
        
    goals = []
    for batch_idx in range(N):
        while True:
            x = bounds[0] + (bounds[1] - bounds[0]) * torch.rand((M, 1), dtype=torch.float32, device=device)
            y = bounds[2] + (bounds[3] - bounds[2]) * torch.rand((M, 1), dtype=torch.float32, device=device)

            if obstacles is not None:
                pixel_x = [((xi + 1) * 0.5 * (img_size - 1)).long() for xi in x]
                pixel_y = [((yi + 1) * 0.5 * (img_size - 1)).long() for yi in y]

                valid_locations = [is_valid_goals(xi.item(), yi.item(), obstacles, 0) for xi, yi in zip(pixel_x, pixel_y)]
                if not all(valid_locations):
                    continue                
            
            if dist is None:
                goals.append(torch.cat((x, y), dim=1))
                break
            else:
                valid=True
                for i in range(M):
                    for j in range(i+1, M):
                        if get_distance([x[i],y[i]], [x[j], y[j]]) < dist:
                            valid = False
                            break
                    if not valid:
                        break
                if valid:
                    goals.append(torch.cat((x, y), dim=1))
                    break
    return torch.stack(goals)





def gen_agents(
    bounds, 
    n:Union[tuple, int], 
    img_size: int,
    dist:Optional[float]=None, 
    obstacles:Optional[torch.Tensor]=None,
    seed: Optional[int]=None,
    device='cuda'
):
    if seed is not None:
        torch.manual_seed(seed)
    
    assert len(bounds) == 4, f'Unappropriate map bound: {bounds}'
    if isinstance(n, int):
        M = 1
        N = n
    else:
        M, N = n
        
    goals = []
    for batch_idx in range(N):
        batch_goals = []
        while len(batch_goals) < M:
            x = bounds[0] + (bounds[1] - bounds[0]) * torch.rand((1, 1), dtype=torch.float32, device=device)
            y = bounds[2] + (bounds[3] - bounds[2]) * torch.rand((1, 1), dtype=torch.float32, device=device)

            # Check against obstacles
            if obstacles is not None:
                pixel_x = ((x + 1) * 0.5 * (img_size - 1)).long().item()
                pixel_y = ((y + 1) * 0.5 * (img_size - 1)).long().item()

                if not is_valid_goals(pixel_x, pixel_y, obstacles, batch_idx):
                    continue

            # Check against existing goals for this batch
            valid = True
            if dist is not None:
                for existing_goal in batch_goals:
                    if get_distance([x, y], [existing_goal[0, 0], existing_goal[0, 1]]) < dist:
                        valid = False
                        break
            
            if valid:
                batch_goals.append(torch.cat((x, y), dim=1))

        goals.append(torch.cat(batch_goals, dim=0))
    
    return torch.stack(goals)


def make_batch(renderer, map_img, targets, batch_size):
    batch=[]
    for i in range(batch_size):
        img = renderer.stamp(map_img, targets[i],'goal')
        if img.shape[1] != renderer.img_size:
            img = cv2.resize(img, (renderer.img_size, renderer.img_size), interpolation=cv2.INTER_LANCZOS4)
        if img.shape[-1] == 3:
            img = einops.rearrange(img, 'h w c -> c h w')
        batch.append(img)
    return np.array(batch)
        
def random_batch(renderer, map_img, batch_size):
    rand_goals = gen_goals(renderer.bounds, batch_size)
    return make_batch(renderer, map_img, rand_goals, batch_size), rand_goals

def eval_batch(renderer, map_img, target, batch_size):
    return make_batch(renderer, map_img, target, batch_size)

def imshow(img):
    plt.imshow(img)
    plt.show()

def prepare_input(img, img_size, goal_pos, circle_rad: float=5):
    assert goal_pos.ndim ==2 and goal_pos.shape[-1] ==2, f"{goal_pos.shape}" # (N,2)
    
    if img.height != img_size:
        new_size = (img_size, img_size)
        img = img.resize(new_size, Image.BICUBIC)
    
    W,H = img.width, img.height
    
    goal_pos_pix = ((1+goal_pos)/2 * torch.tensor([H,W], device=goal_pos.device, dtype=goal_pos.dtype))
    
    imgs = []
    for center in goal_pos_pix.cpu().numpy():
        img_new = img.copy()
        w,h = center[1], center[0]
        
        draw = ImageDraw.Draw(img_new)
        draw.ellipse((w-circle_rad, h-circle_rad, w+circle_rad, h+circle_rad), fill = 'red', outline='red')
        
        img_np = np.array(img_new)[...,:3] / 255
        imgs.append(img_np)
        
    imgs = np.stack(imgs, axis=0)
    return torch.tensor(imgs, dtype=goal_pos.dtype, device=goal_pos.device).permute(0, 3, 1, 2)

 
def show_tensor_image(image):
    reverse_transforms = transforms.Compose([
        transforms.Lambda(lambda t: (t+1) / 2),
        transforms.Lambda(lambda t: t.permute(1, 2, 0)),
        transforms.Lambda(lambda t: t * 255.),
        transforms.Lambda(lambda t: t.numpy().astype(np.uint8)),
        transforms.Lambda.ToPILImage(),
    ])
    
    if len(image.shape) == 4:
        image = image[0,:,:,:]
    plt.imshow(reverse_transforms(image))
    
@torch.no_grad()
def sample_plot_image(model, diffusion, map_img, device='cuda'):
    plt.figure(figsize=(15,15))
    plt.axis('off')
    num_images = 10
    T = diffusion.noise_steps
    stepsize = int(T/num_images)
    img_size = np.array(map_img).shape[1]
   
    x_trace = []
    x = torch.tensor([-0.5, 0.5]*20, device=device, dtype=torch.float32)

    for i in range(0, T):
        t = torch.full((1,), i, device=device, dtype=torch.long)
        obs = prepare_input(img_size, map_img, goal_pos=x)
        x = diffusion.sample_onestep(model, obs, x, t)
        
        obs = prepare_input(img_size, map_img, goal_pos=x)
        if i % stepsize == 0:
            plt.subplot(1, num_images, int(i/stepsize)+1)
            show_tensor_image(obs.detach().cpu())
            
    plt.show()

def draw_samples(img, goal_pos, circle_rad:float=2):
    W, H = img.width, img.height
    
    goal_pos_pix = ((1+goal_pos)/2 * torch.tensor([H,W], device=goal_pos.device, dtype=goal_pos.dtype))
    img_new = img.copy()
    draw = ImageDraw.Draw(img_new)
    for center in goal_pos_pix.cpu().numpy():
        w,h = center[1],center[0]
        draw.ellipse((w-circle_rad, h-circle_rad, w+circle_rad, h+circle_rad), fill = 'red', outline='red')
    return img_new

def draw_goal_samples(img, goal_pos, current_pos, circle_rad:float=2):
    W, H = img.width, img.height
    
    goal_pos_pix = ((1+goal_pos)/2 * torch.tensor([H,W], device=goal_pos.device, dtype=goal_pos.dtype))
    img_new = img.copy()
    draw = ImageDraw.Draw(img_new)
    for center in goal_pos_pix.cpu().numpy():
        w,h = center[1],center[0]
        draw.ellipse((w-circle_rad, h-circle_rad, w+circle_rad, h+circle_rad), fill = 'red', outline='red')
    
    current_pos_pix = ((1+current_pos)/2 * torch.tensor([H,W], device=current_pos.device, dtype=current_pos.dtype))
    for center in current_pos_pix.cpu().numpy():
        w,h = center[1],center[0]
        draw.ellipse((w-circle_rad, h-circle_rad, w+circle_rad, h+circle_rad), fill = 'blue', outline='blue')
    
    return img_new


def get_url_image(url, name):
    png = requests.get(url)

    with open(f'{name}.png', 'wb') as f:
        f.write(png.content)
        
def get_url_pretrained(url, pt):
    response = requests.get(url, stream=True)
    assert response.status_code == 200  # check if the request was successful

#     with open(pt, 'wb') as f:
#         for chunk in response.iter_content(chunk_size=1024):
#             f.write(chunk)
    with open(pt, 'rb') as f:
        print(f.read(1000))  # Print the first 1000 bytes of the file

    model_state_dict = torch.load(pt)
    return model_state_dict
        
def overlay_goal(img, img_size, objs, pos):
    # assert len(pos) % len(objs) == 0
    assert pos.dim() == 3
    n = len(objs)   # n different goal types

    if len(img) != pos.shape[0]:
        img = img * pos.shape[0]
        
    if img[0].height != img_size:
        new_size = (img_size, img_size)
        for i in range(len(img)):
            img[i] = img[i].resize(new_size, Image.LANCZOS)
    W, H = img[0].size
        
    for i in range(len(objs)):
        objs[i] = objs[i].resize((W // 5, H // 5), Image.LANCZOS)

    pos_pix = ((1+pos)/2 * torch.tensor([H-1, W-1], device=pos.device, dtype=pos.dtype))
    
    imgs = []
    for i, ps in enumerate(pos_pix.cpu().numpy()):
        bg = img[i].copy()
        for p in ps:
            obj_num = i % n
            p1, p0 = round(p[1]),round(p[0])
            w, h = objs[obj_num].size
            bg.paste(objs[obj_num], (p1 - w//2, p0 - h//2), objs[obj_num])
            img_np = np.array(bg)[...,:3] / 255
        imgs.append(img_np)
        
    imgs = np.stack(imgs, axis=0)
    
    return torch.tensor(imgs, dtype=pos.dtype, device=pos.device).permute(0, 3, 1, 2)


def overlay_goals_with_prompts_flexible(img, img_size, objs, pos, goal_prompts, goal_size, multi_goal):
   
    assert pos.dim() == 3
    n = len(objs)  # n different goal types
    
    if len(img) != pos.shape[0]:
        img = img * pos.shape[0]
        
    if img[0].height != img_size:
        new_size = (img_size, img_size)
        for i in range(len(img)):
            img[i] = img[i].resize(new_size, Image.LANCZOS)
    
    W, H = img[0].size
    
    objs = [img.copy() for img in objs]
    for i in range(len(objs)):
        objs[i] = objs[i].resize((W // goal_size, H // goal_size), Image.LANCZOS)

    pos_pix = ((1 + pos) / 2 * torch.tensor([H - 1, W - 1], device=pos.device, dtype=pos.dtype))
    
    imgs = []
    batch_prompts = []
    for i, ps in enumerate(pos_pix.cpu().numpy()):
        bg = img[i].copy()
        for j, p in enumerate(ps):
            p1, p0 = round(p[1]), round(p[0])
            w, h = objs[j].size
            bg.paste(objs[j], (p1 - w // 2, p0 - h // 2), objs[j])
        img_np = np.array(bg)[..., :3] / 255
        if multi_goal:
            batch_prompts.append(["Move to the apple."])
        else:
            random_index = random.randint(0, len(ps) - 1)
            selected_prompt = goal_prompts[random_index]
            batch_prompts.append([selected_prompt])
        imgs.append(img_np)

    imgs = np.stack(imgs, axis=0)
    
    return torch.tensor(imgs, dtype=pos.dtype, device=pos.device).permute(0, 3, 1, 2), batch_prompts

import pandas as pd

def create_mask_from_binary_csv(
    csv_path,
    img_size,
    device
):

    try:
        original_mask = pd.read_csv(csv_path, header=None).to_numpy()
    except FileNotFoundError:
        print(f"Error: The file {csv_path} was not found.")
        return None
    except Exception as e:
        print(f"Error reading or converting CSV file: {e}")
        return None

    mask_image = Image.fromarray((original_mask.astype(np.uint8) * 255), 'L')

    resized_image = mask_image.resize((img_size, img_size), Image.NEAREST)

    resized_mask_np = np.array(resized_image)

    final_mask = resized_mask_np / 255.0

    obstacle_mask_tensor = torch.tensor(
        final_mask, dtype=torch.float32, device=device
    ).unsqueeze(0)

    return obstacle_mask_tensor





def create_obs_from_background(
    background_imgs,
    img_size,
    device
):

    # background_imgs가 단일 이미지만 포함한 리스트일 수 있으므로 B는 리스트 길이로 설정
    B = len(background_imgs)
    
    imgs_np = []
    for i in range(B):
        bg = background_imgs[i].copy()

        # 1. 이미지 크기 조절
        if bg.height != img_size or bg.width != img_size:
            bg = bg.resize((img_size, img_size), Image.LANCZOS)

        # 2. NumPy 배열로 변환하고 RGB 채널만 선택 (RGBA -> RGB)
        bg_np = np.array(bg, dtype=np.uint8)[..., :3]
        
        # 3. 픽셀 값을 [0.0, 1.0] 범위로 정규화
        bg_np = bg_np / 255.0
        imgs_np.append(bg_np)

    # 4. 이미지들을 쌓아서 배치(batch) 차원 추가 (B, H, W, 3)
    imgs_np = np.stack(imgs_np, axis=0)
    
    # 5. PyTorch 텐서로 변환하고 차원 순서 변경 (B, H, W, C) -> (B, C, H, W)
    imgs_tensor = torch.tensor(
        imgs_np, dtype=torch.float32, device=device
    ).permute(0, 3, 1, 2)

    return imgs_tensor
    
def overlay_goals_with_prompts(img, img_size, objs, pos, goal_prompts, goal_size):
    # print(len(pos), len(objs))
    # assert len(pos) % len(objs) == 0
   
    assert pos.dim() == 3
    n = len(objs)  # n different goal types
    
    if len(img) != pos.shape[0]:
        img = img * pos.shape[0]
        
    if img[0].height != img_size:
        new_size = (img_size, img_size)
        for i in range(len(img)):
            img[i] = img[i].resize(new_size, Image.LANCZOS)
    
    W, H = img[0].size
    
    objs = [img.copy() for img in objs]
    for i in range(len(objs)):
        objs[i] = objs[i].resize((W // goal_size, H // goal_size), Image.LANCZOS)
    pos_pix = ((1 + pos) / 2 * torch.tensor([H - 1, W - 1], device=pos.device, dtype=pos.dtype))
    
    imgs = []
    batch_prompts = []
    for i, ps in enumerate(pos_pix.cpu().numpy()):
        bg = img[i].copy()
        for j, p in enumerate(ps):
            p1, p0 = round(p[1]), round(p[0])
            w, h = objs[j].size
            bg.paste(objs[j], (p1 - w // 2, p0 - h // 2), objs[j])
        img_np = np.array(bg)[..., :3] / 255
        batch_prompts.append([f"{goal_prompts[j]}" for j in range(len(ps))])
        imgs.append(img_np)

    imgs = np.stack(imgs, axis=0)
    
    return torch.tensor(imgs, dtype=pos.dtype, device=pos.device).permute(0, 3, 1, 2), batch_prompts

    
    
def overlay_goals_manual(
    img_list,
    img_size,
    goal_imgs,
    pos,
    goal_size
):

    assert pos.dim() == 3
    B, G, _ = pos.shape

    assert len(goal_imgs) == G

    if len(img_list) != B:
        if len(img_list) == 1:
            img_list = img_list * B

    for i in range(len(img_list)):
        if img_list[i].height != img_size or img_list[i].width != img_size:
            img_list[i] = img_list[i].resize((img_size, img_size), Image.LANCZOS)

    W, H = img_size, img_size 

    goal_resized = []
    for g in range(G):
        resized = goal_imgs[g].resize((W // goal_size, H // goal_size), Image.LANCZOS)
        goal_resized.append(resized)

    pos_pix = ( (pos + 1) / 2 ) * torch.tensor([H - 1, W - 1], device=pos.device, dtype=pos.dtype)

    imgs_np = []

    for b in range(B):
        bg = img_list[b].copy()

        positions_b = pos_pix[b].cpu().numpy()  
        for g_idx, (py, px) in enumerate(positions_b):
            
            py, px = round(py), round(px)
            gw, gh = goal_resized[g_idx].size

            paste_y = py - gh // 2
            paste_x = px - gw // 2

            bg.paste(goal_resized[g_idx], (paste_x, paste_y), goal_resized[g_idx])

        bg_np = np.array(bg, dtype=np.uint8)[..., :3]  # RGBA -> RGB
        bg_np = bg_np / 255.0  
        imgs_np.append(bg_np)


    imgs_np = np.stack(imgs_np, axis=0)  # shape (B, H, W, 3)
    imgs_tensor = torch.tensor(imgs_np, dtype=torch.float32, device=pos.device).permute(0, 3, 1, 2)

    return imgs_tensor



def overlay_multiple(img, img_size, objs, pos, primary_index, num_additional_objs):
    primary_obj_id = primary_index // (len(pos) // len(objs))
    bg = img.copy()
    
    # Overlay primary object at its position
    img_with_primary = overlay_goal(bg, img_size, [objs[primary_obj_id]], pos[primary_index].unsqueeze(0).unsqueeze(1))
    
    # List of all object indices except the primary
    other_obj_ids = list(range(len(objs)))
    other_obj_ids.remove(primary_obj_id)

    # Randomly select 'num_additional_objs' without replacement
    chosen_obj_ids = random.sample(other_obj_ids, num_additional_objs)

    for obj_id in chosen_obj_ids:
        valid_positions = list(range(obj_id * (len(pos) // len(objs)), (obj_id + 1) * (len(pos) // len(objs))))
        chosen_position = random.choice(valid_positions)

        # Convert the tensor image back to PIL for pasting the next object
        bg = Image.fromarray((img_with_primary.squeeze(0).permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8))
        img_with_primary = overlay_goal(bg, img_size, [objs[obj_id]], pos[chosen_position].unsqueeze(0).unsqueeze(1))
    
    return img_with_primary, pos[primary_index].expand(img_with_primary.size(0), 1, 2)


def combine_objects(img, img_size, objs, pos):
    n_objs = len(objs)
    n = len(pos) // n_objs

    all_images = []
    all_positions = []

    # 1. Overlay each object based on pos (single object per image)
    for i in range(len(pos)):
        img_single = overlay_goal(img, img_size, [objs[i // n]], pos[i].unsqueeze(0).unsqueeze(1))
        all_images.append(img_single)
        all_positions.append(pos[i].expand(img_single.size(0), 1, 2))

    # 2, 3,..., obj_num. Overlay the primary object + 1, 2,..., obj_num-1 other objects for each position in `pos`
    for main_obj_index in range(len(pos)):
        for j in range(1, n_objs):  # from 1 to obj_num - 1
            combined_img, combined_pos = overlay_multiple(img, img_size, objs, pos, main_obj_index, j)
            all_images.append(combined_img)
            all_positions.append(combined_pos)

    return torch.cat(all_images, 0), torch.cat(all_positions, 0)

def overlay_images(img, img_size, objs, pos, n:Optional[list]=None):
    obs = objs.copy()
    if len(img) != pos.shape[0]:
        img = img * pos.shape[0]
        
    if img[0].height != img_size:
        new_size = (img_size, img_size)
        for i in range(len(img)):
            img[i] = img[i].resize(new_size, Image.ANTIALIAS)
    
    while len(obs) != n and n is not None:
        idx = random.randrange(len(obs))
        obs.pop(idx)
    
    W, H = img[0].size
    
    for i in range(len(obs)):
        obs[i] = obs[i].resize((W // 5, H // 5), Image.LANCZOS)
        
    pos_pix = ((1+pos)/2 * torch.tensor([H, W], device=pos.device, dtype=pos.dtype))
    
    imgs = []
    for i, center in enumerate(pos_pix.cpu().numpy()):
        obj_num = i % len(obs)
        if obj_num == 0: bg = img[i].copy()
        c0, c1 = round(center[1]), round(center[0])
        w, h = obs[obj_num].size
        bg.paste(obs[obj_num], (c0 - w//2, c1 - h//2), obs[obj_num])
        
        if obj_num == len(obs)-1:
            img_np = np.array(bg)[...,:3] / 255
            imgs.append(img_np)
    imgs = np.stack(imgs, axis=0)
    
    return torch.tensor(imgs, dtype=pos.dtype, device=pos.device).permute(0, 3, 1, 2)
    
    
def overlay_goal_agent(img, obj, goal, agent, col='red',circle_rad:float=3):
    assert goal.dim() == 3
    assert agent.dim() == 3
    
    n = len(obj)   # n different goal types
    W, H = img[0].size
    
    objs = [ob.resize((W // 5, H // 5), Image.LANCZOS) for ob in obj]
    
    goal_pix = ((1+goal)/2 * torch.tensor([H-1, W-1], device=goal.device, dtype=goal.dtype))
    agent_pix = ((1 + agent)/2 * torch.tensor([H-1, W-1], device=agent.device, dtype=agent.dtype))
    
    imgs = []
    for i, ps in enumerate(goal_pix.cpu().numpy()):
        bg = img[i].copy()
        for p in ps:
            obj_num = i % n
            p1, p0 = round(p[1]),round(p[0])
            w, h = objs[obj_num].size
            bg.paste(objs[obj_num], (p1 - w//2, p0 - h//2), objs[obj_num])
            
        overlay = Image.new("RGBA", bg.size, (255, 255, 255, 0))
        draw_overlay = ImageDraw.Draw(overlay)
        
        for cen in agent_pix[i].cpu().numpy():
            c0, c1 = round(cen[1]), round(cen[0])
            if col == 'red':
                dot_color = (255, 0, 0, 200)
            elif col == 'blue':
                dot_color = (0, 0, 255, 200)
            draw_overlay.ellipse((c0-circle_rad, c1-circle_rad, c0+circle_rad, c1+circle_rad), fill = dot_color, outline=dot_color)
            
        composite_img = Image.alpha_composite(bg.convert("RGBA"), overlay)
        imgs.append(composite_img)
        
    return imgs
    
def overlay_goals_agent(bg, obj, goal, agent, circle_rad:float=5):
    bg = bg.copy()
    W, H = bg.size
    
    obj = [ob.resize((W // 5, H // 5), Image.LANCZOS) for ob in obj]
    
    goals_pix = ((1+goal)/2 * torch.tensor([[H, W]]*goal.size(0), device=goal.device, dtype=goal.dtype))
    agent_pix = ((1+agent)/2 * torch.tensor([H, W], device=agent.device, dtype=agent.dtype))

    if agent_pix.dim() == 1:
        agent_pix = agent_pix.unsqueeze(0)

    for i, center in enumerate(goals_pix.cpu().numpy()):
        c0, c1 = round(center[1]),round(center[0])
        w, h = obj[i].size
        bg.paste(obj[i], (c0 - w//2, c1 - h//2), obj[i])
        
    draw = ImageDraw.Draw(bg)
    for center in agent_pix.cpu().numpy():
        for cen in center:
            c0, c1 = round(cen[1]), round(cen[0])
            draw.ellipse((c0-circle_rad, c1-circle_rad, c0+circle_rad, c1+circle_rad), fill = 'red', outline='red')
        
    return bg

def overlay_goals_agents(bg, obj, goal, agent, circle_rad:float=5):
    bg = bg.copy()
    W, H = bg.size
    for i in range(len(obj)):
        obj[i] = obj[i].resize((W // 5, H // 5), Image.LANCZOS)
        
    agent = agent.squeeze(1)
    
    goals_pix = ((1+goal)/2 * torch.tensor([[H, W]]*goal.size(0), device=goal.device, dtype=goal.dtype))
    agent_pix = ((1+agent)/2 * torch.tensor([[H, W]]*agent.size(0), device=agent.device, dtype=agent.dtype))

    for i, center in enumerate(goals_pix.cpu().numpy()):
        c0, c1 = round(center[1]),round(center[0])
        w, h = obj[i].size
        bg.paste(obj[i], (c0 - w//2, c1 - h//2), obj[i])
        
    draw = ImageDraw.Draw(bg)
    
    for center in agent_pix.cpu().numpy():
        c0, c1 = round(center[1]), round(center[0])
        draw.ellipse((c0-circle_rad, c1-circle_rad, c0+circle_rad, c1+circle_rad), fill = 'red', outline='red')
        
    return bg

def vector_field(fields):
    if isinstance(fields, torch.Tensor):
        fields = fields.cpu().numpy()
        
    stride = 1
    x, y = np.meshgrid(np.arange(0, 128, stride), np.arange(0, 128, stride))
    
    fields_list = [] 
    print('fields visualizing...')
    for i in tqdm(range(fields.shape[0])):
        U = fields[i, ::stride, ::stride, 0]
        V = fields[i, ::stride, ::stride, 1]
        # mag = np.sqrt(U**2 + V**2)  
    
        fig, ax = plt.subplots(figsize=(10, 10))
        quiver = ax.quiver(x, y, U, V, 
                           scale=100, 
                           cmap='viridis', 
                           angles='xy',
                           headlength=5,
                           headwidth=4,
                           headaxislength=4.5,
                           units='xy',
                           width=0.01,
                        )
        fig.colorbar(quiver, ax=ax)
        
        buf = BytesIO()
        plt.savefig(buf, format="png")
        buf.seek(0)
        
        pil_img = Image.open(buf)
        fields_list.append(pil_img)
        plt.close(fig)
        
    return fields_list


def clip_vectors(U,V,max_mag = 1.0):
    mag = torch.sqrt(U**2 +V**2)
    clipped_mags = torch.clamp(mag, max = max_mag)
    scale_factors = clipped_mags / (mag + 1e-9)
    
    U_clipped = U * scale_factors
    V_clipped = V * scale_factors
    
    return U_clipped, V_clipped


def clip_batch_vectors(vector_field, max_mag=1.0):
    U, V = vector_field[...,0], vector_field[...,1]
    
    mag = torch.sqrt(U**2 + V**2)
    clipped_mags = torch.clamp(mag, max=max_mag)
    scale_factors = clipped_mags / (mag + 1e-9)
    
    U_clipped = U * scale_factors
    V_clipped = V * scale_factors
    
    return torch.stack((U_clipped, V_clipped), dim=-1)

def draw_agents_on_map(
    agent_positions,
    background_image,
    dot_size=15
):

    mapp = background_image.copy()
    draw = ImageDraw.Draw(mapp)
    img_width, img_height = mapp.size
    
    if agent_positions.dim() == 3:
        points = agent_positions[0].cpu().numpy()
    else:
        points = agent_positions.cpu().numpy()
        

    h_coords = (points[:, 0] + 1) / 2 * (img_height - 1)
    w_coords = (points[:, 1] + 1) / 2 * (img_width - 1)
    
    agent_colors = ["red", "green", "blue", "orange", "purple", "cyan", "magenta"]

    for i in range(points.shape[0]):
        xc, yc = w_coords[i], h_coords[i]
        color = agent_colors[i % len(agent_colors)]

        bbox = [
            (xc - dot_size / 2, yc - dot_size / 2),
            (xc + dot_size / 2, yc + dot_size / 2)
        ]
        draw.ellipse(bbox, fill=color)

    return [mapp]



def clear_img(x, goals, mapp, goal_imgs, dot_size=15, goal_size=10):

    if x.dim() == 3:
        points = x[0].cpu().numpy()  
    else:
        points = x.cpu().numpy()      
        
    if goals.dim() == 3:
        goals_np = goals[0].cpu().numpy() 
    else:
        goals_np = goals.cpu().numpy()       
 
    img_width, img_height = mapp.size
    goal_width = int(img_width / goal_size)
    goal_height = int(img_height / goal_size)
    goal_imgs_resized = []
    for img in goal_imgs:
        resized_img = img.resize((goal_width, goal_height), Image.LANCZOS)
        goal_imgs_resized.append(resized_img)

    pos_pix = ((goals_np + 1) / 2) * np.array([img_height - 1, img_width - 1])
    agent_colors = ["red", "green", "blue", "orange", "purple", "cyan", "magenta"]
    for i, goal in enumerate(pos_pix):
        py, px = int(round(goal[0])), int(round(goal[1]))
        adjusted_y = py - goal_height // 2
        adjusted_x = px - goal_width // 2
        goal_pos = (adjusted_x, adjusted_y)

        mapp.paste(goal_imgs_resized[i], goal_pos, goal_imgs_resized[i])
    draw = ImageDraw.Draw(mapp)
    h_coords = (points[:, 0] + 1) / 2 * img_height
    w_coords = (points[:, 1] + 1) / 2 * img_width
    for i in range(points.shape[0]):
        xc, yc = w_coords[i], h_coords[i]
        color = agent_colors[i % len(agent_colors)] 
        draw.ellipse(
            [(xc - dot_size/2, yc - dot_size/2),
             (xc + dot_size/2, yc + dot_size/2)],
            fill=color
        )
    
    return [mapp]

def clear_obs(goals, mapp, goal_imgs, goal_size=10):
    if goals.dim() == 3:
        goals_np = goals[0].cpu().numpy()  
    else:
        goals_np = goals.cpu().numpy()
    img_width, img_height = mapp.size
    goal_width = int(img_width / goal_size)
    goal_height = int(img_height / goal_size)
    goal_imgs_resized = []
    for img in goal_imgs:
        goal_imgs_resized.append(img.resize((goal_width, goal_height), Image.LANCZOS))

    pos_pix = ((goals_np + 1) / 2) * np.array([img_height - 1, img_width - 1])
    
    for i, goal in enumerate(pos_pix):
        py, px = int(round(goal[0])), int(round(goal[1]))
        adjusted_y = py - goal_height // 2
        adjusted_x = px - goal_width // 2
        goal_pos = (adjusted_x, adjusted_y)

        mapp.paste(goal_imgs_resized[i], goal_pos, goal_imgs_resized[i])
        
    return [mapp]


def draw_single_agent_trajectory(
    mapp,
    goals,
    goal_imgs,
    agent_trajectory, 
    dot_size=10,
    color="red"
):

    draw = ImageDraw.Draw(mapp)
    img_width, img_height = mapp.size

    if hasattr(goals, 'cpu'):
        goals_np = goals.cpu().numpy()
    else:
        goals_np = goals

    if goals_np.ndim > 2:
        goals_np = np.squeeze(goals_np, axis=0)


    goal_width = int(img_width / 5)
    goal_height = int(img_height / 5)
    goal_imgs_resized = []
    for img in goal_imgs:
        resized = img.resize((goal_width, goal_height), Image.LANCZOS)
        goal_imgs_resized.append(resized)

    pos_pix = ((goals_np + 1) / 2) * np.array([img_height - 1, img_width - 1])

    for i, goal in enumerate(pos_pix):
        py, px = int(round(goal[0])), int(round(goal[1]))
        adj_y = py - goal_height // 2
        adj_x = px - goal_width // 2
        mapp.paste(goal_imgs_resized[i], (adj_x, adj_y), goal_imgs_resized[i])

    pxs = []
    pys = []
    for coord in agent_trajectory: 
        px = (coord[1] + 1) / 2.0 * img_width
        py = (coord[0] + 1) / 2.0 * img_height
        pxs.append(px)
        pys.append(py)

    line_points = list(zip(pxs, pys)) 
    draw.line(line_points, fill=color, width=2)

    for x_c, y_c in zip(pxs, pys):
        draw.ellipse(
            [(x_c - dot_size/2, y_c - dot_size/2),
             (x_c + dot_size/2, y_c + dot_size/2)],
            fill=color
        )

    return mapp

def load_config(path):
    with open(path, 'r') as file:
        config = yaml.safe_load(file)
    return config