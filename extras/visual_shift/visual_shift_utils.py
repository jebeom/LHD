import numpy as np
import torch
import random
from typing import Optional
from PIL import Image, ImageEnhance, ImageOps


def add_gaussian_noise(img, sigma_range=(0, 25)):
    img_array = np.array(img).astype(np.float32)
    sigma = np.random.uniform(sigma_range[0], sigma_range[1])
    noise = np.random.normal(0, sigma, img_array.shape)
    img_array = np.clip(img_array + noise, 0, 255).astype(np.uint8)
    
    return Image.fromarray(img_array)


def apply_visual_augmentation(bg_image):
    if random.random() > 0.7:
        bg_image = ImageOps.grayscale(bg_image).convert('RGB')
        if random.random() > 0.5:
            bg_image = ImageOps.invert(bg_image)

    bg_image = ImageEnhance.Brightness(bg_image).enhance(np.random.uniform(0.5, 4.0))
    bg_image = ImageEnhance.Contrast(bg_image).enhance(np.random.uniform(0.7, 2.0))

    bg_image = add_gaussian_noise(bg_image, sigma_range=(5, 30))
    
    return bg_image



def is_valid_obstacles(mask, x_start, x_size, y_start, y_size, min_distance):
    x_end, y_end = x_start + x_size, y_start + y_size
    
    x_safe_start = max(0, x_start - min_distance)
    y_safe_start = max(0, y_start - min_distance)
    x_safe_end = min(mask.shape[0], x_end + min_distance)
    y_safe_end = min(mask.shape[1], y_end + min_distance)
    
    if torch.sum(mask[x_safe_start:x_safe_end, y_safe_start:y_safe_end]) > 0:
        return False
    return True


def randgen_obstacle_mask(batch_size, image_size, seed:Optional[int]=None, device='cuda'):
    if seed is not None:
        torch.manual_seed(seed)
        random.seed(seed)
    
    min_area_ratio = 0.1
    max_area_ratio = 0.4
    random_ratio = random.uniform(min_area_ratio, max_area_ratio)
    
    total_obstacle_area = int(image_size**2 * random_ratio) 
    max_length = int(image_size*5/6) 
    min_length = int(image_size*2/15) 
    min_distance = int(image_size*2/15)
    max_attempts = 50

    masks = torch.zeros(batch_size, image_size, image_size, dtype=torch.bool, device=device)

    for i in range(batch_size):
        num_obstacles = torch.randint(2, 7, (1,)).item()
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