import os
import sys
import time
import torch
import random
import numpy as np
import imageio.v2 as imageio
from PIL import Image, ImageDraw
from pathlib import Path

from transformers import CLIPTokenizer, CLIPTextModel
from src.models.ddpm.denoising_diffusion import Unet
from src.models.heat.heat_diffusion import HeatDiffusion
from src.utils.utils import (
    gen_agents, draw_obstacles_pil, convert_to_obstacle_masks,
    load_config, create_obs_from_background, draw_agents_on_map,
)
from src.utils.diffusion_utils import bilinear_interpolate_samples


class Unet2D(Unet):
    def __init__(self, dim, out_dim, dim_mults=(1, 2, 4, 8)):
        super().__init__(dim=dim, out_dim=out_dim, dim_mults=dim_mults)

    def forward(self, obs, t, prompt):
        predicted_fields = super().forward(obs, t, prompt=prompt)
        return predicted_fields


class heat_diffusion_planner:
    def __init__(
        self,
        config_path: str,
        background_img_path: str,
        model_path: str,
        num_robots: int = 6,
        map_name: str = "drop",
        assets_path: str = "assets/goal_imgs",
    ):
        self.project_root = Path(os.getcwd())
        if str(self.project_root) not in sys.path:
            sys.path.insert(0, str(self.project_root))

        self.args = load_config(config_path)
        goal_configs = self.args.get("goal_configs", {})
        map_obstacles = self.args.get("map_obstacles", {})

        if num_robots not in goal_configs:
            raise ValueError(
                f"num_robots must be one of {list(goal_configs.keys())}, got {num_robots}"
            )
        if map_name not in map_obstacles:
            raise ValueError(
                f"map_name must be one of {list(map_obstacles.keys())}, got '{map_name}'"
            )

        self.num_robots = num_robots
        self.map_name = map_name
        self.assets_path = Path(assets_path)

        self.device = self.args["device"]
        self.img_size = self.args["image_size"]
        self.goal_bounds = self.args["goal_bounds"]
        self.obstacle_pos = self.args["no_obstacles"]
        self.goal_config = goal_configs[num_robots]
        self.map_obstacles = map_obstacles

        print(f"[HeatDiffusionPlanner] Initializing with {num_robots} robots on '{map_name}' map")

        background = Image.open(background_img_path).convert("RGB")
        background = draw_obstacles_pil(background, self.obstacle_pos)
        self.background = background.copy()

        obstacle_coords = self.map_obstacles[map_name]
        self.obstacle_added = convert_to_obstacle_masks(
            1,
            self.background[0].size,
            self.img_size,
            obstacle_coords,
        )

        self.diffusion = HeatDiffusion(
            image_size=self.img_size,
            u0=self.args["u0"],
            noise_steps=self.args["noise_steps"],
            min_heat_step=self.args["min_heat_step"],
            max_heat_step=self.args["max_heat_step"],
            time_type=self.args["time_type"],
            device=self.device,
        )

        self.tokenizer = CLIPTokenizer.from_pretrained("openai/clip-vit-base-patch32")
        self.text_encoder = CLIPTextModel.from_pretrained("openai/clip-vit-base-patch32")

        self.model = Unet2D(
            dim=self.img_size,
            out_dim=2,
            dim_mults=(1, 2, 4, 8),
        ).to(self.device)

        checkpoint = torch.load(model_path, map_location=self.device)
        self.model.load_state_dict(checkpoint["model"])
        self.model.eval()

    def get_text_embeds(self, texts: str):
        tokens = self.tokenizer(texts, padding="max_length", max_length=10, return_tensors="pt")
        with torch.no_grad():
            outputs = self.text_encoder(**tokens)
        return outputs.last_hidden_state

    def set_global_seed(self, seed: int):
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

    def collision_grad(self, x, d_min=0.084, eps=1e-8):
        diff = x.unsqueeze(2) - x.unsqueeze(1)
        dist = torch.linalg.norm(diff, dim=-1) + eps
        mask = dist < d_min
        grad_mag = torch.where(mask, (d_min - dist) / dist, 0.0)
        grad = (grad_mag.unsqueeze(-1) * diff).sum(dim=2)
        return grad

    def visualize_final_trajectories(
        self,
        trajectories,
        background_img,
        goal_imgs,
        output_path,
        line_width=3,
        state_dot_size=8,
        start_dot_size=12,
        end_dot_size=12,
    ):
        mapp = background_img.copy()
        draw = ImageDraw.Draw(mapp)

        B, N, T, _ = trajectories.shape
        img_height, img_width = mapp.size

        agent_colors = ["red", "green", "blue", "orange", "purple", "cyan"]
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
                    [
                        (px - state_dot_size / 2, py - state_dot_size / 2),
                        (px + state_dot_size / 2, py + state_dot_size / 2),
                    ],
                    fill=color,
                )

            start_x, start_y = pixel_path[0]
            end_x, end_y = pixel_path[-1]

            draw.ellipse(
                [
                    (start_x - start_dot_size / 2, start_y - start_dot_size / 2),
                    (start_x + start_dot_size / 2, start_y + start_dot_size / 2),
                ],
                fill="white",
                outline=color,
                width=2,
            )

            draw.ellipse(
                [
                    (end_x - end_dot_size / 2, end_y - end_dot_size / 2),
                    (end_x + end_dot_size / 2, end_y + end_dot_size / 2),
                ],
                fill=color,
                outline="black",
                width=2,
            )

        mapp.save(output_path)
        print(f"[HeatDiffusionPlanner] Saved trajectory visualization to {output_path}")

    def run_once(self, seed: int, out_dir: Path):
        self.set_global_seed(seed)
        out_dir.mkdir(parents=True, exist_ok=True)
        torch.set_grad_enabled(False)
        start_time = time.time()

        epsilon = self.args["epsilon"]
        k1 = self.args["k1"]
        k2 = self.args["k2"]
        beta0 = self.args["beta0"]
        beta_pow = self.args["beta_pow"]
        tau_coll = self.args["tau_coll"]
        robot_diameter = self.args["robot_diameter"]

        images = self.goal_config["images"]
        prompts = self.goal_config["prompts"]
        if len(images) != self.num_robots or len(prompts) != self.num_robots:
            raise ValueError(
                f"goal_configs for {self.num_robots} robots must have {self.num_robots} images and prompts, "
                f"got {len(images)} images and {len(prompts)} prompts"
            )

        initial_states = self.num_robots

        goal_image_paths = [self.project_root / img for img in images]

        prompt_list = [self.get_text_embeds(p).to(self.device) for p in prompts]

        goal_imgs = []
        for img_path in goal_image_paths:
            if img_path.exists():
                goal_imgs.append(Image.open(img_path))
            else:
                print(f"[WARNING] Goal image not found: {img_path}")
                goal_imgs.append(Image.new("RGB", (64, 64), color="gray"))

        obs_T = create_obs_from_background(
            background_imgs=[self.background[0].copy()],
            img_size=self.img_size,
            device=self.device,
        )

        T = self.diffusion.noise_steps
        gif_frames = []
        trajectory_history = []

        x_T = gen_agents(
            self.goal_bounds,
            (initial_states, 1),
            self.img_size,
            dist=0.2,
            obstacles=self.obstacle_added,
            seed=seed,
        ).to(self.device)

        x = x_T.clone()
        B, N, D = x.shape
        trajectory_history.append(x.clone().clamp(-0.99, 0.99))
        frozen = torch.zeros((B, N), dtype=torch.bool, device=self.device)

        prompts_N = torch.cat(prompt_list, dim=0)
        prompts_BN = prompts_N.unsqueeze(0).repeat(B, 1, 1, 1)
        prompts_flat = prompts_BN.view(-1, 10, 512)

        obs_rep = obs_T
        obs_flat = obs_rep.repeat_interleave(N, 0)

        for i in reversed(range(1, T + 1)):
            img_sample = draw_agents_on_map(
                agent_positions=x.cpu(),
                background_image=self.background[0].copy(),
                dot_size=10,
            )
            gif_frames.append(np.array(img_sample[0]))

            t = (torch.ones(1) * i).long().to(self.device)
            alpha = epsilon * (self.diffusion.std[i - 1] / self.diffusion.std[-1])

            t_flat = t.repeat_interleave(N)
            active_mask = (~frozen).view(-1)
            idx_active = active_mask.nonzero(as_tuple=False).squeeze(-1)

            obs_batch = obs_flat[idx_active] if idx_active.numel() > 0 else None
            t_batch = t_flat[idx_active] if idx_active.numel() > 0 else None
            prompts_batch = prompts_flat[idx_active] if idx_active.numel() > 0 else None

            if idx_active.numel() > 0:
                predicted_fields = self.model(obs_batch, t_batch, prompts_batch)

            anneal_it = self.args["anneal_iterations"]

            for j in range(anneal_it):
                x_prev = x.clone()

                if idx_active.numel() > 0:
                    x_flat_all = x.view(-1, 1, D)
                    x_batch = x_flat_all[idx_active]

                    sampled_preds = bilinear_interpolate_samples(predicted_fields, x_batch)
                    score_batch = sampled_preds[..., :2]

                    score_bn = score_batch.view(-1, 1, D)
                    scores_flat = torch.zeros_like(x_flat_all)
                    scores_flat[idx_active, 0, :] = score_bn.view(-1, D)
                    scores = scores_flat.view(B, N, D)
                else:
                    scores = torch.zeros_like(x)

                grad_cost = self.collision_grad(x_prev, d_min=tau_coll)
                guide_w = beta0 * (i / T) ** beta_pow
                scores_hat = scores + guide_w * grad_cost

                drift = (self.img_size / (2 * self.diffusion.std[i - 1])) * scores_hat * alpha**k1

                movable = ~frozen
                x[movable] = x_prev[movable] + drift[movable]

                if j == 0 or j == (anneal_it // 3) or j == (anneal_it * 2 // 3) or j == (anneal_it - 1):
                    trajectory_history.append(x.clone().clamp(-0.99, 0.99))

                    diff_mat = x.unsqueeze(2) - x.unsqueeze(1)
                    dist_mat = torch.linalg.norm(diff_mat, dim=-1)
                    collided = (dist_mat < robot_diameter).triu(diagonal=1)

                    for b in range(B):
                        pairs = torch.nonzero(collided[b], as_tuple=False)
                        if pairs.numel() > 0:
                            agents_involved = torch.unique(pairs)
                            for n_idx in agents_involved.tolist():
                                frozen[b, n_idx] = True

        final_trajectories = torch.stack(trajectory_history).permute(1, 2, 0, 3).flip(dims=[2])
        final_map_path = out_dir / f"final_paths_{seed}.png"
        self.visualize_final_trajectories(
            trajectories=final_trajectories.to(self.device),
            background_img=self.background[0].copy(),
            goal_imgs=goal_imgs,
            output_path=final_map_path,
        )

        for im in draw_agents_on_map(
            agent_positions=x.cpu(),
            background_image=self.background[0].copy(),
            dot_size=10,
        ):
            gif_frames.append(np.array(im))

        slow_frames = []
        for f in gif_frames:
            slow_frames.extend([f] * 10)
        video_path = out_dir / f"evaluation_{seed}.mp4"
        imageio.mimsave(video_path, slow_frames, fps=50, codec="libx264", quality=8)

        return final_trajectories

    def scaler(self, trajectories, old_width, new_width, center_x, center_y):
        new_trajectories = []
        starts = []
        B, N, T, _ = trajectories.shape
        agent_trajectories = trajectories[0].cpu().numpy()

        for i in range(N):
            path_points = agent_trajectories[i]
            scale = new_width / old_width
            h_coords = (path_points[:, 0]) * -scale + center_y
            w_coords = (path_points[:, 1]) * scale + center_x
            scaled_trajectories = list(zip(w_coords, h_coords))
            new_trajectories.append(scaled_trajectories)

        new_trajectories = [path[::-1] for path in new_trajectories]

        for i in range(len(new_trajectories)):
            starts.append(new_trajectories[i].pop(0))

        return starts, new_trajectories