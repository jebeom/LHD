import torch
from typing import List, Optional

class PIController:
    def __init__(
        self,
        num_dof: int,
        wheel_radius: float,
        track_width: float,
        left_wheel_indices: List[int],
        right_wheel_indices: List[int],
        gains: dict,
        device: str,
    ):
        self.num_dof = num_dof
        self.wheel_radius = wheel_radius
        self.track_width = track_width
        self.left_wheel_indices = left_wheel_indices
        self.right_wheel_indices = right_wheel_indices
        self.device = device

        self.k_v = gains.get("K_V", 1.0)
        self.k_w = gains.get("K_W", 15.0)
        self.k_i_v = gains.get("K_I_V", 0.03)
        self.k_i_w = gains.get("K_I_W", 0.1)
        self.v_max = gains.get("V_MAX", 2.0)
        self.w_max = gains.get("W_MAX", 15.0)
        
        self.integral_error_v = torch.tensor(0.0, device=device)
        self.integral_error_w = torch.tensor(0.0, device=device)

        self.prev_v = torch.tensor(0.0, device=device)
        self.prev_w = torch.tensor(0.0, device=device)
    
    def initialize(self):
        self.integral_error_v = torch.tensor(0.0, device=self.device)
        self.integral_error_w = torch.tensor(0.0, device=self.device)
        self.prev_v = torch.tensor(0.0, device=self.device)
        self.prev_w = torch.tensor(0.0, device=self.device)
    
    def compute_action(
        self,
        robot_position: torch.Tensor,
        robot_yaw: torch.Tensor,
        target_position: torch.Tensor,
        dt: float,
        adjusted_v_max: Optional[float] = None,
    ) -> torch.Tensor:
        error_vector = target_position - robot_position
        distance_error = torch.linalg.norm(error_vector)

        desired_yaw = torch.atan2(error_vector[1], error_vector[0])
        heading_error = desired_yaw - robot_yaw

        heading_error = torch.atan2(torch.sin(heading_error), torch.cos(heading_error))

        v_desired = self.k_v * distance_error
        self.integral_error_v += distance_error * dt
        v_command = v_desired + self.k_i_v * self.integral_error_v

        w_desired = self.k_w * heading_error
        self.integral_error_w += heading_error * dt
        w_command = w_desired + self.k_i_w * self.integral_error_w

        v_max_limit = adjusted_v_max if adjusted_v_max is not None else self.v_max
        v_command = torch.clamp(v_command, -v_max_limit, v_max_limit)
        w_command = torch.clamp(w_command, -self.w_max, self.w_max)

        alpha = 0.7
        v_command = alpha * v_command + (1 - alpha) * self.prev_v
        w_command = alpha * w_command + (1 - alpha) * self.prev_w
        
        self.prev_v = v_command
        self.prev_w = w_command

        v_left = (v_command - (self.track_width / 2.0) * w_command) / self.wheel_radius
        v_right = (v_command + (self.track_width / 2.0) * w_command) / self.wheel_radius

        action = torch.zeros(self.num_dof, device=self.device)
        action[self.left_wheel_indices] = v_left
        action[self.right_wheel_indices] = v_right
        
        return action
