import os
import torch
from typing import Tuple
from pathlib import Path
from omni.isaac.lab.assets import ArticulationCfg, Articulation
from omni.isaac.lab.sim.spawners.from_files import UsdFileCfg
from omni.isaac.lab.actuators import ImplicitActuatorCfg

PROJECT_ROOT = Path(os.getcwd())
USD_ROBOT_PATH = PROJECT_ROOT / "usd" / "dingo.usda"

class Dingo:
    USD_PATH = str(USD_ROBOT_PATH)
    WHEEL_RADIUS = 0.08
    TRACK_WIDTH = 0.45

    def __init__(
        self, 
        prim_path: str, 
        robot_index: int, 
        name: str = "Dingo", 
        position: Tuple[float, float, float] = (0.0, 0.0, 0.15)
    ):
        self.prim_path = prim_path
        self.name = f"{name}_{robot_index}"
        self.cfg = self._create_articulation_cfg(position)
        self.articulation = Articulation(cfg=self.cfg)

    def _create_articulation_cfg(self, position: Tuple[float, float, float]) -> ArticulationCfg:
        return ArticulationCfg(
            prim_path=self.prim_path,
            spawn=UsdFileCfg(usd_path=self.USD_PATH),
            init_state=ArticulationCfg.InitialStateCfg(pos=position),
            actuators={
                "wheels": ImplicitActuatorCfg(
                    joint_names_expr=[".*wheel.*"],
                    stiffness=0.0,
                    damping=120.0,
                    effort_limit=600.0,
                )
            },
        )

    def get_position(self) -> torch.Tensor:
        return self.articulation.data.root_pos_w[0]

    def get_yaw(self) -> float:
        root_quat_w = self.articulation.data.root_quat_w[0]
        qw, qx, qy, qz = root_quat_w
        yaw = torch.atan2(2.0 * (qw * qz + qx * qy), 1.0 - 2.0 * (qy * qy + qz * qz))
        return yaw.item()

    def apply_action(self, action: torch.Tensor):
        self.articulation.set_joint_velocity_target(action)
        self.articulation.write_data_to_sim()

    def stop(self):
        num_joints = len(self.articulation.joint_names)
        zero_velocities = torch.zeros(num_joints, device=self.articulation.device)
        self.apply_action(zero_velocities)

    def get_velocity(self) -> torch.Tensor:
        root_vel = self.articulation.data.root_lin_vel_w[0, :2]
        return root_vel