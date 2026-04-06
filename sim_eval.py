# Copyright (c) 2022-2024, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

import argparse
from omni.isaac.lab.app import AppLauncher
parser = argparse.ArgumentParser(description="Demo on spawning different objects in multiple environments.")
parser.add_argument("--num_envs", type=int, default=1, help="Number of environments to spawn.")
parser.add_argument("--map_name", type=str, default="drop", help="Name of the map to spawn. Options: 'drop', 'ood', 'shelf', 'conveyor', 'room'.")
parser.add_argument("--num_robots", type=int, default=6, help="Number of robots to spawn.")
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()
app_launcher = AppLauncher(enable_cameras=True)
simulation_app = app_launcher.app

from omni.isaac.lab.assets import (
    AssetBaseCfg,
    RigidObjectCfg,
)
import omni.isaac.lab.sim as sim_utils
from omni.isaac.lab.scene import InteractiveScene, InteractiveSceneCfg
from omni.isaac.lab.sim import SimulationContext
from omni.isaac.lab.utils.assets import ISAACLAB_NUCLEUS_DIR, ISAAC_NUCLEUS_DIR
from omni.isaac.lab.actuators import ImplicitActuatorCfg
from omni.isaac.lab.sim import FisheyeCameraCfg, PinholeCameraCfg
from omni.isaac.lab.sensors import CameraCfg
from omni.isaac.debug_draw import _debug_draw

import os
import carb
import torch
from PIL import Image
from pathlib import Path

from heat_diffusion_planner import heat_diffusion_planner
from src.utils.robot import Dingo
from src.utils.waypoint import WaypointManager
from src.utils.controllers import PIController
from src.utils.usda_path_modifier import UsdaPathModifier, create_portable_usda_config

MAP_NAME = args_cli.map_name
NUM_ROBOTS = args_cli.num_robots

MAX_LOOKAHEAD_STEPS = 5
MIN_SPEED_FACTOR = 0.1

PROJECT_ROOT = Path(os.getcwd())
USD_SCENE_PATH = PROJECT_ROOT / "usd" / "warehouse_multi.usda"
GOAL_ASSETS_PATH = PROJECT_ROOT / "assets" / "goal_sim"
usda_modifier = UsdaPathModifier(PROJECT_ROOT)

GOAL_TOLERANCE = 0.1

GAINS = {
    "K_V": 1.0,
    "K_W": 15.0,
    "K_I_V": 0.03,
    "K_I_W": 0.1,
    "V_MAX": 2.0,
    "W_MAX": 15.0,
}

WHEEL_VELOCITY_ACTUATOR_CFG = ImplicitActuatorCfg(
    joint_names_expr=[".*wheel_joint"],
    velocity_limit=100.0,
    stiffness=0.0,
    damping=120.0,
    effort_limit=600.0,
)

class MultiObjectDropRegion6GoalSceneCfg(InteractiveSceneCfg):
    """Configuration for a multi-object drop region scene."""

    scene = AssetBaseCfg(
        prim_path="/World/scene", 
        spawn=sim_utils.UsdFileCfg(usd_path=str(USD_SCENE_PATH))
    )

    # Drop region obstacles
    obstacle1: RigidObjectCfg = RigidObjectCfg(
        prim_path="/World/envs/env_.*/Obstacle1",
        spawn=sim_utils.MultiAssetSpawnerCfg(
            assets_cfg=[
                sim_utils.CuboidCfg(
                    size=(3.6, 3.6, 0.5),
                    visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.0, 0.0, 0.0), roughness=1.0),
                    collision_props=sim_utils.CollisionPropertiesCfg(),
                ),
            ],
            random_choice=False,
            rigid_props=sim_utils.RigidBodyPropertiesCfg(
                solver_position_iteration_count=4,
                solver_velocity_iteration_count=0,
            ),
            mass_props=sim_utils.MassPropertiesCfg(mass=100.0),
        ),
        init_state=RigidObjectCfg.InitialStateCfg(pos=(-6.6, 0.6, 0.25)),
    )

    obstacle2: RigidObjectCfg = RigidObjectCfg(
        prim_path="/World/envs/env_.*/Obstacle2",
        spawn=sim_utils.MultiAssetSpawnerCfg(
            assets_cfg=[
                sim_utils.CuboidCfg(
                    size=(3.6, 3.6, 0.5),
                    visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.0, 0.0, 0.0), roughness=1.0),
                    collision_props=sim_utils.CollisionPropertiesCfg(),
                ),
            ],
            random_choice=False,
            rigid_props=sim_utils.RigidBodyPropertiesCfg(
                solver_position_iteration_count=4,
                solver_velocity_iteration_count=0,
            ),
            mass_props=sim_utils.MassPropertiesCfg(mass=100.0),
        ),
        init_state=RigidObjectCfg.InitialStateCfg(pos=(0.6, 0.6, 0.25)),
    )

    obstacle3: RigidObjectCfg = RigidObjectCfg(
        prim_path="/World/envs/env_.*/Obstacle3",
        spawn=sim_utils.MultiAssetSpawnerCfg(
            assets_cfg=[
                sim_utils.CuboidCfg(
                    size=(3.6, 3.6, 0.5),
                    visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.0, 0.0, 0.0), roughness=1.0),
                    collision_props=sim_utils.CollisionPropertiesCfg(),
                ),
            ],
            random_choice=False,
            rigid_props=sim_utils.RigidBodyPropertiesCfg(
                solver_position_iteration_count=4,
                solver_velocity_iteration_count=0,
            ),
            mass_props=sim_utils.MassPropertiesCfg(mass=100.0),
        ),
        init_state=RigidObjectCfg.InitialStateCfg(pos=(0.6, -6.6, 0.25)),
    )

    obstacle4: RigidObjectCfg = RigidObjectCfg(
        prim_path="/World/envs/env_.*/Obstacle4",
        spawn=sim_utils.MultiAssetSpawnerCfg(
            assets_cfg=[
                sim_utils.CuboidCfg(
                    size=(3.6, 3.6, 0.5),
                    visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.0, 0.0, 0.0), roughness=1.0),
                    collision_props=sim_utils.CollisionPropertiesCfg(),
                ),
            ],
            random_choice=False,
            rigid_props=sim_utils.RigidBodyPropertiesCfg(
                solver_position_iteration_count=4,
                solver_velocity_iteration_count=0,
            ),
            mass_props=sim_utils.MassPropertiesCfg(mass=100.0),
        ),
        init_state=RigidObjectCfg.InitialStateCfg(pos=(-6.6, -6.6, 0.25)),
    )

    # Goal objects
    mapleleaf = create_portable_usda_config(
        prim_path="/World/envs/env_.*/mapleleaf",
        original_usda_path=GOAL_ASSETS_PATH / "mapleleaf_goal.usda",
        modifier=usda_modifier,
        scale=(1.125, 1.125, 0.001),
        init_pos=(3.6, 3.6, 0.001),
        verify_assets=True
    )

    bluecup = create_portable_usda_config(
        prim_path="/World/envs/env_.*/bluecup",
        original_usda_path=GOAL_ASSETS_PATH / "bluecup_goal.usda",
        modifier=usda_modifier,
        scale=(1.125, 1.125, 0.001),
        init_pos=(-3.0, -3.0, 0.001),
        verify_assets=True
    )

    lightbulb = create_portable_usda_config(
        prim_path="/World/envs/env_.*/lightbulb",
        original_usda_path=GOAL_ASSETS_PATH / "lightbulb_goal.usda",
        modifier=usda_modifier,
        scale=(1.125, 1.125, 0.001),
        init_pos=(-3.0, 3.6, 0.001),
        verify_assets=True
    )

    green_apple = create_portable_usda_config(
        prim_path="/World/envs/env_.*/green_apple",
        original_usda_path=GOAL_ASSETS_PATH / "apple_goal.usda",
        modifier=usda_modifier,
        scale=(1.125, 1.125, 0.001),
        init_pos=(-3, -9.6, 0.001),
        verify_assets=True
    )

    green_apple2 = create_portable_usda_config(
        prim_path="/World/envs/env_.*/green_apple2",
        original_usda_path=GOAL_ASSETS_PATH / "apple_goal.usda",
        modifier=usda_modifier,
        scale=(1.125, 1.125, 0.001),
        init_pos=(-9.6, 3.6, 0.001),
        verify_assets=True
    )

    clock = create_portable_usda_config(
        prim_path="/World/envs/env_.*/clock",
        original_usda_path=GOAL_ASSETS_PATH / "clock_goal.usda",
        modifier=usda_modifier,
        scale=(1.125, 1.125, 0.001),
        init_pos=(-9.6, -9.6, 0.001),
        verify_assets=True
    )

    # Cameras
    top_down_camera: CameraCfg = CameraCfg(
        prim_path="/World/envs/env_.*/TopDownCamera",
        offset=CameraCfg.OffsetCfg(
            pos=(-3.0, -3.0, 150.0),
            rot=(0.0, 1.0, 0.0, 0.0),
            convention="ros"
        ),
        spawn=PinholeCameraCfg(
            focal_length=150.0,
            horizontal_aperture=18.0,
            vertical_aperture=18.0,
            clipping_range=(100.0, 1000.0),
        ),
        width=512,
        height=512,
        data_types=["rgb"],
    )

    top_down_camera_final: CameraCfg = CameraCfg(
        prim_path="/World/envs/env_.*/TopDownCameraFinal",
        offset=CameraCfg.OffsetCfg(
            pos=(-3.0, -3.0, 10.0),
            rot=(0.0, 1.0, 0.0, 0.0),
            convention="ros"
        ),
        spawn=PinholeCameraCfg(
            focal_length=10.0,
            horizontal_aperture=18.0,
            vertical_aperture=18.0,
            clipping_range=(1.0, 1000.0),
        ),
        width=1024,
        height=1024,
        data_types=["rgb"],
    )

class MultiObjectShelf6GoalSceneCfg(InteractiveSceneCfg):
    """Configuration for a multi-object shelf scene."""

    scene = AssetBaseCfg(
        prim_path="/World/scene",
        spawn=sim_utils.UsdFileCfg(usd_path=str(USD_SCENE_PATH))
    )

    # Shelf obstacles
    obstacle_shelf_1: RigidObjectCfg = RigidObjectCfg(
        prim_path="/World/envs/env_.*/Obstacle_shelf_1",
        spawn=sim_utils.MultiAssetSpawnerCfg(
            assets_cfg=[
                sim_utils.CuboidCfg(
                    size=(2.4, 13.5, 0.001),
                    visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.0, 0.0, 0.0), roughness=1.0),
                    collision_props=sim_utils.CollisionPropertiesCfg(),
                ),
            ],
            random_choice=False,
            rigid_props=sim_utils.RigidBodyPropertiesCfg(
                solver_position_iteration_count=4,
                solver_velocity_iteration_count=0,
            ),
            mass_props=sim_utils.MassPropertiesCfg(mass=100.0),
        ),
        init_state=RigidObjectCfg.InitialStateCfg(pos=(-6.6, -3.0, 0.001)),
    )

    obstacle_shelf_2: RigidObjectCfg = RigidObjectCfg(
        prim_path="/World/envs/env_.*/Obstacle_shelf_2",
        spawn=sim_utils.MultiAssetSpawnerCfg(
            assets_cfg=[
                sim_utils.CuboidCfg(
                    size=(2.4, 13.5, 0.001),
                    visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.0, 0.0, 0.0), roughness=1.0),
                    collision_props=sim_utils.CollisionPropertiesCfg(),
                ),
            ],
            random_choice=False,
            rigid_props=sim_utils.RigidBodyPropertiesCfg(
                solver_position_iteration_count=4,
                solver_velocity_iteration_count=0,
            ),
            mass_props=sim_utils.MassPropertiesCfg(mass=100.0),
        ),
        init_state=RigidObjectCfg.InitialStateCfg(pos=(0.6, -3.0, 0.001)),
    )

    # Goal objects
    mapleleaf = create_portable_usda_config(
        prim_path="/World/envs/env_.*/mapleleaf",
        original_usda_path=GOAL_ASSETS_PATH / "mapleleaf_goal.usda",
        modifier=usda_modifier,
        scale=(1.125, 1.125, 0.001),
        init_pos=(3.6, 3.6, 0.001),
        verify_assets=True
    )

    bluecup = create_portable_usda_config(
        prim_path="/World/envs/env_.*/bluecup",
        original_usda_path=GOAL_ASSETS_PATH / "bluecup_goal.usda",
        modifier=usda_modifier,
        scale=(1.125, 1.125, 0.001),
        init_pos=(-3.0, 3.6, 0.001),
        verify_assets=True
    )

    lightbulb = create_portable_usda_config(
        prim_path="/World/envs/env_.*/lightbulb",
        original_usda_path=GOAL_ASSETS_PATH / "lightbulb_goal.usda",
        modifier=usda_modifier,
        scale=(1.125, 1.125, 0.001),
        init_pos=(-9.6, -3, 0.001),
        verify_assets=True
    )

    apple = create_portable_usda_config(
        prim_path="/World/envs/env_.*/apple",
        original_usda_path=GOAL_ASSETS_PATH / "apple_goal.usda",
        modifier=usda_modifier,
        scale=(1.125, 1.125, 0.001),
        init_pos=(-9.6, 3.6, 0.001),
        verify_assets=True
    )

    apple2 = create_portable_usda_config(
        prim_path="/World/envs/env_.*/apple2",
        original_usda_path=GOAL_ASSETS_PATH / "apple_goal.usda",
        modifier=usda_modifier,
        scale=(1.125, 1.125, 0.001),
        init_pos=(-3.0, -9.6, 0.001),
        verify_assets=True
    )

    clock = create_portable_usda_config(
        prim_path="/World/envs/env_.*/clock",
        original_usda_path=GOAL_ASSETS_PATH / "clock_goal.usda",
        modifier=usda_modifier,
        scale=(1.125, 1.125, 0.001),
        init_pos=(3.6, -9.6, 0.001),
        verify_assets=True
    )

    # Cameras
    top_down_camera: CameraCfg = CameraCfg(
        prim_path="/World/envs/env_.*/TopDownCamera",
        offset=CameraCfg.OffsetCfg(
            pos=(-3.0, -3.0, 150.0),
            rot=(0.0, 1.0, 0.0, 0.0),
            convention="ros"
        ),
        spawn=PinholeCameraCfg(
            focal_length=150.0,
            horizontal_aperture=18.0,
            vertical_aperture=18.0,
            clipping_range=(100.0, 1000.0),
        ),
        width=512,
        height=512,
        data_types=["rgb"],
    )

    top_down_camera_final: CameraCfg = CameraCfg(
        prim_path="/World/envs/env_.*/TopDownCameraFinal",
        offset=CameraCfg.OffsetCfg(
            pos=(-3.0, -3.0, 10.0),
            rot=(0.0, 1.0, 0.0, 0.0),
            convention="ros"
        ),
        spawn=PinholeCameraCfg(
            focal_length=10.0,
            horizontal_aperture=18.0,
            vertical_aperture=18.0,
            clipping_range=(1.0, 1000.0),
        ),
        width=1024,
        height=1024,
        data_types=["rgb"],
    )

class MultiObjectConveyor6GoalSceneCfg(InteractiveSceneCfg):
    """Configuration for a multi-object conveyor scene."""

    scene = AssetBaseCfg(
        prim_path="/World/scene",
        spawn=sim_utils.UsdFileCfg(usd_path=str(USD_SCENE_PATH))
    )

    # Conveyor obstacles
    obstacle_conveyor_1: RigidObjectCfg = RigidObjectCfg(
        prim_path="/World/envs/env_.*/Obstacle_conveyor_1",
        spawn=sim_utils.MultiAssetSpawnerCfg(
            assets_cfg=[
                sim_utils.CuboidCfg(
                    size=(8.5, 1.4, 0.001),
                    visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.0, 0.0, 0.0), roughness=1.0),
                    collision_props=sim_utils.CollisionPropertiesCfg(),
                ),
            ],
            random_choice=False,
            rigid_props=sim_utils.RigidBodyPropertiesCfg(
                solver_position_iteration_count=4,
                solver_velocity_iteration_count=0,
            ),
            mass_props=sim_utils.MassPropertiesCfg(mass=100.0),
        ),
        init_state=RigidObjectCfg.InitialStateCfg(pos=(-3.0, -3.0, 0.001)),
    )

    obstacle_conveyor_2: RigidObjectCfg = RigidObjectCfg(
        prim_path="/World/envs/env_.*/Obstacle_conveyor_2",
        spawn=sim_utils.MultiAssetSpawnerCfg(
            assets_cfg=[
                sim_utils.CuboidCfg(
                    size=(10.4, 1.4, 0.001),
                    visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.0, 0.0, 0.0), roughness=1.0),
                    collision_props=sim_utils.CollisionPropertiesCfg(),
                ),
            ],
            random_choice=False,
            rigid_props=sim_utils.RigidBodyPropertiesCfg(
                solver_position_iteration_count=4,
                solver_velocity_iteration_count=0,
            ),
            mass_props=sim_utils.MassPropertiesCfg(mass=100.0),
        ),
        init_state=RigidObjectCfg.InitialStateCfg(pos=(-3.0, 1.5, 0.001)),
    )

    obstacle_conveyor_3: RigidObjectCfg = RigidObjectCfg(
        prim_path="/World/envs/env_.*/Obstacle_conveyor_3",
        spawn=sim_utils.MultiAssetSpawnerCfg(
            assets_cfg=[
                sim_utils.CuboidCfg(
                    size=(10.4, 1.4, 0.001),
                    visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.0, 0.0, 0.0), roughness=1.0),
                    collision_props=sim_utils.CollisionPropertiesCfg(),
                ),
            ],
            random_choice=False,
            rigid_props=sim_utils.RigidBodyPropertiesCfg(
                solver_position_iteration_count=4,
                solver_velocity_iteration_count=0,
            ),
            mass_props=sim_utils.MassPropertiesCfg(mass=100.0),
        ),
        init_state=RigidObjectCfg.InitialStateCfg(pos=(-3.0, -7.5, 0.001)),
    )

    # Goal objects
    mapleleaf = create_portable_usda_config(
        prim_path="/World/envs/env_.*/mapleleaf",
        original_usda_path=GOAL_ASSETS_PATH / "mapleleaf_goal.usda",
        modifier=usda_modifier,
        scale=(1.125, 1.125, 0.001),
        init_pos=(3.6, 3.6, 0.001),
        verify_assets=True
    )

    bluecup = create_portable_usda_config(
        prim_path="/World/envs/env_.*/bluecup",
        original_usda_path=GOAL_ASSETS_PATH / "bluecup_goal.usda",
        modifier=usda_modifier,
        scale=(1.125, 1.125, 0.001),
        init_pos=(-3.0, -9.6, 0.001),
        verify_assets=True
    )

    lightbulb = create_portable_usda_config(
        prim_path="/World/envs/env_.*/lightbulb",
        original_usda_path=GOAL_ASSETS_PATH / "lightbulb_goal.usda",
        modifier=usda_modifier,
        scale=(1.125, 1.125, 0.001),
        init_pos=(-9.6, -3, 0.001),
        verify_assets=True
    )

    apple = create_portable_usda_config(
        prim_path="/World/envs/env_.*/apple",
        original_usda_path=GOAL_ASSETS_PATH / "apple_goal.usda",
        modifier=usda_modifier,
        scale=(1.125, 1.125, 0.001),
        init_pos=(-9.6, 3.6, 0.001),
        verify_assets=True
    )

    apple2 = create_portable_usda_config(
        prim_path="/World/envs/env_.*/apple2",
        original_usda_path=GOAL_ASSETS_PATH / "apple_goal.usda",
        modifier=usda_modifier,
        scale=(1.125, 1.125, 0.001),
        init_pos=(-3.0, -5, 0.001),
        verify_assets=True
    )

    clock = create_portable_usda_config(
        prim_path="/World/envs/env_.*/clock",
        original_usda_path=GOAL_ASSETS_PATH / "clock_goal.usda",
        modifier=usda_modifier,
        scale=(1.125, 1.125, 0.001),
        init_pos=(3.6, -9.6, 0.001),
        verify_assets=True
    )

    # Cameras
    top_down_camera: CameraCfg = CameraCfg(
        prim_path="/World/envs/env_.*/TopDownCamera",
        offset=CameraCfg.OffsetCfg(
            pos=(-3.0, -3.0, 150.0),
            rot=(0.0, 1.0, 0.0, 0.0),
            convention="ros"
        ),
        spawn=PinholeCameraCfg(
            focal_length=150.0,
            horizontal_aperture=18.0,
            vertical_aperture=18.0,
            clipping_range=(100.0, 1000.0),
        ),
        width=512,
        height=512,
        data_types=["rgb"],
    )

    top_down_camera_final: CameraCfg = CameraCfg(
        prim_path="/World/envs/env_.*/TopDownCameraFinal",
        offset=CameraCfg.OffsetCfg(
            pos=(-3.0, -3.0, 10.0),
            rot=(0.0, 1.0, 0.0, 0.0),
            convention="ros"
        ),
        spawn=PinholeCameraCfg(
            focal_length=10.0,
            horizontal_aperture=18.0,
            vertical_aperture=18.0,
            clipping_range=(1.0, 1000.0),
        ),
        width=1024,
        height=1024,
        data_types=["rgb"],
    )

class MultiObjectRoom6GoalSceneCfg(InteractiveSceneCfg):
    """Configuration for a multi-object room scene."""

    scene = AssetBaseCfg(
        prim_path="/World/scene",
        spawn=sim_utils.UsdFileCfg(usd_path=str(USD_SCENE_PATH))
    )

    # Room obstacles (cross-shaped partitions)
    obstacle_cross_1: RigidObjectCfg = RigidObjectCfg(
        prim_path="/World/envs/env_.*/Obstacle_cross_1",
        spawn=sim_utils.MultiAssetSpawnerCfg(
            assets_cfg=[
                sim_utils.CuboidCfg(
                    size=(12.42, 2.34, 0.001),
                    visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.0, 0.0, 0.0), roughness=1.0),
                    collision_props=sim_utils.CollisionPropertiesCfg(),
                ),
            ],
            random_choice=False,
            rigid_props=sim_utils.RigidBodyPropertiesCfg(
                solver_position_iteration_count=4,
                solver_velocity_iteration_count=0,
            ),
            mass_props=sim_utils.MassPropertiesCfg(mass=100.0),
        ),
        init_state=RigidObjectCfg.InitialStateCfg(pos=(-3.0, -3.0, 0.001)),
    )

    obstacle_cross_2: RigidObjectCfg = RigidObjectCfg(
        prim_path="/World/envs/env_.*/Obstacle_cross_2",
        spawn=sim_utils.MultiAssetSpawnerCfg(
            assets_cfg=[
                sim_utils.CuboidCfg(
                    size=(2.34, 12.42, 0.001),
                    visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.0, 0.0, 0.0), roughness=1.0),
                    collision_props=sim_utils.CollisionPropertiesCfg(),
                ),
            ],
            random_choice=False,
            rigid_props=sim_utils.RigidBodyPropertiesCfg(
                solver_position_iteration_count=4,
                solver_velocity_iteration_count=0,
            ),
            mass_props=sim_utils.MassPropertiesCfg(mass=100.0),
        ),
        init_state=RigidObjectCfg.InitialStateCfg(pos=(-3.0, -3.0, 0.001)),
    )

    # Goal objects
    mapleleaf = create_portable_usda_config(
        prim_path="/World/envs/env_.*/mapleleaf",
        original_usda_path=GOAL_ASSETS_PATH / "mapleleaf_goal.usda",
        modifier=usda_modifier,
        scale=(1.125, 1.125, 0.001),
        init_pos=(3.6, 3.6, 0.001),
        verify_assets=True
    )

    bluecup = create_portable_usda_config(
        prim_path="/World/envs/env_.*/bluecup",
        original_usda_path=GOAL_ASSETS_PATH / "bluecup_goal.usda",
        modifier=usda_modifier,
        scale=(1.125, 1.125, 0.001),
        init_pos=(1.0, 1.0, 0.001),
        verify_assets=True
    )

    lightbulb = create_portable_usda_config(
        prim_path="/World/envs/env_.*/lightbulb",
        original_usda_path=GOAL_ASSETS_PATH / "lightbulb_goal.usda",
        modifier=usda_modifier,
        scale=(1.125, 1.125, 0.001),
        init_pos=(-9.6, -9.6, 0.001),
        verify_assets=True
    )

    apple = create_portable_usda_config(
        prim_path="/World/envs/env_.*/apple",
        original_usda_path=GOAL_ASSETS_PATH / "apple_goal.usda",
        modifier=usda_modifier,
        scale=(1.125, 1.125, 0.001),
        init_pos=(-9.6, 3.6, 0.001),
        verify_assets=True
    )

    apple2 = create_portable_usda_config(
        prim_path="/World/envs/env_.*/apple2",
        original_usda_path=GOAL_ASSETS_PATH / "apple_goal.usda",
        modifier=usda_modifier,
        scale=(1.125, 1.125, 0.001),
        init_pos=(1.0, -7.0, 0.001),
        verify_assets=True
    )

    clock = create_portable_usda_config(
        prim_path="/World/envs/env_.*/clock",
        original_usda_path=GOAL_ASSETS_PATH / "clock_goal.usda",
        modifier=usda_modifier,
        scale=(1.125, 1.125, 0.001),
        init_pos=(3.6, -9.6, 0.001),
        verify_assets=True
    )

    # Cameras
    top_down_camera: CameraCfg = CameraCfg(
        prim_path="/World/envs/env_.*/TopDownCamera",
        offset=CameraCfg.OffsetCfg(
            pos=(-3.0, -3.0, 150.0),
            rot=(0.0, 1.0, 0.0, 0.0),
            convention="ros"
        ),
        spawn=PinholeCameraCfg(
            focal_length=150.0,
            horizontal_aperture=18.0,
            vertical_aperture=18.0,
            clipping_range=(100.0, 1000.0),
        ),
        width=512,
        height=512,
        data_types=["rgb"],
    )

    top_down_camera_final: CameraCfg = CameraCfg(
        prim_path="/World/envs/env_.*/TopDownCameraFinal",
        offset=CameraCfg.OffsetCfg(
            pos=(-3.0, -3.0, 10.0),
            rot=(0.0, 1.0, 0.0, 0.0),
            convention="ros"
        ),
        spawn=PinholeCameraCfg(
            focal_length=10.0,
            horizontal_aperture=18.0,
            vertical_aperture=18.0,
            clipping_range=(1.0, 1000.0),
        ),
        width=1024,
        height=1024,
        data_types=["rgb"],
    )

class MultiObjectDropRegionOOD6GoalSceneCfg(InteractiveSceneCfg):
    """Configuration for out-of-distribution drop region scene."""

    scene = AssetBaseCfg(
        prim_path="/World/scene",
        spawn=sim_utils.UsdFileCfg(usd_path=str(USD_SCENE_PATH))
    )

    # Base drop region obstacles
    obstacle1: RigidObjectCfg = RigidObjectCfg(
        prim_path="/World/envs/env_.*/Obstacle1",
        spawn=sim_utils.MultiAssetSpawnerCfg(
            assets_cfg=[
                sim_utils.CuboidCfg(
                    size=(3.6, 3.6, 0.001),
                    visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.0, 0.0, 0.0), roughness=1.0),
                    collision_props=sim_utils.CollisionPropertiesCfg(),
                ),
            ],
            random_choice=False,
            rigid_props=sim_utils.RigidBodyPropertiesCfg(
                solver_position_iteration_count=4,
                solver_velocity_iteration_count=0,
            ),
            mass_props=sim_utils.MassPropertiesCfg(mass=100.0),
        ),
        init_state=RigidObjectCfg.InitialStateCfg(pos=(-6.6, 0.6, 0.001)),
    )

    obstacle2: RigidObjectCfg = RigidObjectCfg(
        prim_path="/World/envs/env_.*/Obstacle2",
        spawn=sim_utils.MultiAssetSpawnerCfg(
            assets_cfg=[
                sim_utils.CuboidCfg(
                    size=(3.6, 3.6, 0.001),
                    visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.0, 0.0, 0.0), roughness=1.0),
                    collision_props=sim_utils.CollisionPropertiesCfg(),
                ),
            ],
            random_choice=False,
            rigid_props=sim_utils.RigidBodyPropertiesCfg(
                solver_position_iteration_count=4,
                solver_velocity_iteration_count=0,
            ),
            mass_props=sim_utils.MassPropertiesCfg(mass=100.0),
        ),
        init_state=RigidObjectCfg.InitialStateCfg(pos=(0.6, 0.6, 0.001)),
    )

    obstacle3: RigidObjectCfg = RigidObjectCfg(
        prim_path="/World/envs/env_.*/Obstacle3",
        spawn=sim_utils.MultiAssetSpawnerCfg(
            assets_cfg=[
                sim_utils.CuboidCfg(
                    size=(3.6, 3.6, 0.001),
                    visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.0, 0.0, 0.0), roughness=1.0),
                    collision_props=sim_utils.CollisionPropertiesCfg(),
                ),
            ],
            random_choice=False,
            rigid_props=sim_utils.RigidBodyPropertiesCfg(
                solver_position_iteration_count=4,
                solver_velocity_iteration_count=0,
            ),
            mass_props=sim_utils.MassPropertiesCfg(mass=100.0),
        ),
        init_state=RigidObjectCfg.InitialStateCfg(pos=(0.6, -6.6, 0.001)),
    )

    obstacle4: RigidObjectCfg = RigidObjectCfg(
        prim_path="/World/envs/env_.*/Obstacle4",
        spawn=sim_utils.MultiAssetSpawnerCfg(
            assets_cfg=[
                sim_utils.CuboidCfg(
                    size=(3.6, 3.6, 0.001),
                    visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.0, 0.0, 0.0), roughness=1.0),
                    collision_props=sim_utils.CollisionPropertiesCfg(),
                ),
            ],
            random_choice=False,
            rigid_props=sim_utils.RigidBodyPropertiesCfg(
                solver_position_iteration_count=4,
                solver_velocity_iteration_count=0,
            ),
            mass_props=sim_utils.MassPropertiesCfg(mass=100.0),
        ),
        init_state=RigidObjectCfg.InitialStateCfg(pos=(-6.6, -6.6, 0.001)),
    )

    # Additional OOD obstacles
    obstacle5: RigidObjectCfg = RigidObjectCfg(
        prim_path="/World/envs/env_.*/Obstacle5",
        spawn=sim_utils.MultiAssetSpawnerCfg(
            assets_cfg=[
                sim_utils.CuboidCfg(
                    size=(6.0, 3.6, 0.001),
                    visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.0, 0.0, 0.0), roughness=1.0),
                    collision_props=sim_utils.CollisionPropertiesCfg(),
                ),
            ],
            random_choice=False,
            rigid_props=sim_utils.RigidBodyPropertiesCfg(
                solver_position_iteration_count=4,
                solver_velocity_iteration_count=0,
            ),
            mass_props=sim_utils.MassPropertiesCfg(mass=100.0),
        ),
        init_state=RigidObjectCfg.InitialStateCfg(pos=(-3.6, -6.6, 0.001)),
    )

    obstacle6: RigidObjectCfg = RigidObjectCfg(
        prim_path="/World/envs/env_.*/Obstacle6",
        spawn=sim_utils.MultiAssetSpawnerCfg(
            assets_cfg=[
                sim_utils.CuboidCfg(
                    size=(3.6, 5.35, 0.001),
                    visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.0, 0.0, 0.0), roughness=1.0),
                    collision_props=sim_utils.CollisionPropertiesCfg(),
                ),
            ],
            random_choice=False,
            rigid_props=sim_utils.RigidBodyPropertiesCfg(
                solver_position_iteration_count=4,
                solver_velocity_iteration_count=0,
            ),
            mass_props=sim_utils.MassPropertiesCfg(mass=100.0),
        ),
        init_state=RigidObjectCfg.InitialStateCfg(pos=(-6.6, -9.3, 0.001)),
    )

    obstacle7: RigidObjectCfg = RigidObjectCfg(
        prim_path="/World/envs/env_.*/Obstacle7",
        spawn=sim_utils.MultiAssetSpawnerCfg(
            assets_cfg=[
                sim_utils.CuboidCfg(
                    size=(3.6, 5.35, 0.001),
                    visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.0, 0.0, 0.0), roughness=1.0),
                    collision_props=sim_utils.CollisionPropertiesCfg(),
                ),
            ],
            random_choice=False,
            rigid_props=sim_utils.RigidBodyPropertiesCfg(
                solver_position_iteration_count=4,
                solver_velocity_iteration_count=0,
            ),
            mass_props=sim_utils.MassPropertiesCfg(mass=100.0),
        ),
        init_state=RigidObjectCfg.InitialStateCfg(pos=(0.6, -9.3, 0.001)),
    )

    # Goal objects
    mapleleaf = create_portable_usda_config(
        prim_path="/World/envs/env_.*/mapleleaf",
        original_usda_path=GOAL_ASSETS_PATH / "mapleleaf_goal.usda",
        modifier=usda_modifier,
        scale=(1.125, 1.125, 0.001),
        init_pos=(3.6, 3.6, 0.001),
        verify_assets=True
    )

    bluecup = create_portable_usda_config(
        prim_path="/World/envs/env_.*/bluecup",
        original_usda_path=GOAL_ASSETS_PATH / "bluecup_goal.usda",
        modifier=usda_modifier,
        scale=(1.125, 1.125, 0.001),
        init_pos=(-3.0, -3.0, 0.001),
        verify_assets=True
    )

    lightbulb = create_portable_usda_config(
        prim_path="/World/envs/env_.*/lightbulb",
        original_usda_path=GOAL_ASSETS_PATH / "lightbulb_goal.usda",
        modifier=usda_modifier,
        scale=(1.125, 1.125, 0.001),
        init_pos=(-3.0, 3.6, 0.001),
        verify_assets=True
    )

    green_apple = create_portable_usda_config(
        prim_path="/World/envs/env_.*/green_apple",
        original_usda_path=GOAL_ASSETS_PATH / "apple_goal.usda",
        modifier=usda_modifier,
        scale=(1.125, 1.125, 0.001),
        init_pos=(-3, -9.6, 0.001),
        verify_assets=True
    )

    green_apple2 = create_portable_usda_config(
        prim_path="/World/envs/env_.*/green_apple2",
        original_usda_path=GOAL_ASSETS_PATH / "apple_goal.usda",
        modifier=usda_modifier,
        scale=(1.125, 1.125, 0.001),
        init_pos=(-9.6, 3.6, 0.001),
        verify_assets=True
    )

    clock = create_portable_usda_config(
        prim_path="/World/envs/env_.*/clock",
        original_usda_path=GOAL_ASSETS_PATH / "clock_goal.usda",
        modifier=usda_modifier,
        scale=(1.125, 1.125, 0.001),
        init_pos=(-9.6, -9.6, 0.001),
        verify_assets=True
    )

    # Cameras
    top_down_camera: CameraCfg = CameraCfg(
        prim_path="/World/envs/env_.*/TopDownCamera",
        offset=CameraCfg.OffsetCfg(
            pos=(-3.0, -3.0, 150.0),
            rot=(0.0, 1.0, 0.0, 0.0),
            convention="ros"
        ),
        spawn=PinholeCameraCfg(
            focal_length=150.0,
            horizontal_aperture=18.0,
            vertical_aperture=18.0,
            clipping_range=(100.0, 1000.0),
        ),
        width=512,
        height=512,
        data_types=["rgb"],
    )

    top_down_camera_final: CameraCfg = CameraCfg(
        prim_path="/World/envs/env_.*/TopDownCameraFinal",
        offset=CameraCfg.OffsetCfg(
            pos=(-3.0, -3.0, 10.0),
            rot=(0.0, 1.0, 0.0, 0.0),
            convention="ros"
        ),
        spawn=PinholeCameraCfg(
            focal_length=10.0,
            horizontal_aperture=18.0,
            vertical_aperture=18.0,
            clipping_range=(1.0, 1000.0),
        ),
        width=1024,
        height=1024,
        data_types=["rgb"],
    )

def main():
    SCENE_CONFIG_MAP = {
        ("drop", 6): MultiObjectDropRegion6GoalSceneCfg,
        ("ood", 6): MultiObjectDropRegionOOD6GoalSceneCfg,
        ("shelf", 6): MultiObjectShelf6GoalSceneCfg,
        ("conveyor", 6): MultiObjectConveyor6GoalSceneCfg,
        ("room", 6): MultiObjectRoom6GoalSceneCfg,
    }
    
    config_key = (MAP_NAME, NUM_ROBOTS)
    if config_key not in SCENE_CONFIG_MAP:
        raise ValueError(
            f"Invalid configuration: map_name='{MAP_NAME}', num_robots={NUM_ROBOTS}. "
            f"Valid combinations are: {list(SCENE_CONFIG_MAP.keys())}"
        )
    
    print(f"\n{'='*60}")
    print(f"  SIMULATION CONFIGURATION")
    print(f"{'='*60}")
    print(f"  Map Name:      {MAP_NAME}")
    print(f"  Num Robots:    {NUM_ROBOTS}")
    print(f"{'='*60}\n")

    sim_cfg = sim_utils.SimulationCfg(dt=1.0 / 120.0, device=args_cli.device)
    sim = SimulationContext(sim_cfg)
    sim.set_camera_view(eye=[8.0, 0.0, 8.0], target=[0.0, 0.0, 0.0])

    SceneConfigClass = SCENE_CONFIG_MAP[config_key]
    scene_cfg = SceneConfigClass(num_envs=args_cli.num_envs, env_spacing=2.0)
    scene = InteractiveScene(scene_cfg)
    
    camera = scene["top_down_camera"]
    camera_final = scene["top_down_camera_final"]

    number_of_robots_to_spawn = NUM_ROBOTS
    robots = []
    waypoint_managers = []
    print("[INFO]: Scene setup complete...")
    
    for i in range(number_of_robots_to_spawn):
        robot_prim_path = f"/World/Dingo_{i}"
        robot = Dingo(
            prim_path=robot_prim_path,
            robot_index=i,
            position=((i+1) * 30.0, 3.0, 0.02),
        )
        robots.append(robot)
    sim.reset()
    
    controllers = []
    for i in range(number_of_robots_to_spawn):
        robot = robots[i]

        dof_names = robot.articulation.joint_names
        num_dof = len(dof_names)
        left_wheel_indices = [j for j, name in enumerate(dof_names) if "left" in name]
        right_wheel_indices = [j for j, name in enumerate(dof_names) if "right" in name]
        
        controller = PIController(
            num_dof=num_dof,
            wheel_radius=Dingo.WHEEL_RADIUS,
            track_width=Dingo.TRACK_WIDTH,
            left_wheel_indices=left_wheel_indices,
            right_wheel_indices=right_wheel_indices,
            gains=GAINS,
            device=sim_cfg.device,
        )

        controllers.append(controller)
        controller.initialize()
    
    draw = _debug_draw.acquire_debug_draw_interface()
    path_history = [[] for _ in range(number_of_robots_to_spawn)]

    path_colors = [
        (0.2, 0.6, 1.0, 1.0),  # Blue
        (1.0, 0.6, 0.2, 1.0),  # Orange
        (0.2, 1.0, 0.6, 1.0),  # Teal/Cyan
        (1.0, 1.0, 1.0, 1.0),  # White
        (0.8, 0.3, 1.0, 1.0),  # Purple
        (1.0, 0.2, 0.2, 1.0),  # Red
    ]

    sim_dt = sim.get_physics_dt()
    count = 0
    setup_count = 0
    all_missions_complete = False
    finished = False
    
    project_root = os.path.join(os.path.dirname(os.path.abspath('__file__')))
    config_path = os.path.join(project_root, "src", "configs", "heat_diffusion.yaml")
    model_path = f"./assets/pt_file/{MAP_NAME}/{NUM_ROBOTS}goal.pt"
    background_image_path = "./image/top_down_view_scene.png"
    
    if not os.path.exists(model_path):
        raise FileNotFoundError(
            f"Model checkpoint not found at: {model_path}\n"
            f"Please ensure the checkpoint file exists for map '{MAP_NAME}' with {NUM_ROBOTS} robots."
        )
    
    print("[INFO]: Starting main simulation loop...")
    while simulation_app.is_running():
        all_robots_finished = True
        
        # Initial scene reset and image capture
        if count % 50 == 0 and count < 200:
            scene.reset()
            
            top_down_image_tensor = camera.data.output["rgb"][..., :3]
            image_tensor_for_resize = top_down_image_tensor.permute(0, 3, 1, 2)
            image_tensor_for_resize = image_tensor_for_resize.permute(0, 2, 3, 1)
            
            image_to_save = image_tensor_for_resize[0]
            image_np = image_to_save.byte().cpu().numpy()
            pil_image = Image.fromarray(image_np, 'RGB')

            os.makedirs("./image", exist_ok=True)
            image_save_path = f"./image/top_down_view_scene.png"
            pil_image.save(image_save_path)

        if count >= 200 and finished == False:
            if setup_count == 0:
                planner = heat_diffusion_planner(
                    config_path=config_path,
                    background_img_path=background_image_path,
                    model_path=model_path,
                    num_robots=NUM_ROBOTS,
                    map_name=MAP_NAME,
                    assets_path="assets/goal_imgs"
                )

                seed = 42
                output_dir = Path(f"test_sim/results/{MAP_NAME}_{NUM_ROBOTS}robots")
                traj = planner.run_once(seed, output_dir / f"seed_{seed}")
                starts, scaled_traj = planner.scaler(traj, 2, 18, -3, -3)
                print("[INFO]: Setup trajectory planning complete...")
                
                for i in range(number_of_robots_to_spawn):
                    scaled_traj_i = scaled_traj[i]
                    waypoint_manager = WaypointManager(
                        waypoints=scaled_traj_i,
                        device=sim_cfg.device,
                        goal_tolerance=GOAL_TOLERANCE,
                        robot_index=i,
                    )
                    waypoint_managers.append(waypoint_manager)

                for i in range(number_of_robots_to_spawn):
                    robot = robots[i]
                    start_pos_xy = torch.tensor(starts[i], device=sim.device, dtype=torch.float32)
                    first_waypoint_xy = torch.tensor(scaled_traj[i][0], device=sim.device, dtype=torch.float32)

                    direction_vector = first_waypoint_xy - start_pos_xy
                    yaw_angle = torch.atan2(direction_vector[1], direction_vector[0])

                    quat_w = torch.cos(yaw_angle / 2.0)
                    quat_z = torch.sin(yaw_angle / 2.0)
                    orientation_quat = torch.tensor([quat_w, 0.0, 0.0, quat_z], device=sim.device)

                    root_state = robot.articulation.data.default_root_state.clone()
                    root_state[0, 0:3] = torch.tensor([start_pos_xy[0], start_pos_xy[1], 0.02], device=sim.device)
                    root_state[0, 3:7] = orientation_quat
                    root_state[0, 7:13] = 0.0
                    robot.articulation.write_root_state_to_sim(root_state)

                    scene.reset()
                setup_count = 1

            elif setup_count == 1 and not all_missions_complete:
                min_waypoint_index = min([wpm.get_current_index() for wpm in waypoint_managers])
                max_allowed_index = min_waypoint_index + MAX_LOOKAHEAD_STEPS
                all_missions_done = all([wpm.is_mission_complete() for wpm in waypoint_managers])

                if all_missions_done:
                    all_missions_complete = True
                    print("All robots have reached their final destinations!")

                    top_down_image_tensor = camera.data.output["rgb"][..., :3]
                    image_tensor_for_resize = top_down_image_tensor.permute(0, 3, 1, 2)
                    image_tensor_for_resize = image_tensor_for_resize.permute(0, 2, 3, 1)
                    
                    image_to_save = image_tensor_for_resize[0]
                    image_np = image_to_save.byte().cpu().numpy()
                    pil_image = Image.fromarray(image_np, 'RGB')

                    image_save_path = f"./image/{MAP_NAME}_{NUM_ROBOTS}robots_finished.png"
                    pil_image.save(image_save_path)
                    print(f"Final image saved to: {image_save_path}")

                    for i in range(number_of_robots_to_spawn):
                        start_pos = starts[i]
                        color = path_colors[i % len(path_colors)]
                        point = carb.Float3(start_pos[0], start_pos[1], 0.05)
                        rgba = carb.Float4(color[0], color[1], color[2], 1.0)
                        draw.draw_points([point], [rgba], [40.0])

                    finished = True
                else:
                    for i in range(number_of_robots_to_spawn):
                        robot = robots[i]
                        waypoint_manager = waypoint_managers[i]
                        controller = controllers[i]

                        robot.articulation.update(sim.get_physics_dt())
                        robot_pos = robot.get_position()
                        robot_yaw = robot.get_yaw()

                        if count % 10 == 0:
                            path_history[i].append(tuple(robot_pos.cpu().numpy().tolist()))

                        if waypoint_manager.is_mission_complete():
                            robot.stop()
                            continue
                        
                        current_index = waypoint_manager.get_current_index()

                        if current_index >= max_allowed_index:
                            robot.stop()
                            continue

                        if waypoint_manager.has_reached_current_target(robot_pos[:2]):
                            advanced = waypoint_manager.advance_waypoint()
                            
                            if waypoint_manager.is_mission_complete():
                                robot.stop()
                                print(f"[Robot {i}] Reached final destination!")
                                continue
                            elif advanced:
                                print(f"[Robot {i}] Advanced to waypoint {waypoint_manager.get_current_index()}")

                        robots_at_same_waypoint = []
                        for j in range(number_of_robots_to_spawn):
                            other_wpm = waypoint_managers[j]
                            if (not other_wpm.is_mission_complete() and 
                                other_wpm.get_current_index() == current_index):
                                
                                other_robot = robots[j]
                                other_pos = other_robot.get_position()
                                dist_to_target = other_wpm.get_distance_to_target(
                                    other_pos, current_index
                                )
                                robots_at_same_waypoint.append({
                                    'index': j,
                                    'distance': dist_to_target
                                })

                        if len(robots_at_same_waypoint) > 0:
                            max_dist = max([r['distance'] for r in robots_at_same_waypoint])
                            my_dist = waypoint_manager.get_distance_to_target(robot_pos, current_index)

                            if max_dist > 1e-4:
                                speed_ratio = my_dist / max_dist
                                speed_ratio = max(speed_ratio, MIN_SPEED_FACTOR)
                            else:
                                speed_ratio = 1.0
                        else:
                            speed_ratio = 1.0
                        
                        adjusted_v_max = GAINS['V_MAX'] * speed_ratio
                        target_pos = waypoint_manager.get_current_target()
                        action = controller.compute_action(
                            robot_position=robot_pos[:2],
                            robot_yaw=robot_yaw,
                            target_position=target_pos,
                            dt=sim.get_physics_dt(),
                            adjusted_v_max=adjusted_v_max
                        )
                        robot.apply_action(action)

                    draw.clear_lines()
                    draw.clear_points()
                    for i, path in enumerate(path_history):
                        if len(path) > 1:
                            step = 4 
                            optimized_path = path[::step]
                            if optimized_path[-1] != path[-1]:
                                optimized_path.append(path[-1])
                                
                            if len(optimized_path) > 1:
                                z_offset = i * 0.02 

                                shifted_path = []
                                for p in optimized_path:
                                    new_p = [p[0], p[1], p[2] + z_offset] 
                                    shifted_path.append(new_p)

                                start_points = shifted_path[:-1]
                                end_points = shifted_path[1:]

                                num_items = len(start_points)
                                color = path_colors[i % len(path_colors)]
                                
                                list_colors = [color] * num_items
                                list_sizes = [10.0] * num_items

                                draw.draw_lines(start_points, end_points, list_colors, list_sizes)

                                point_sizes = [10.0] * len(shifted_path)
                                point_colors = [color] * len(shifted_path)
                                draw.draw_points(shifted_path, point_colors, point_sizes)

        elif finished == True:
            if setup_count == 1:
                setup_count = 2

            for i in range(number_of_robots_to_spawn):
                robot = robots[i]
                robot.stop()

        scene.write_data_to_sim()
        sim.step()
        count += 1
        scene.update(sim_dt)

if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print(f"An error occurred: {e}")
        import traceback
        traceback.print_exc()
    finally:
        simulation_app.close()

