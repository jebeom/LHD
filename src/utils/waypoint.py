import torch
from typing import List, Tuple

class WaypointManager:
    def __init__(
        self,
        waypoints: List[Tuple[float, float]],
        device: str,
        goal_tolerance: float = 0.1,
        robot_index: int = 0
    ):
        if not waypoints:
            raise ValueError("Waypoint list cannot be empty.")
        
        self.device = device
        self.goal_tolerance = goal_tolerance
        self.robot_index = robot_index
        self.waypoints = torch.tensor(waypoints, dtype=torch.float32, device=device)
        self.num_waypoints = len(waypoints)

        self.current_waypoint_index = 0
        self.mission_complete = False
        self.segment_distances = self._calculate_segment_distances()
    
    def _calculate_segment_distances(self) -> List[float]:
        distances = []
        for i in range(self.num_waypoints - 1):
            p1 = self.waypoints[i]
            p2 = self.waypoints[i + 1]
            distance = torch.norm(p2 - p1).item()
            distances.append(distance)
        distances.append(0.0)
        return distances
    
    def get_current_target(self) -> torch.Tensor:
        if self.mission_complete:
            return self.waypoints[-1]
        return self.waypoints[self.current_waypoint_index]
    
    def get_target_for_index(self, target_index: int) -> torch.Tensor:
        if target_index >= self.num_waypoints:
            return self.waypoints[-1]
        return self.waypoints[target_index]
    
    def has_reached_current_target(self, robot_position: torch.Tensor) -> bool:
        if self.mission_complete:
            return True
        
        target_pos = self.get_current_target()
        distance = torch.norm(robot_position - target_pos)
        return distance < self.goal_tolerance
    
    def has_reached_target(self, robot_position: torch.Tensor, target_index: int) -> bool:
        if target_index >= self.num_waypoints:
            return True
        
        target_pos = self.get_target_for_index(target_index)
        distance = torch.norm(robot_position[:2] - target_pos)
        return distance < self.goal_tolerance
    
    def advance_waypoint(self) -> bool:
        if self.mission_complete:
            return False
        
        self.current_waypoint_index += 1
        
        if self.current_waypoint_index >= self.num_waypoints:
            self.mission_complete = True
            print(f"[Robot {self.robot_index}] Mission complete!")
            return False
        
        return True
    
    def get_segment_distance(self, segment_index: int) -> float:
        if segment_index >= len(self.segment_distances):
            return 0.0
        return self.segment_distances[segment_index]
    
    def get_distance_to_target(self, robot_position: torch.Tensor, target_index: int) -> float:
        if target_index >= self.num_waypoints:
            target_index = self.num_waypoints - 1
        
        target_pos = self.get_target_for_index(target_index)
        distance = torch.norm(robot_position[:2] - target_pos)
        return distance.item()
    
    def is_mission_complete(self) -> bool:
        return self.mission_complete
    
    def get_current_index(self) -> int:
        return self.current_waypoint_index
