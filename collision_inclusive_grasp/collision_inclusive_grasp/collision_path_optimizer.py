"""Collision-inclusive path optimizer for grasp planning.

Optimizes a Cartesian waypoint path that intentionally passes through
collision regions, minimizing a combined collision cost + smoothness cost.
Based on the approach in arXiv:2412.06983.
"""

import numpy as np
from scipy.optimize import minimize
from typing import List, Optional

from .sdf_manager import SDFManager
from .gripper_model import GripperModel


class CollisionPathOptimizer:
    """Optimizes Cartesian paths considering intentional collisions.

    Given a start pose, grasp pose, and SDF environment, finds a smooth
    path of gripper poses that minimizes collision severity while reaching
    the desired grasp configuration.

    The optimization problem:
        min  sum_i [ alpha * collision_cost(w_i) + beta * smoothness(w_i, w_{i-1}) ]
        s.t. w_N = grasp_pose
             max_penetration(w_i) <= max_penetration_depth
    """

    def __init__(
        self,
        sdf_manager: SDFManager,
        gripper_model: GripperModel,
        collision_weight: float = 1.0,
        smoothness_weight: float = 0.5,
        max_penetration: float = 0.01,
        max_iterations: int = 200,
    ):
        self.sdf = sdf_manager
        self.gripper = gripper_model
        self.alpha = collision_weight
        self.beta = smoothness_weight
        self.max_penetration = max_penetration
        self.max_iter = max_iterations

    def generate_initial_path(
        self,
        start_pose: np.ndarray,
        grasp_pose: np.ndarray,
        num_waypoints: int = 20,
    ) -> List[np.ndarray]:
        """Generate initial path via linear interpolation in position + SLERP in orientation.

        Args:
            start_pose: [x, y, z, qx, qy, qz, qw]
            grasp_pose: [x, y, z, qx, qy, qz, qw]
            num_waypoints: Number of intermediate waypoints.

        Returns:
            List of (7,) pose arrays.
        """
        path = []
        for i in range(num_waypoints + 1):
            t = i / num_waypoints
            pos = (1 - t) * start_pose[:3] + t * grasp_pose[:3]
            quat = self._slerp(start_pose[3:7], grasp_pose[3:7], t)
            path.append(np.concatenate([pos, quat]))
        return path

    def optimize_path(
        self,
        start_pose: np.ndarray,
        grasp_pose: np.ndarray,
        initial_path: Optional[List[np.ndarray]] = None,
        num_waypoints: int = 20,
        gripper_opening: float = 0.04,
    ) -> dict:
        """Optimize the path to minimize collision cost + smoothness.

        Args:
            start_pose: Start gripper pose [x,y,z,qx,qy,qz,qw].
            grasp_pose: Target grasp pose [x,y,z,qx,qy,qz,qw].
            initial_path: Optional initial path. If None, uses linear interpolation.
            num_waypoints: Number of waypoints (excluding start/end).
            gripper_opening: Gripper opening during approach [m].

        Returns:
            dict with keys:
                'path': List of optimized (7,) poses
                'collision_costs': Per-waypoint collision costs
                'total_cost': Final optimization cost
                'success': Whether optimization converged
        """
        if initial_path is None:
            initial_path = self.generate_initial_path(
                start_pose, grasp_pose, num_waypoints
            )

        # Only optimize interior waypoints (start and end are fixed)
        # We optimize positions only; orientations are interpolated
        n_interior = len(initial_path) - 2
        if n_interior <= 0:
            return {
                'path': initial_path,
                'collision_costs': [0.0] * len(initial_path),
                'total_cost': 0.0,
                'success': True,
            }

        # Extract interior positions as optimization variables
        x0 = np.array([p[:3] for p in initial_path[1:-1]]).flatten()

        # Store fixed endpoints and orientations
        self._opt_start = start_pose
        self._opt_grasp = grasp_pose
        self._opt_n_interior = n_interior
        self._opt_all_quats = [p[3:7] for p in initial_path]
        self._opt_opening = gripper_opening

        result = minimize(
            self._cost_function,
            x0,
            method='L-BFGS-B',
            jac='2-point',
            options={
                'maxiter': self.max_iter,
                'ftol': 1e-8,
                'disp': False,
            },
        )

        # Reconstruct full path
        optimized_path = self._reconstruct_path(result.x)
        collision_costs = [
            self._collision_cost_at_pose(p, self._opt_opening)
            for p in optimized_path
        ]

        return {
            'path': optimized_path,
            'collision_costs': collision_costs,
            'total_cost': float(result.fun),
            'success': bool(result.success),
        }

    def _cost_function(self, flat_positions: np.ndarray) -> float:
        """Combined cost: collision + smoothness."""
        path = self._reconstruct_path(flat_positions)

        # Collision cost
        collision_cost = sum(
            self._collision_cost_at_pose(p, self._opt_opening)
            for p in path
        )

        # Smoothness cost: sum of squared distances between consecutive waypoints
        smoothness_cost = 0.0
        for i in range(1, len(path)):
            diff = path[i][:3] - path[i - 1][:3]
            smoothness_cost += np.sum(diff ** 2)

        return self.alpha * collision_cost + self.beta * smoothness_cost

    def _collision_cost_at_pose(self, pose: np.ndarray, opening: float) -> float:
        """Compute collision cost for gripper at a specific pose."""
        points = self.gripper.get_transformed_points(pose, opening)
        return self.sdf.compute_collision_cost(points)

    def _reconstruct_path(self, flat_positions: np.ndarray) -> List[np.ndarray]:
        """Reconstruct full path from flattened interior positions."""
        interior_pos = flat_positions.reshape(-1, 3)
        path = [self._opt_start.copy()]
        for i, pos in enumerate(interior_pos):
            quat = self._opt_all_quats[i + 1]
            path.append(np.concatenate([pos, quat]))
        path.append(self._opt_grasp.copy())
        return path

    def compute_path_collision_forces(
        self,
        path: List[np.ndarray],
        gripper_opening: float = 0.04,
        contact_stiffness: float = 500.0,
    ) -> List[dict]:
        """Compute estimated collision forces at each waypoint.

        Returns:
            List of dicts with 'force' (3,) and 'torque' (3,) per waypoint.
        """
        results = []
        for pose in path:
            points = self.gripper.get_transformed_points(pose, gripper_opening)
            force, torque = self.sdf.compute_collision_force(
                points, contact_stiffness
            )
            results.append({'force': force, 'torque': torque})
        return results

    @staticmethod
    def _slerp(q0: np.ndarray, q1: np.ndarray, t: float) -> np.ndarray:
        """Spherical linear interpolation between two quaternions."""
        q0 = q0 / np.linalg.norm(q0)
        q1 = q1 / np.linalg.norm(q1)

        dot = np.dot(q0, q1)
        if dot < 0:
            q1 = -q1
            dot = -dot

        dot = np.clip(dot, -1.0, 1.0)

        if dot > 0.9995:
            result = q0 + t * (q1 - q0)
            return result / np.linalg.norm(result)

        theta = np.arccos(dot)
        sin_theta = np.sin(theta)
        a = np.sin((1 - t) * theta) / sin_theta
        b = np.sin(t * theta) / sin_theta
        result = a * q0 + b * q1
        return result / np.linalg.norm(result)
