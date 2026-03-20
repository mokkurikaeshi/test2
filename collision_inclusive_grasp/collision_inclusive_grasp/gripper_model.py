"""Gripper geometry model for collision-inclusive grasp planning.

Represents the gripper shape as a point cloud for efficient SDF-based
collision queries. Supports Robotiq 2F-85 and simple parametric grippers.
"""

import numpy as np
from dataclasses import dataclass
from typing import Optional


@dataclass
class GripperParams:
    """Parametric parallel-jaw gripper dimensions."""
    finger_length: float = 0.040  # [m]
    finger_width: float = 0.020
    finger_thickness: float = 0.004
    base_width: float = 0.085  # max opening
    base_depth: float = 0.030
    base_height: float = 0.020


class GripperModel:
    """Gripper shape represented as a point cloud for SDF queries.

    The gripper frame is at the center between fingertips when fully closed,
    with Z pointing along the approach direction (into the grasp),
    Y along the finger opening direction, and X perpendicular.
    """

    def __init__(
        self,
        num_points: int = 500,
        mesh_path: Optional[str] = None,
        params: Optional[GripperParams] = None,
    ):
        self.num_points = num_points
        self.params = params or GripperParams()

        if mesh_path is not None:
            self._load_from_mesh(mesh_path)
        else:
            self._generate_parametric()

    def _load_from_mesh(self, mesh_path: str) -> None:
        """Load gripper geometry from a mesh file."""
        import trimesh
        self.mesh = trimesh.load(mesh_path)
        self.base_points = self.mesh.sample(self.num_points)

    def _generate_parametric(self) -> None:
        """Generate point cloud from parametric gripper dimensions.

        Creates a simple parallel-jaw gripper with two rectangular fingers
        and a base plate, at opening=0 (fully closed).
        """
        p = self.params
        points = []

        # Points per component (proportional to surface area)
        n_per_finger = self.num_points * 2 // 5
        n_base = self.num_points - 2 * n_per_finger

        # Left finger (positive Y side)
        left = self._sample_box(
            center=np.array([0.0, p.finger_thickness / 2, -p.finger_length / 2]),
            half_extents=np.array([p.finger_width / 2, p.finger_thickness / 2, p.finger_length / 2]),
            n=n_per_finger,
        )
        points.append(left)

        # Right finger (negative Y side)
        right = self._sample_box(
            center=np.array([0.0, -p.finger_thickness / 2, -p.finger_length / 2]),
            half_extents=np.array([p.finger_width / 2, p.finger_thickness / 2, p.finger_length / 2]),
            n=n_per_finger,
        )
        points.append(right)

        # Base plate
        base = self._sample_box(
            center=np.array([0.0, 0.0, p.base_depth / 2]),
            half_extents=np.array([p.base_width / 2, p.base_height / 2, p.base_depth / 2]),
            n=n_base,
        )
        points.append(base)

        self.base_points = np.vstack(points)

    @staticmethod
    def _sample_box(center: np.ndarray, half_extents: np.ndarray, n: int) -> np.ndarray:
        """Sample points uniformly on the surface of a box."""
        # Surface areas of each face pair
        areas = np.array([
            half_extents[1] * half_extents[2],  # YZ faces
            half_extents[0] * half_extents[2],  # XZ faces
            half_extents[0] * half_extents[1],  # XY faces
        ])
        total = 2 * areas.sum()
        probs = 2 * areas / total

        points = []
        rng = np.random.default_rng(42)
        face_assignments = rng.choice(3, size=n, p=probs)

        for face_idx in range(3):
            mask = face_assignments == face_idx
            count = mask.sum()
            if count == 0:
                continue

            # Random position on the face
            dims = [d for d in range(3) if d != face_idx]
            pts = np.zeros((count, 3))
            pts[:, dims[0]] = rng.uniform(-half_extents[dims[0]], half_extents[dims[0]], count)
            pts[:, dims[1]] = rng.uniform(-half_extents[dims[1]], half_extents[dims[1]], count)
            # Randomly pick positive or negative face
            signs = rng.choice([-1, 1], size=count)
            pts[:, face_idx] = signs * half_extents[face_idx]
            pts += center
            points.append(pts)

        return np.vstack(points) if points else np.zeros((0, 3))

    def get_transformed_points(self, pose: np.ndarray, opening: float = 0.0) -> np.ndarray:
        """Get gripper point cloud transformed to the given pose and opening.

        Args:
            pose: [x, y, z, qx, qy, qz, qw] gripper pose in world frame.
            opening: Gripper opening width [m]. 0 = closed, max = base_width.

        Returns:
            (N, 3) array of point positions in world frame.
        """
        points = self._apply_opening(self.base_points.copy(), opening)
        R = self._quat_to_rotation(pose[3:7])
        t = pose[0:3]
        return (R @ points.T).T + t

    def _apply_opening(self, points: np.ndarray, opening: float) -> np.ndarray:
        """Shift finger points outward by half the opening distance."""
        half_open = opening / 2.0
        p = self.params
        # Left finger points: Y > 0 region near the finger
        left_mask = points[:, 2] < 0  # finger region (negative Z)
        left_finger = left_mask & (points[:, 1] > 0)
        right_finger = left_mask & (points[:, 1] < 0)
        points[left_finger, 1] += half_open
        points[right_finger, 1] -= half_open
        return points

    @staticmethod
    def _quat_to_rotation(q: np.ndarray) -> np.ndarray:
        """Convert quaternion [qx, qy, qz, qw] to 3x3 rotation matrix."""
        qx, qy, qz, qw = q
        return np.array([
            [1 - 2*(qy*qy + qz*qz), 2*(qx*qy - qz*qw), 2*(qx*qz + qy*qw)],
            [2*(qx*qy + qz*qw), 1 - 2*(qx*qx + qz*qz), 2*(qy*qz - qx*qw)],
            [2*(qx*qz - qy*qw), 2*(qy*qz + qx*qw), 1 - 2*(qx*qx + qy*qy)],
        ])
