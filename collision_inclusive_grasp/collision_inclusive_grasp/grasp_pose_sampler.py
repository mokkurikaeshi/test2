"""Grasp pose sampler for collision-inclusive manipulation.

Generates candidate grasp poses for parallel-jaw grippers, considering
occluded objects that may require contact-rich approach strategies.
"""

import numpy as np
from typing import List, Tuple, Optional

from .sdf_manager import SDFManager
from .gripper_model import GripperModel


class GraspPoseSampler:
    """Samples and ranks candidate grasp poses for a target object.

    Generates antipodal grasp candidates and evaluates them based on:
    - Grasp quality (force closure approximation)
    - Collision path feasibility
    - Approach direction accessibility
    """

    def __init__(
        self,
        gripper_model: GripperModel,
        num_samples: int = 100,
        approach_distance: float = 0.10,
    ):
        self.gripper = gripper_model
        self.num_samples = num_samples
        self.approach_distance = approach_distance

    def sample_antipodal_grasps(
        self,
        object_center: np.ndarray,
        object_radius: float,
        num_samples: Optional[int] = None,
    ) -> List[np.ndarray]:
        """Sample grasp poses around an object center.

        Generates grasps by sampling approach directions on a hemisphere
        and placing the gripper at the appropriate distance.

        Args:
            object_center: (3,) center of the target object.
            object_radius: Approximate object radius for grasp distance.
            num_samples: Number of candidates. Uses self.num_samples if None.

        Returns:
            List of (7,) poses [x,y,z,qx,qy,qz,qw].
        """
        n = num_samples or self.num_samples
        rng = np.random.default_rng(0)
        candidates = []

        for _ in range(n):
            # Sample approach direction on upper hemisphere
            theta = rng.uniform(0, 2 * np.pi)
            phi = rng.uniform(0, np.pi / 2)  # upper hemisphere

            approach_dir = np.array([
                np.sin(phi) * np.cos(theta),
                np.sin(phi) * np.sin(theta),
                -np.cos(phi),  # pointing downward
            ])

            # Sample rotation around approach axis
            roll = rng.uniform(0, np.pi)

            # Gripper position: offset from object center along approach direction
            grasp_depth = object_radius * 0.5
            position = object_center - approach_dir * grasp_depth

            # Build rotation matrix: Z = approach direction
            z_axis = approach_dir / np.linalg.norm(approach_dir)
            # Choose Y axis perpendicular to Z (finger opening direction)
            up = np.array([0, 0, 1])
            if abs(np.dot(z_axis, up)) > 0.99:
                up = np.array([1, 0, 0])
            y_axis = np.cross(z_axis, up)
            y_axis = y_axis / np.linalg.norm(y_axis)
            x_axis = np.cross(y_axis, z_axis)

            # Apply roll rotation around Z
            cos_r, sin_r = np.cos(roll), np.sin(roll)
            x_rot = cos_r * x_axis + sin_r * y_axis
            y_rot = -sin_r * x_axis + cos_r * y_axis

            R = np.column_stack([x_rot, y_rot, z_axis])
            quat = self._rotation_to_quat(R)

            candidates.append(np.concatenate([position, quat]))

        return candidates

    def sample_table_scoop_grasps(
        self,
        object_center: np.ndarray,
        table_height: float,
        num_samples: Optional[int] = None,
    ) -> List[np.ndarray]:
        """Sample scoop-grasp poses for flat objects on a table.

        This is a common scenario from the paper: the gripper must
        contact the table surface to scoop up a flat object.

        Args:
            object_center: (3,) object center position.
            table_height: Z height of the table surface.
            num_samples: Number of candidates.

        Returns:
            List of (7,) grasp poses.
        """
        n = num_samples or self.num_samples
        rng = np.random.default_rng(1)
        candidates = []

        for _ in range(n):
            # Approach from the side at a shallow angle
            angle = rng.uniform(0, 2 * np.pi)
            tilt = rng.uniform(np.radians(5), np.radians(30))

            # Direction from side, tilted slightly downward
            dx = np.cos(angle) * np.cos(tilt)
            dy = np.sin(angle) * np.cos(tilt)
            dz = -np.sin(tilt)
            approach = np.array([dx, dy, dz])

            # Position: fingertip at table height + small offset
            finger_offset = 0.002  # slight penetration for scoop
            position = object_center.copy()
            position[2] = table_height + finger_offset
            position[:2] -= approach[:2] * 0.01  # slight offset from center

            z_axis = approach / np.linalg.norm(approach)
            up = np.array([0, 0, 1])
            y_axis = np.cross(z_axis, up)
            if np.linalg.norm(y_axis) < 1e-6:
                y_axis = np.array([0, 1, 0])
            y_axis = y_axis / np.linalg.norm(y_axis)
            x_axis = np.cross(y_axis, z_axis)

            R = np.column_stack([x_axis, y_axis, z_axis])
            quat = self._rotation_to_quat(R)
            candidates.append(np.concatenate([position, quat]))

        return candidates

    def rank_grasps(
        self,
        candidates: List[np.ndarray],
        sdf_manager: SDFManager,
        gripper_opening: float = 0.04,
        approach_clearance_weight: float = 1.0,
        collision_cost_weight: float = 0.5,
    ) -> List[Tuple[float, np.ndarray]]:
        """Rank grasp candidates by quality score.

        Scoring considers:
        - Collision cost at grasp pose (lower is better, but some is ok)
        - Approach path clearance (how much of the approach is collision-free)

        Args:
            candidates: List of (7,) grasp poses.
            sdf_manager: SDF for the scene.
            gripper_opening: Opening width for evaluation.
            approach_clearance_weight: Weight for approach clearance score.
            collision_cost_weight: Weight for collision cost at grasp pose.

        Returns:
            List of (score, pose) sorted by score (lower is better).
        """
        scored = []
        for pose in candidates:
            # Collision cost at grasp pose
            points = self.gripper.get_transformed_points(pose, gripper_opening)
            grasp_collision = sdf_manager.compute_collision_cost(points)

            # Approach clearance: check a few points along approach direction
            approach_dir = self._get_approach_direction(pose)
            approach_score = 0.0
            for t in np.linspace(0.02, self.approach_distance, 5):
                check_pose = pose.copy()
                check_pose[:3] -= approach_dir * t
                check_points = self.gripper.get_transformed_points(
                    check_pose, gripper_opening
                )
                cost = sdf_manager.compute_collision_cost(check_points)
                approach_score += cost

            total_score = (
                collision_cost_weight * grasp_collision
                + approach_clearance_weight * approach_score
            )
            scored.append((total_score, pose))

        scored.sort(key=lambda x: x[0])
        return scored

    def compute_approach_pose(
        self, grasp_pose: np.ndarray, distance: Optional[float] = None
    ) -> np.ndarray:
        """Compute the pre-grasp approach pose by pulling back along Z axis.

        Args:
            grasp_pose: (7,) target grasp pose.
            distance: Approach distance. Uses self.approach_distance if None.

        Returns:
            (7,) approach pose.
        """
        d = distance or self.approach_distance
        approach_dir = self._get_approach_direction(grasp_pose)
        approach_pose = grasp_pose.copy()
        approach_pose[:3] -= approach_dir * d
        return approach_pose

    def _get_approach_direction(self, pose: np.ndarray) -> np.ndarray:
        """Get the gripper approach direction (Z axis) from pose quaternion."""
        R = self._quat_to_rotation(pose[3:7])
        return R[:, 2]  # Z column

    @staticmethod
    def _rotation_to_quat(R: np.ndarray) -> np.ndarray:
        """Convert 3x3 rotation matrix to quaternion [qx,qy,qz,qw]."""
        trace = R[0, 0] + R[1, 1] + R[2, 2]
        if trace > 0:
            s = 0.5 / np.sqrt(trace + 1.0)
            w = 0.25 / s
            x = (R[2, 1] - R[1, 2]) * s
            y = (R[0, 2] - R[2, 0]) * s
            z = (R[1, 0] - R[0, 1]) * s
        elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
            s = 2.0 * np.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2])
            w = (R[2, 1] - R[1, 2]) / s
            x = 0.25 * s
            y = (R[0, 1] + R[1, 0]) / s
            z = (R[0, 2] + R[2, 0]) / s
        elif R[1, 1] > R[2, 2]:
            s = 2.0 * np.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2])
            w = (R[0, 2] - R[2, 0]) / s
            x = (R[0, 1] + R[1, 0]) / s
            y = 0.25 * s
            z = (R[1, 2] + R[2, 1]) / s
        else:
            s = 2.0 * np.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1])
            w = (R[1, 0] - R[0, 1]) / s
            x = (R[0, 2] + R[2, 0]) / s
            y = (R[1, 2] + R[2, 1]) / s
            z = 0.25 * s
        q = np.array([x, y, z, w])
        return q / np.linalg.norm(q)

    @staticmethod
    def _quat_to_rotation(q: np.ndarray) -> np.ndarray:
        """Convert quaternion [qx,qy,qz,qw] to 3x3 rotation matrix."""
        qx, qy, qz, qw = q
        return np.array([
            [1 - 2*(qy*qy + qz*qz), 2*(qx*qy - qz*qw), 2*(qx*qz + qy*qw)],
            [2*(qx*qy + qz*qw), 1 - 2*(qx*qx + qz*qz), 2*(qy*qz - qx*qw)],
            [2*(qx*qz - qy*qw), 2*(qy*qz + qx*qw), 1 - 2*(qx*qx + qy*qy)],
        ])
