"""Impedance profile generator for collision-inclusive grasp execution.

Generates per-waypoint impedance control parameters (stiffness, damping,
equilibrium pose) that enable compliant motions through collision regions.
Based on the approach in arXiv:2412.06983.
"""

import numpy as np
from dataclasses import dataclass, field
from typing import List, Optional


@dataclass
class ImpedanceWaypoint:
    """Impedance control parameters for a single waypoint."""
    desired_pose: np.ndarray         # [x,y,z,qx,qy,qz,qw] target pose
    equilibrium_pose: np.ndarray     # [x,y,z,qx,qy,qz,qw] impedance equilibrium
    stiffness: np.ndarray            # [Kx,Ky,Kz,Krx,Kry,Krz] Cartesian stiffness
    damping: np.ndarray              # [Dx,Dy,Dz,Drx,Dry,Drz] Cartesian damping
    phase: str                       # 'approach', 'contact', or 'grasp'
    collision_force: np.ndarray = field(default_factory=lambda: np.zeros(3))
    collision_torque: np.ndarray = field(default_factory=lambda: np.zeros(3))


@dataclass
class PhaseConfig:
    """Impedance parameters for a motion phase."""
    stiffness: np.ndarray   # [6,] translational + rotational
    damping_ratio: float    # 0-1, critically damped = 1.0


# Default phase configurations for UR5/UR10 + FZI Compliance Controller
DEFAULT_PHASES = {
    'approach': PhaseConfig(
        stiffness=np.array([1000.0, 1000.0, 1000.0, 50.0, 50.0, 50.0]),
        damping_ratio=0.7,
    ),
    'contact': PhaseConfig(
        stiffness=np.array([200.0, 200.0, 300.0, 10.0, 10.0, 10.0]),
        damping_ratio=0.9,
    ),
    'grasp': PhaseConfig(
        stiffness=np.array([500.0, 500.0, 500.0, 30.0, 30.0, 30.0]),
        damping_ratio=0.7,
    ),
}


class ImpedanceProfileGenerator:
    """Generates impedance control profiles for collision-inclusive trajectories.

    For each waypoint along the optimized path:
    1. Classify the motion phase (approach/contact/grasp)
    2. Set appropriate stiffness and damping
    3. Compute the equilibrium pose that compensates for expected collision forces

    The equilibrium pose offset ensures the robot moves through collision
    regions by providing a "virtual push" via the impedance controller:
        x_eq = x_desired + K^{-1} * F_collision
    """

    def __init__(
        self,
        phase_configs: Optional[dict] = None,
        contact_cost_threshold: float = 1e-6,
        grasp_phase_ratio: float = 0.15,
    ):
        """
        Args:
            phase_configs: Dict mapping phase names to PhaseConfig.
            contact_cost_threshold: Collision cost above which phase is 'contact'.
            grasp_phase_ratio: Last fraction of path classified as 'grasp'.
        """
        self.phases = phase_configs or DEFAULT_PHASES
        self.contact_threshold = contact_cost_threshold
        self.grasp_ratio = grasp_phase_ratio

    def generate_profile(
        self,
        path: List[np.ndarray],
        collision_costs: List[float],
        collision_forces: List[dict],
    ) -> List[ImpedanceWaypoint]:
        """Generate impedance waypoints for the full path.

        Args:
            path: List of (7,) poses [x,y,z,qx,qy,qz,qw].
            collision_costs: Per-waypoint collision costs from optimizer.
            collision_forces: Per-waypoint force/torque dicts from optimizer.

        Returns:
            List of ImpedanceWaypoint for each waypoint.
        """
        n = len(path)
        waypoints = []

        for i in range(n):
            phase = self.classify_phase(i, n, collision_costs[i])
            config = self.phases[phase]

            stiffness = config.stiffness.copy()
            damping = self._compute_damping(stiffness, config.damping_ratio)

            force = collision_forces[i]['force']
            torque = collision_forces[i]['torque']

            equilibrium = self.compute_equilibrium_pose(
                path[i], force, torque, stiffness
            )

            waypoints.append(ImpedanceWaypoint(
                desired_pose=path[i].copy(),
                equilibrium_pose=equilibrium,
                stiffness=stiffness,
                damping=damping,
                phase=phase,
                collision_force=force.copy(),
                collision_torque=torque.copy(),
            ))

        return waypoints

    def classify_phase(
        self, waypoint_idx: int, total_waypoints: int, collision_cost: float
    ) -> str:
        """Classify the motion phase for a waypoint.

        Args:
            waypoint_idx: Index of current waypoint.
            total_waypoints: Total number of waypoints.
            collision_cost: Collision cost at this waypoint.

        Returns:
            Phase name: 'approach', 'contact', or 'grasp'.
        """
        progress = waypoint_idx / max(total_waypoints - 1, 1)

        if progress >= (1.0 - self.grasp_ratio):
            return 'grasp'
        elif collision_cost > self.contact_threshold:
            return 'contact'
        else:
            return 'approach'

    def compute_equilibrium_pose(
        self,
        desired_pose: np.ndarray,
        collision_force: np.ndarray,
        collision_torque: np.ndarray,
        stiffness: np.ndarray,
    ) -> np.ndarray:
        """Compute impedance equilibrium pose to compensate collision forces.

        x_eq = x_desired + K^{-1} * F_collision

        The offset pushes the equilibrium beyond the desired pose so that
        the impedance controller generates motion through the collision region.

        Args:
            desired_pose: [x,y,z,qx,qy,qz,qw] desired waypoint pose.
            collision_force: (3,) estimated collision force [N].
            collision_torque: (3,) estimated collision torque [Nm].
            stiffness: (6,) [Kx,Ky,Kz,Krx,Kry,Krz].

        Returns:
            (7,) equilibrium pose [x,y,z,qx,qy,qz,qw].
        """
        eq_pose = desired_pose.copy()

        # Translational offset: delta_x = K^{-1} * F
        k_trans = stiffness[:3]
        k_trans_safe = np.maximum(k_trans, 1e-3)
        pos_offset = collision_force / k_trans_safe
        eq_pose[:3] += pos_offset

        # Rotational offset: small angle approximation
        k_rot = stiffness[3:6]
        k_rot_safe = np.maximum(k_rot, 1e-3)
        rot_offset = collision_torque / k_rot_safe

        # Apply small rotation offset to quaternion
        if np.linalg.norm(rot_offset) > 1e-8:
            eq_pose[3:7] = self._apply_angular_offset(
                desired_pose[3:7], rot_offset
            )

        return eq_pose

    @staticmethod
    def _compute_damping(stiffness: np.ndarray, ratio: float) -> np.ndarray:
        """Compute damping from stiffness using damping ratio.

        D = 2 * ratio * sqrt(K * m), assuming unit effective mass (m=1).
        """
        return 2.0 * ratio * np.sqrt(np.abs(stiffness))

    @staticmethod
    def _apply_angular_offset(
        quat: np.ndarray, angular_offset: np.ndarray
    ) -> np.ndarray:
        """Apply small angular offset to quaternion.

        Uses small-angle approximation: delta_q ≈ [delta_theta/2, 1].
        """
        angle = np.linalg.norm(angular_offset)
        if angle < 1e-10:
            return quat.copy()

        axis = angular_offset / angle
        half_angle = angle / 2.0
        dq = np.array([
            axis[0] * np.sin(half_angle),
            axis[1] * np.sin(half_angle),
            axis[2] * np.sin(half_angle),
            np.cos(half_angle),
        ])

        # Quaternion multiplication: dq * quat
        qx, qy, qz, qw = quat
        dx, dy, dz, dw = dq
        result = np.array([
            dw*qx + dx*qw + dy*qz - dz*qy,
            dw*qy - dx*qz + dy*qw + dz*qx,
            dw*qz + dx*qy - dy*qx + dz*qw,
            dw*qw - dx*qx - dy*qy - dz*qz,
        ])
        return result / np.linalg.norm(result)
