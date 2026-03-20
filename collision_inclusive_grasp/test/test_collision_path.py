"""Tests for CollisionPathOptimizer — path generation and optimization."""

import numpy as np
import pytest
from collision_inclusive_grasp.sdf_manager import SDFManager
from collision_inclusive_grasp.gripper_model import GripperModel
from collision_inclusive_grasp.collision_path_optimizer import CollisionPathOptimizer


class TestInitialPath:
    """Test initial path generation via linear interpolation + SLERP."""

    def setup_method(self):
        self.sdf = SDFManager(resolution=0.01, padding=0.05)
        self.sdf.generate_sdf_from_primitives(
            'sphere', {'center': [0.0, 0.0, 0.0], 'radius': 0.05}
        )
        self.gripper = GripperModel(num_points=50)
        self.optimizer = CollisionPathOptimizer(
            self.sdf, self.gripper, max_iterations=10
        )

    def test_path_length(self):
        """Initial path should have correct number of waypoints."""
        start = np.array([0.2, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0])
        goal = np.array([0.06, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0])
        path = self.optimizer.generate_initial_path(start, goal, num_waypoints=10)
        assert len(path) == 11  # 10 + 1 (inclusive endpoints)

    def test_path_endpoints(self):
        """Path endpoints should match start and goal."""
        start = np.array([0.2, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0])
        goal = np.array([0.06, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0])
        path = self.optimizer.generate_initial_path(start, goal, num_waypoints=10)
        np.testing.assert_allclose(path[0][:3], start[:3], atol=1e-10)
        np.testing.assert_allclose(path[-1][:3], goal[:3], atol=1e-10)

    def test_quaternion_normalization(self):
        """All quaternions in path should be unit quaternions."""
        start = np.array([0.2, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0])
        goal = np.array([0.06, 0.0, 0.0, 0.707, 0.0, 0.0, 0.707])
        path = self.optimizer.generate_initial_path(start, goal, num_waypoints=10)
        for pose in path:
            quat_norm = np.linalg.norm(pose[3:7])
            assert quat_norm == pytest.approx(1.0, abs=1e-6)


class TestPathOptimization:
    """Test collision-inclusive path optimization."""

    def setup_method(self):
        self.sdf = SDFManager(resolution=0.01, padding=0.05)
        self.sdf.generate_sdf_from_primitives(
            'sphere', {'center': [0.0, 0.0, 0.0], 'radius': 0.05}
        )
        self.gripper = GripperModel(num_points=50)
        self.optimizer = CollisionPathOptimizer(
            self.sdf, self.gripper,
            collision_weight=1.0,
            smoothness_weight=0.5,
            max_iterations=50,
        )

    def test_optimization_returns_result(self):
        """Optimization should return a valid result dict."""
        start = np.array([0.2, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0])
        goal = np.array([0.08, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0])
        result = self.optimizer.optimize_path(
            start, goal, num_waypoints=5, gripper_opening=0.04
        )
        assert 'path' in result
        assert 'collision_costs' in result
        assert 'total_cost' in result
        assert 'success' in result
        # num_waypoints=5 -> initial path has 6 points (5+1 inclusive)
        # start + 4 interior + end = 6
        assert len(result['path']) == 6

    def test_endpoints_preserved(self):
        """Start and end poses should not change during optimization."""
        start = np.array([0.2, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0])
        goal = np.array([0.08, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0])
        result = self.optimizer.optimize_path(
            start, goal, num_waypoints=5, gripper_opening=0.04
        )
        np.testing.assert_allclose(result['path'][0][:3], start[:3], atol=1e-6)
        np.testing.assert_allclose(result['path'][-1][:3], goal[:3], atol=1e-6)

    def test_collision_free_path_low_cost(self):
        """Path that avoids collisions should have near-zero collision cost."""
        # Both start and goal far from sphere
        start = np.array([0.3, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0])
        goal = np.array([0.2, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0])
        result = self.optimizer.optimize_path(
            start, goal, num_waypoints=5, gripper_opening=0.02
        )
        total_collision = sum(result['collision_costs'])
        assert total_collision < 0.01


class TestCollisionForces:
    """Test collision force computation along a path."""

    def test_forces_computed(self):
        sdf = SDFManager(resolution=0.01, padding=0.05)
        sdf.generate_sdf_from_primitives(
            'sphere', {'center': [0.0, 0.0, 0.0], 'radius': 0.05}
        )
        gripper = GripperModel(num_points=50)
        optimizer = CollisionPathOptimizer(sdf, gripper, max_iterations=10)

        path = [
            np.array([0.2, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]),
            np.array([0.1, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]),
            np.array([0.06, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]),
        ]
        forces = optimizer.compute_path_collision_forces(path, gripper_opening=0.04)
        assert len(forces) == 3
        assert 'force' in forces[0]
        assert 'torque' in forces[0]


class TestSlerp:
    """Test quaternion SLERP interpolation."""

    def test_identity_slerp(self):
        """SLERP between identical quaternions should return the same."""
        q = np.array([0.0, 0.0, 0.0, 1.0])
        result = CollisionPathOptimizer._slerp(q, q, 0.5)
        np.testing.assert_allclose(result, q, atol=1e-6)

    def test_slerp_endpoints(self):
        """SLERP at t=0 and t=1 should return start and end."""
        q0 = np.array([0.0, 0.0, 0.0, 1.0])
        q1 = np.array([0.707, 0.0, 0.0, 0.707])
        q1 = q1 / np.linalg.norm(q1)
        r0 = CollisionPathOptimizer._slerp(q0, q1, 0.0)
        r1 = CollisionPathOptimizer._slerp(q0, q1, 1.0)
        np.testing.assert_allclose(r0, q0, atol=1e-6)
        np.testing.assert_allclose(np.abs(r1), np.abs(q1), atol=1e-6)
