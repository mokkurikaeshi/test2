"""Tests for SDFManager — SDF generation, distance queries, collision forces."""

import numpy as np
import pytest
from collision_inclusive_grasp.sdf_manager import SDFManager


class TestSDFSphere:
    """Test SDF generation and queries for a sphere primitive."""

    def setup_method(self):
        self.sdf = SDFManager(resolution=0.005, padding=0.05)
        self.center = np.array([0.0, 0.0, 0.0])
        self.radius = 0.05
        self.sdf.generate_sdf_from_primitives(
            'sphere', {'center': self.center.tolist(), 'radius': self.radius}
        )

    def test_outside_point(self):
        """Points outside the sphere should have positive distance."""
        points = np.array([[0.1, 0.0, 0.0]])
        dists = self.sdf.query_distance(points)
        expected = 0.1 - self.radius  # 0.05
        assert dists[0] == pytest.approx(expected, abs=0.01)

    def test_inside_point(self):
        """Points inside the sphere should have negative distance."""
        points = np.array([[0.02, 0.0, 0.0]])
        dists = self.sdf.query_distance(points)
        expected = 0.02 - self.radius  # -0.03
        assert dists[0] < 0
        assert dists[0] == pytest.approx(expected, abs=0.01)

    def test_surface_point(self):
        """Points on the surface should have ~zero distance."""
        points = np.array([[self.radius, 0.0, 0.0]])
        dists = self.sdf.query_distance(points)
        assert abs(dists[0]) < 0.01

    def test_center_point(self):
        """Center of sphere should have distance = -radius."""
        points = np.array([[0.0, 0.0, 0.0]])
        dists = self.sdf.query_distance(points)
        assert dists[0] == pytest.approx(-self.radius, abs=0.01)


class TestSDFBox:
    """Test SDF for a box primitive."""

    def setup_method(self):
        self.sdf = SDFManager(resolution=0.005, padding=0.05)
        self.center = np.array([0.0, 0.0, 0.0])
        self.half_extents = np.array([0.05, 0.03, 0.02])
        self.sdf.generate_sdf_from_primitives(
            'box', {
                'center': self.center.tolist(),
                'half_extents': self.half_extents.tolist(),
            }
        )

    def test_outside_point(self):
        points = np.array([[0.1, 0.0, 0.0]])
        dists = self.sdf.query_distance(points)
        expected = 0.1 - 0.05  # 0.05
        assert dists[0] == pytest.approx(expected, abs=0.01)

    def test_inside_point(self):
        points = np.array([[0.0, 0.0, 0.0]])
        dists = self.sdf.query_distance(points)
        assert dists[0] < 0  # inside the box


class TestSDFPlane:
    """Test SDF for a plane (half-space)."""

    def setup_method(self):
        self.sdf = SDFManager(resolution=0.005, padding=0.05)
        self.sdf.generate_sdf_from_primitives(
            'plane', {
                'point': [0.0, 0.0, 0.0],
                'normal': [0.0, 0.0, 1.0],
            }
        )

    def test_above_plane(self):
        points = np.array([[0.0, 0.0, 0.03]])
        dists = self.sdf.query_distance(points)
        assert dists[0] == pytest.approx(0.03, abs=0.01)

    def test_below_plane(self):
        points = np.array([[0.0, 0.0, -0.03]])
        dists = self.sdf.query_distance(points)
        assert dists[0] == pytest.approx(-0.03, abs=0.01)


class TestCollisionCost:
    """Test collision cost and force computation."""

    def setup_method(self):
        self.sdf = SDFManager(resolution=0.005, padding=0.05)
        self.sdf.generate_sdf_from_primitives(
            'sphere', {'center': [0.0, 0.0, 0.0], 'radius': 0.05}
        )

    def test_no_collision(self):
        """Points far outside should have zero collision cost."""
        points = np.array([[0.2, 0.0, 0.0], [0.0, 0.2, 0.0]])
        cost = self.sdf.compute_collision_cost(points)
        assert cost == pytest.approx(0.0, abs=1e-6)

    def test_collision_positive_cost(self):
        """Points inside should produce positive collision cost."""
        points = np.array([[0.0, 0.0, 0.0], [0.02, 0.0, 0.0]])
        cost = self.sdf.compute_collision_cost(points)
        assert cost > 0

    def test_collision_force_direction(self):
        """Collision force should point outward from the object."""
        # Point inside sphere, slightly off-center in +X direction
        points = np.array([[0.02, 0.0, 0.0]])
        force, _ = self.sdf.compute_collision_force(points, contact_stiffness=500.0)
        # Force should be in +X direction (outward from center)
        assert force[0] > 0

    def test_no_penetration_no_force(self):
        """No penetration should result in zero force."""
        points = np.array([[0.1, 0.0, 0.0]])
        force, torque = self.sdf.compute_collision_force(points)
        np.testing.assert_allclose(force, 0.0, atol=1e-6)
        np.testing.assert_allclose(torque, 0.0, atol=1e-6)


class TestGradient:
    """Test SDF gradient computation."""

    def test_sphere_gradient(self):
        sdf = SDFManager(resolution=0.005, padding=0.05)
        sdf.generate_sdf_from_primitives(
            'sphere', {'center': [0.0, 0.0, 0.0], 'radius': 0.05}
        )
        # Gradient at a point on +X axis should point in +X direction
        points = np.array([[0.03, 0.0, 0.0]])
        grad = sdf.query_gradient(points)
        # Normalize
        grad_norm = grad[0] / np.linalg.norm(grad[0])
        assert grad_norm[0] == pytest.approx(1.0, abs=0.2)
        assert abs(grad_norm[1]) < 0.2
        assert abs(grad_norm[2]) < 0.2
