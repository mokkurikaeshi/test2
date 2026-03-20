"""Tests for ImpedanceProfileGenerator — phase classification and equilibrium pose."""

import numpy as np
import pytest
from collision_inclusive_grasp.impedance_profile import (
    ImpedanceProfileGenerator,
    DEFAULT_PHASES,
)


class TestPhaseClassification:
    """Test motion phase classification logic."""

    def setup_method(self):
        self.gen = ImpedanceProfileGenerator()

    def test_approach_phase(self):
        """Zero collision cost early in path -> approach."""
        phase = self.gen.classify_phase(0, 20, 0.0)
        assert phase == 'approach'

    def test_contact_phase(self):
        """Non-zero collision cost in middle of path -> contact."""
        phase = self.gen.classify_phase(10, 20, 0.001)
        assert phase == 'contact'

    def test_grasp_phase(self):
        """Last portion of path -> grasp regardless of collision cost."""
        phase = self.gen.classify_phase(19, 20, 0.0)
        assert phase == 'grasp'

    def test_grasp_phase_boundary(self):
        """Boundary of grasp phase ratio."""
        gen = ImpedanceProfileGenerator(grasp_phase_ratio=0.2)
        # 80% of 20 = waypoint 16 is the boundary
        phase_before = gen.classify_phase(15, 20, 0.0)
        phase_at = gen.classify_phase(16, 20, 0.0)
        assert phase_before == 'approach'
        assert phase_at == 'grasp'


class TestEquilibriumPose:
    """Test equilibrium pose computation."""

    def setup_method(self):
        self.gen = ImpedanceProfileGenerator()

    def test_no_force_no_offset(self):
        """Zero collision force -> equilibrium = desired pose."""
        pose = np.array([1.0, 2.0, 3.0, 0.0, 0.0, 0.0, 1.0])
        force = np.zeros(3)
        torque = np.zeros(3)
        stiffness = np.array([1000.0, 1000.0, 1000.0, 50.0, 50.0, 50.0])
        eq = self.gen.compute_equilibrium_pose(pose, force, torque, stiffness)
        np.testing.assert_allclose(eq, pose, atol=1e-8)

    def test_force_creates_offset(self):
        """Positive collision force should shift equilibrium."""
        pose = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0])
        force = np.array([100.0, 0.0, 0.0])
        torque = np.zeros(3)
        stiffness = np.array([500.0, 500.0, 500.0, 50.0, 50.0, 50.0])
        eq = self.gen.compute_equilibrium_pose(pose, force, torque, stiffness)
        # x_eq = 0 + 100/500 = 0.2
        assert eq[0] == pytest.approx(0.2, abs=1e-6)
        assert eq[1] == pytest.approx(0.0, abs=1e-6)
        assert eq[2] == pytest.approx(0.0, abs=1e-6)

    def test_torque_rotates_quaternion(self):
        """Non-zero collision torque should rotate the equilibrium quaternion."""
        pose = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0])
        force = np.zeros(3)
        torque = np.array([5.0, 0.0, 0.0])
        stiffness = np.array([500.0, 500.0, 500.0, 50.0, 50.0, 50.0])
        eq = self.gen.compute_equilibrium_pose(pose, force, torque, stiffness)
        # Quaternion should be rotated around X
        assert not np.allclose(eq[3:7], pose[3:7])
        assert np.linalg.norm(eq[3:7]) == pytest.approx(1.0, abs=1e-6)


class TestProfileGeneration:
    """Test full impedance profile generation."""

    def test_profile_length(self):
        """Profile should have same length as path."""
        gen = ImpedanceProfileGenerator()
        n = 10
        path = [np.array([i*0.01, 0, 0, 0, 0, 0, 1]) for i in range(n)]
        costs = [0.0] * n
        forces = [{'force': np.zeros(3), 'torque': np.zeros(3)} for _ in range(n)]
        profile = gen.generate_profile(path, costs, forces)
        assert len(profile) == n

    def test_profile_phases(self):
        """Profile should assign correct phases."""
        gen = ImpedanceProfileGenerator(grasp_phase_ratio=0.2)
        n = 10
        path = [np.array([i*0.01, 0, 0, 0, 0, 0, 1]) for i in range(n)]
        # Collision at waypoints 3-6
        costs = [0.0, 0.0, 0.0, 0.001, 0.002, 0.003, 0.001, 0.0, 0.0, 0.0]
        forces = [{'force': np.zeros(3), 'torque': np.zeros(3)} for _ in range(n)]
        profile = gen.generate_profile(path, costs, forces)

        # First waypoints: approach
        assert profile[0].phase == 'approach'
        # Middle with collision: contact
        assert profile[3].phase == 'contact'
        # Last waypoints: grasp (last 20% = waypoints 8, 9)
        assert profile[9].phase == 'grasp'

    def test_stiffness_varies_by_phase(self):
        """Different phases should have different stiffness values."""
        gen = ImpedanceProfileGenerator()
        approach_k = DEFAULT_PHASES['approach'].stiffness[0]
        contact_k = DEFAULT_PHASES['contact'].stiffness[0]
        assert approach_k > contact_k  # approach is stiffer

    def test_damping_positive(self):
        """All damping values should be positive."""
        gen = ImpedanceProfileGenerator()
        n = 5
        path = [np.array([i*0.01, 0, 0, 0, 0, 0, 1]) for i in range(n)]
        costs = [0.0] * n
        forces = [{'force': np.zeros(3), 'torque': np.zeros(3)} for _ in range(n)]
        profile = gen.generate_profile(path, costs, forces)
        for wp in profile:
            assert np.all(wp.damping > 0)
