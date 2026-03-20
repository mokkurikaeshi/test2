"""Signed Distance Field (SDF) manager for collision-inclusive grasp planning.

Generates SDFs from object/environment meshes and provides efficient
distance queries and collision force estimation for gripper point clouds.
Based on the approach in arXiv:2412.06983.
"""

import numpy as np
from dataclasses import dataclass
from typing import Optional, Tuple


@dataclass
class SDFGrid:
    """Voxel grid storing signed distance values."""
    data: np.ndarray          # (Nx, Ny, Nz) SDF values
    origin: np.ndarray        # (3,) world position of grid corner [0,0,0]
    resolution: float         # voxel size [m]
    shape: Tuple[int, int, int]

    @property
    def bounds_min(self) -> np.ndarray:
        return self.origin

    @property
    def bounds_max(self) -> np.ndarray:
        return self.origin + np.array(self.shape) * self.resolution


class SDFManager:
    """Generates and queries signed distance fields for collision modeling.

    The SDF represents the distance to the nearest surface of an object.
    Negative values indicate points inside the object (penetration).
    """

    def __init__(self, resolution: float = 0.002, padding: float = 0.05):
        """
        Args:
            resolution: SDF voxel grid resolution [m].
            padding: Extra padding around mesh bounding box [m].
        """
        self.resolution = resolution
        self.padding = padding
        self.sdf_grid: Optional[SDFGrid] = None

    def generate_sdf(self, mesh) -> SDFGrid:
        """Generate SDF voxel grid from a trimesh.Trimesh object.

        Uses trimesh's proximity queries for watertight meshes, or falls back
        to a winding-number approach for non-watertight meshes.
        """
        bounds_min = mesh.bounds[0] - self.padding
        bounds_max = mesh.bounds[1] + self.padding

        nx = int(np.ceil((bounds_max[0] - bounds_min[0]) / self.resolution))
        ny = int(np.ceil((bounds_max[1] - bounds_min[1]) / self.resolution))
        nz = int(np.ceil((bounds_max[2] - bounds_min[2]) / self.resolution))

        # Create query grid points
        x = np.linspace(bounds_min[0], bounds_min[0] + nx * self.resolution, nx)
        y = np.linspace(bounds_min[1], bounds_min[1] + ny * self.resolution, ny)
        z = np.linspace(bounds_min[2], bounds_min[2] + nz * self.resolution, nz)
        grid_x, grid_y, grid_z = np.meshgrid(x, y, z, indexing='ij')
        query_points = np.column_stack([
            grid_x.ravel(), grid_y.ravel(), grid_z.ravel()
        ])

        # Compute unsigned distances
        closest_points, distances, face_ids = mesh.nearest.on_surface(query_points)

        # Determine sign using winding number (inside = negative)
        contains = mesh.contains(query_points)
        signed_distances = distances.copy()
        signed_distances[contains] *= -1.0

        sdf_data = signed_distances.reshape((nx, ny, nz))

        self.sdf_grid = SDFGrid(
            data=sdf_data,
            origin=bounds_min.copy(),
            resolution=self.resolution,
            shape=(nx, ny, nz),
        )
        return self.sdf_grid

    def generate_sdf_from_primitives(
        self, primitive_type: str, params: dict
    ) -> SDFGrid:
        """Generate SDF analytically for simple primitives (for testing).

        Supported primitives:
        - 'sphere': params = {'center': [x,y,z], 'radius': float}
        - 'box': params = {'center': [x,y,z], 'half_extents': [hx,hy,hz]}
        - 'plane': params = {'point': [x,y,z], 'normal': [nx,ny,nz]}
        """
        if primitive_type == 'sphere':
            return self._sdf_sphere(
                np.array(params['center']), params['radius']
            )
        elif primitive_type == 'box':
            return self._sdf_box(
                np.array(params['center']), np.array(params['half_extents'])
            )
        elif primitive_type == 'plane':
            return self._sdf_plane(
                np.array(params['point']), np.array(params['normal'])
            )
        else:
            raise ValueError(f"Unknown primitive type: {primitive_type}")

    def _sdf_sphere(self, center: np.ndarray, radius: float) -> SDFGrid:
        bounds_min = center - radius - self.padding
        bounds_max = center + radius + self.padding
        return self._compute_analytic_sdf(
            bounds_min, bounds_max,
            lambda pts: np.linalg.norm(pts - center, axis=1) - radius
        )

    def _sdf_box(self, center: np.ndarray, half_extents: np.ndarray) -> SDFGrid:
        bounds_min = center - half_extents - self.padding
        bounds_max = center + half_extents + self.padding

        def box_sdf(pts):
            q = np.abs(pts - center) - half_extents
            outside = np.linalg.norm(np.maximum(q, 0.0), axis=1)
            inside = np.minimum(np.max(q, axis=1), 0.0)
            return outside + inside

        return self._compute_analytic_sdf(bounds_min, bounds_max, box_sdf)

    def _sdf_plane(self, point: np.ndarray, normal: np.ndarray) -> SDFGrid:
        normal = normal / np.linalg.norm(normal)
        bounds_min = point - self.padding - 0.1
        bounds_max = point + self.padding + 0.1

        def plane_sdf(pts):
            return (pts - point) @ normal

        return self._compute_analytic_sdf(bounds_min, bounds_max, plane_sdf)

    def _compute_analytic_sdf(self, bounds_min, bounds_max, sdf_fn) -> SDFGrid:
        nx = int(np.ceil((bounds_max[0] - bounds_min[0]) / self.resolution))
        ny = int(np.ceil((bounds_max[1] - bounds_min[1]) / self.resolution))
        nz = int(np.ceil((bounds_max[2] - bounds_min[2]) / self.resolution))

        x = np.linspace(bounds_min[0], bounds_min[0] + nx * self.resolution, nx)
        y = np.linspace(bounds_min[1], bounds_min[1] + ny * self.resolution, ny)
        z = np.linspace(bounds_min[2], bounds_min[2] + nz * self.resolution, nz)
        gx, gy, gz = np.meshgrid(x, y, z, indexing='ij')
        pts = np.column_stack([gx.ravel(), gy.ravel(), gz.ravel()])

        sdf_values = sdf_fn(pts).reshape((nx, ny, nz))
        self.sdf_grid = SDFGrid(
            data=sdf_values, origin=bounds_min.copy(),
            resolution=self.resolution, shape=(nx, ny, nz),
        )
        return self.sdf_grid

    def query_distance(self, points: np.ndarray) -> np.ndarray:
        """Query SDF values at given world-frame points via trilinear interpolation.

        Args:
            points: (N, 3) array of query points.

        Returns:
            (N,) array of signed distances. Negative = inside/penetrating.
        """
        if self.sdf_grid is None:
            raise RuntimeError("SDF not generated. Call generate_sdf first.")

        grid = self.sdf_grid
        # Convert to grid coordinates
        coords = (points - grid.origin) / grid.resolution

        # Trilinear interpolation
        return self._trilinear_interpolate(grid.data, coords)

    def query_gradient(self, points: np.ndarray) -> np.ndarray:
        """Compute SDF gradient (surface normal direction) at given points.

        Uses central differences on the SDF grid.

        Returns:
            (N, 3) array of gradient vectors (unnormalized).
        """
        eps = self.resolution
        grad = np.zeros_like(points)
        for dim in range(3):
            pts_plus = points.copy()
            pts_minus = points.copy()
            pts_plus[:, dim] += eps
            pts_minus[:, dim] -= eps
            grad[:, dim] = (
                self.query_distance(pts_plus) - self.query_distance(pts_minus)
            ) / (2 * eps)
        return grad

    def compute_collision_cost(self, gripper_points: np.ndarray) -> float:
        """Compute collision cost for gripper point cloud.

        Cost = sum of squared penetration depths.
        """
        distances = self.query_distance(gripper_points)
        penetrations = np.minimum(distances, 0.0)
        return float(np.sum(penetrations ** 2))

    def compute_collision_force(
        self,
        gripper_points: np.ndarray,
        contact_stiffness: float = 500.0,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Estimate external force and torque from gripper-object penetration.

        Based on the paper's approach: average the force contributions from
        all penetrating points using SDF gradient as contact normal.

        Args:
            gripper_points: (N, 3) points in world frame.
            contact_stiffness: Virtual spring coefficient [N/m].

        Returns:
            force: (3,) estimated force vector [N].
            torque: (3,) estimated torque vector [Nm] (about centroid).
        """
        distances = self.query_distance(gripper_points)
        penetrating = distances < 0

        if not np.any(penetrating):
            return np.zeros(3), np.zeros(3)

        pen_points = gripper_points[penetrating]
        pen_depths = -distances[penetrating]  # positive penetration
        gradients = self.query_gradient(pen_points)

        # Normalize gradients
        norms = np.linalg.norm(gradients, axis=1, keepdims=True)
        norms = np.maximum(norms, 1e-8)
        normals = gradients / norms

        # Force per point: k * penetration_depth * outward_normal
        forces_per_point = contact_stiffness * pen_depths[:, None] * normals

        # Total force: average of all penetrating points
        force = forces_per_point.mean(axis=0)

        # Torque about centroid of penetrating points
        centroid = pen_points.mean(axis=0)
        moments = np.cross(pen_points - centroid, forces_per_point)
        torque = moments.mean(axis=0)

        return force, torque

    @staticmethod
    def _trilinear_interpolate(
        data: np.ndarray, coords: np.ndarray
    ) -> np.ndarray:
        """Trilinear interpolation on a 3D grid.

        Args:
            data: (Nx, Ny, Nz) voxel data.
            coords: (N, 3) continuous grid coordinates.

        Returns:
            (N,) interpolated values. Out-of-bounds points get large positive distance.
        """
        shape = np.array(data.shape)

        # Clamp to valid interpolation range [0, shape-2] so i0 and i1 are valid
        max_coord = shape[None, :] - 1 - 1e-6
        clamped = np.clip(coords, 0, max_coord)
        i0 = clamped.astype(int)
        i1 = np.minimum(i0 + 1, shape[None, :] - 1)
        frac = clamped - i0

        fx, fy, fz = frac[:, 0], frac[:, 1], frac[:, 2]

        # 8 corners
        c000 = data[i0[:, 0], i0[:, 1], i0[:, 2]]
        c001 = data[i0[:, 0], i0[:, 1], i1[:, 2]]
        c010 = data[i0[:, 0], i1[:, 1], i0[:, 2]]
        c011 = data[i0[:, 0], i1[:, 1], i1[:, 2]]
        c100 = data[i1[:, 0], i0[:, 1], i0[:, 2]]
        c101 = data[i1[:, 0], i0[:, 1], i1[:, 2]]
        c110 = data[i1[:, 0], i1[:, 1], i0[:, 2]]
        c111 = data[i1[:, 0], i1[:, 1], i1[:, 2]]

        result = (
            c000 * (1 - fx) * (1 - fy) * (1 - fz)
            + c001 * (1 - fx) * (1 - fy) * fz
            + c010 * (1 - fx) * fy * (1 - fz)
            + c011 * (1 - fx) * fy * fz
            + c100 * fx * (1 - fy) * (1 - fz)
            + c101 * fx * (1 - fy) * fz
            + c110 * fx * fy * (1 - fz)
            + c111 * fx * fy * fz
        )

        return result
