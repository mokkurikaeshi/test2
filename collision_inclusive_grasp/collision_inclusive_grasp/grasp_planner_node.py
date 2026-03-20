"""ROS2 node for collision-inclusive grasp planning.

Integrates SDF management, collision-inclusive path optimization,
and impedance profile generation into a ROS2 service.
"""

import numpy as np

try:
    import rclpy
    from rclpy.node import Node
    from geometry_msgs.msg import PoseStamped, WrenchStamped
    from visualization_msgs.msg import Marker, MarkerArray
    from std_msgs.msg import ColorRGBA, Header
    HAS_ROS = True
except ImportError:
    HAS_ROS = False

from .sdf_manager import SDFManager
from .gripper_model import GripperModel, GripperParams
from .collision_path_optimizer import CollisionPathOptimizer
from .impedance_profile import ImpedanceProfileGenerator
from .grasp_pose_sampler import GraspPoseSampler


class GraspPlannerNode:
    """Collision-inclusive grasp planner.

    Can run as a ROS2 node or standalone for testing.
    """

    def __init__(self, config: dict = None):
        config = config or {}

        self.sdf_manager = SDFManager(
            resolution=config.get('sdf_resolution', 0.002),
            padding=config.get('sdf_padding', 0.05),
        )

        self.gripper = GripperModel(
            num_points=config.get('gripper_points', 500),
            params=GripperParams(),
        )

        self.optimizer = CollisionPathOptimizer(
            sdf_manager=self.sdf_manager,
            gripper_model=self.gripper,
            collision_weight=config.get('collision_cost_weight', 1.0),
            smoothness_weight=config.get('smoothness_weight', 0.5),
            max_penetration=config.get('max_penetration', 0.01),
            max_iterations=config.get('optimizer_max_iter', 200),
        )

        self.impedance_gen = ImpedanceProfileGenerator()

        self.sampler = GraspPoseSampler(
            gripper_model=self.gripper,
            num_samples=config.get('num_grasp_samples', 100),
        )

    def plan_grasp(
        self,
        object_mesh=None,
        object_center: np.ndarray = None,
        object_radius: float = 0.03,
        table_height: float = None,
        num_waypoints: int = 20,
        gripper_opening: float = 0.04,
    ) -> dict:
        """Plan a collision-inclusive grasp trajectory.

        Args:
            object_mesh: trimesh.Trimesh of the target object (or None for primitives).
            object_center: (3,) center of the object.
            object_radius: Approximate radius for grasp sampling.
            table_height: If set, use scoop grasp strategy for table objects.
            num_waypoints: Number of path waypoints.
            gripper_opening: Gripper opening during approach.

        Returns:
            dict with:
                'grasp_pose': Selected grasp pose
                'approach_pose': Pre-grasp approach pose
                'path': Optimized waypoint path
                'impedance_profile': Per-waypoint impedance parameters
                'collision_costs': Per-waypoint collision costs
                'success': Whether planning succeeded
        """
        if object_center is None:
            raise ValueError("object_center is required")

        # Step 1: Generate SDF
        if object_mesh is not None:
            self.sdf_manager.generate_sdf(object_mesh)
        else:
            self.sdf_manager.generate_sdf_from_primitives(
                'sphere', {'center': object_center.tolist(), 'radius': object_radius}
            )

        # Step 2: Sample grasp candidates
        if table_height is not None:
            candidates = self.sampler.sample_table_scoop_grasps(
                object_center, table_height, num_samples=50
            )
        else:
            candidates = self.sampler.sample_antipodal_grasps(
                object_center, object_radius, num_samples=50
            )

        # Step 3: Rank candidates
        ranked = self.sampler.rank_grasps(
            candidates, self.sdf_manager, gripper_opening
        )

        if not ranked:
            return {'success': False, 'reason': 'No valid grasp candidates'}

        _, best_grasp = ranked[0]

        # Step 4: Compute approach pose
        approach_pose = self.sampler.compute_approach_pose(best_grasp)

        # Step 5: Optimize path
        opt_result = self.optimizer.optimize_path(
            start_pose=approach_pose,
            grasp_pose=best_grasp,
            num_waypoints=num_waypoints,
            gripper_opening=gripper_opening,
        )

        # Step 6: Compute collision forces along path
        collision_forces = self.optimizer.compute_path_collision_forces(
            opt_result['path'], gripper_opening
        )

        # Step 7: Generate impedance profile
        impedance_profile = self.impedance_gen.generate_profile(
            opt_result['path'],
            opt_result['collision_costs'],
            collision_forces,
        )

        return {
            'grasp_pose': best_grasp,
            'approach_pose': approach_pose,
            'path': opt_result['path'],
            'impedance_profile': impedance_profile,
            'collision_costs': opt_result['collision_costs'],
            'total_cost': opt_result['total_cost'],
            'success': opt_result['success'],
        }


class GraspPlannerROS2Node(GraspPlannerNode):
    """ROS2-wrapped grasp planner node."""

    def __init__(self):
        if not HAS_ROS:
            raise RuntimeError("rclpy not available. Install ROS2 Humble.")

        self.ros_node = rclpy.create_node('grasp_planner')
        self.logger = self.ros_node.get_logger()

        # Declare and read parameters
        self.ros_node.declare_parameter('sdf_resolution', 0.002)
        self.ros_node.declare_parameter('gripper_points', 500)
        self.ros_node.declare_parameter('collision_cost_weight', 1.0)
        self.ros_node.declare_parameter('smoothness_weight', 0.5)
        self.ros_node.declare_parameter('max_penetration', 0.01)
        self.ros_node.declare_parameter('optimizer_max_iter', 200)
        self.ros_node.declare_parameter('num_grasp_samples', 100)

        config = {
            'sdf_resolution': self.ros_node.get_parameter('sdf_resolution').value,
            'gripper_points': self.ros_node.get_parameter('gripper_points').value,
            'collision_cost_weight': self.ros_node.get_parameter('collision_cost_weight').value,
            'smoothness_weight': self.ros_node.get_parameter('smoothness_weight').value,
            'max_penetration': self.ros_node.get_parameter('max_penetration').value,
            'optimizer_max_iter': self.ros_node.get_parameter('optimizer_max_iter').value,
            'num_grasp_samples': self.ros_node.get_parameter('num_grasp_samples').value,
        }
        super().__init__(config)

        # Publishers
        self.viz_pub = self.ros_node.create_publisher(
            MarkerArray, '/grasp_visualization', 10
        )
        self.equilibrium_pub = self.ros_node.create_publisher(
            PoseStamped, '/equilibrium_pose', 10
        )

        self.logger.info('Collision-inclusive grasp planner initialized')

    def publish_visualization(self, plan_result: dict, frame_id: str = 'base_link'):
        """Publish visualization markers for the grasp plan."""
        markers = MarkerArray()
        stamp = self.ros_node.get_clock().now().to_msg()

        # Path waypoints as spheres
        for i, pose in enumerate(plan_result['path']):
            m = Marker()
            m.header = Header(frame_id=frame_id, stamp=stamp)
            m.ns = 'path'
            m.id = i
            m.type = Marker.SPHERE
            m.action = Marker.ADD
            m.pose.position.x = float(pose[0])
            m.pose.position.y = float(pose[1])
            m.pose.position.z = float(pose[2])
            m.pose.orientation.x = float(pose[3])
            m.pose.orientation.y = float(pose[4])
            m.pose.orientation.z = float(pose[5])
            m.pose.orientation.w = float(pose[6])
            m.scale.x = m.scale.y = m.scale.z = 0.005

            # Color by phase
            wp = plan_result['impedance_profile'][i]
            if wp.phase == 'approach':
                m.color = ColorRGBA(r=0.0, g=1.0, b=0.0, a=0.8)
            elif wp.phase == 'contact':
                m.color = ColorRGBA(r=1.0, g=0.5, b=0.0, a=0.8)
            else:
                m.color = ColorRGBA(r=1.0, g=0.0, b=0.0, a=0.8)

            markers.markers.append(m)

        self.viz_pub.publish(markers)

    def spin(self):
        rclpy.spin(self.ros_node)

    def destroy(self):
        self.ros_node.destroy_node()


def main(args=None):
    if not HAS_ROS:
        print("ROS2 not available. Use GraspPlannerNode directly for testing.")
        return

    rclpy.init(args=args)
    node = GraspPlannerROS2Node()
    try:
        node.spin()
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
