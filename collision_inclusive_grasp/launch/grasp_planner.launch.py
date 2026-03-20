"""Launch file for collision-inclusive grasp planner."""

import os
from launch import LaunchDescription
from launch_ros.actions import Node
from ament_index_python.packages import get_package_share_directory


def generate_launch_description():
    pkg_dir = get_package_share_directory('collision_inclusive_grasp')

    grasp_planner_params = os.path.join(pkg_dir, 'config', 'grasp_planner.yaml')
    impedance_params = os.path.join(pkg_dir, 'config', 'impedance_params.yaml')

    return LaunchDescription([
        Node(
            package='collision_inclusive_grasp',
            executable='grasp_planner',
            name='grasp_planner',
            output='screen',
            parameters=[grasp_planner_params, impedance_params],
        ),
    ])
