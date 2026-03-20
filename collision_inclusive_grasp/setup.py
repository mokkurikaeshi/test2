from setuptools import find_packages, setup

package_name = 'collision_inclusive_grasp'

setup(
    name=package_name,
    version='0.1.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        ('share/' + package_name + '/config', [
            'config/grasp_planner.yaml',
            'config/impedance_params.yaml',
            'config/robotiq_2f85.yaml',
        ]),
        ('share/' + package_name + '/launch', ['launch/grasp_planner.launch.py']),
    ],
    install_requires=[
        'setuptools',
        'numpy',
        'scipy',
        'trimesh',
    ],
    zip_safe=True,
    maintainer='dev',
    maintainer_email='dev@example.com',
    description='Collision-inclusive manipulation planning for occluded object grasping',
    license='MIT',
    tests_require=['pytest'],
    entry_points={
        'console_scripts': [
            'grasp_planner = collision_inclusive_grasp.grasp_planner_node:main',
        ],
    },
)
