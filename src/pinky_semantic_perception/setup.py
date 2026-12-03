"""Package configuration for Pinky semantic perception."""

from glob import glob
import os

from setuptools import find_packages, setup


package_name = 'pinky_semantic_perception'


setup(
    name=package_name,
    version='0.1.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        (
            'share/ament_index/resource_index/packages',
            ['resource/' + package_name],
        ),
        ('share/' + package_name, ['package.xml']),
        (
            os.path.join('share', package_name, 'launch'),
            glob(os.path.join('launch', '*launch.*')),
        ),
        (
            os.path.join('share', package_name, 'config'),
            glob(os.path.join('config', '*.yaml')),
        ),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='Pinklab',
    maintainer_email='kyung133851@pinklab.art',
    description='YOLO and lidar fusion for semantic Nav2 obstacles on Pinky.',
    license='Apache-2.0',
    tests_require=['pytest'],
    entry_points={
        'console_scripts': [
            'camera_source = '
            'pinky_semantic_perception.camera_source_node:main',
            'buzzer_alert = pinky_semantic_perception.buzzer_alert_node:main',
            'yolo_detector = pinky_semantic_perception.detector_node:main',
            'semantic_fusion = pinky_semantic_perception.fusion_node:main',
        ],
    },
)
