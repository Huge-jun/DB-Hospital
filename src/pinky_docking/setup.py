from glob import glob

from setuptools import find_packages, setup


package_name = "pinky_docking"


setup(
    name=package_name,
    version="0.1.0",
    packages=find_packages(exclude=["test"]),
    data_files=[
        (
            "share/ament_index/resource_index/packages",
            ["resource/" + package_name],
        ),
        ("share/" + package_name, ["package.xml"]),
        ("share/" + package_name + "/config", glob("config/*.yaml")),
        ("share/" + package_name + "/launch", glob("launch/*launch.py")),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="pl3",
    maintainer_email="kyung133851@pinklab.art",
    description="Safe ArUco docking monitor and candidate controller for Pinky",
    license="Apache-2.0",
    entry_points={
        "console_scripts": [
            "aruco_tracker = pinky_docking.aruco_tracker_node:main",
            "docking_controller = pinky_docking.docking_controller_node:main",
            "nav_docking_coordinator = "
            "pinky_docking.nav_docking_coordinator:main",
        ],
    },
)
