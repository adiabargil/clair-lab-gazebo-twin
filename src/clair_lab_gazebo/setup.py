from glob import glob

from setuptools import setup

package_name = "clair_lab_gazebo"

setup(
    name=package_name,
    version="0.1.0",
    packages=[package_name],
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/" + package_name]),
        ("share/" + package_name, ["package.xml"]),
        ("share/" + package_name + "/launch", glob("launch/*.launch.py")),
        ("share/" + package_name + "/config", glob("config/*.yaml")),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    description="CLAIR lab twin in Gazebo",
    license="Apache-2.0",
    entry_points={
        "console_scripts": [
            "generate = clair_lab_gazebo.generate:main",
            "spawn_objects = clair_lab_gazebo.spawn_objects:main",
            "check_setup = clair_lab_gazebo.check_setup:main",
            "clair_lab_world = clair_lab_gazebo.world_node:main",
        ],
    },
)
