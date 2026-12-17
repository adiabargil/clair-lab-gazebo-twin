from glob import glob

from setuptools import setup

package_name = "clair_lab_moveit_config"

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
    description="MoveIt 2 configuration of the CLAIR lab twin",
    license="Apache-2.0",
    entry_points={
        "console_scripts": [
            "generate_moveit = clair_lab_moveit_config.generate_moveit:main",
            "scene_loader = clair_lab_moveit_config.scene:main",
            "gate1 = clair_lab_moveit_config.gate1:main",
            "sample_collisions = clair_lab_moveit_config.sample_collisions:main",
        ],
    },
)
