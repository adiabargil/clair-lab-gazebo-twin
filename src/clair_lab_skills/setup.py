from glob import glob

from setuptools import setup

package_name = "clair_lab_skills"

setup(
    name=package_name,
    version="0.1.0",
    packages=[package_name],
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/" + package_name]),
        ("share/" + package_name, ["package.xml"]),
        ("share/" + package_name + "/launch", glob("launch/*.launch.py")),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    description="Skills of the CLAIR lab twin on MoveIt 2",
    license="Apache-2.0",
    entry_points={
        "console_scripts": [
            "skills_node = clair_lab_skills.skills_node:main",
            "gate2 = clair_lab_skills.gate2:main",
            "gate3 = clair_lab_skills.gate3:main",
            "demo_episode = clair_lab_skills.demo_episode:main",
        ],
    },
)
