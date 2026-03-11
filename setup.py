"""EyeGuard — Linux Eye Focus Monitor."""

from setuptools import setup, find_packages

setup(
    name="eyeguard",
    version="0.1.0",
    description="Trigger an alarm when your eyes aren't focused on the screen.",
    author="EyeGuard",
    python_requires=">=3.10",
    packages=find_packages(),
    package_data={
        "eyeguard": ["resources/*"],
    },
    install_requires=[
        "opencv-python>=4.8.0",
        "mediapipe>=0.10.0",
        "numpy>=1.24.0",
        "simpleaudio>=1.0.4",
        "PyQt6>=6.5.0",
    ],
    extras_require={
        "dev": ["pytest>=7.0", "tomli"],
    },
    entry_points={
        "console_scripts": [
            "eyeguard=eyeguard.__main__:main",
        ],
    },
)
