from setuptools import setup, find_packages

setup(
    name="torch-friction",
    version="0.1.0",
    description="Differentiable Rate-and-State Friction layers for PyTorch",
    author="Aman Singh",
    packages=find_packages(),
    install_requires=[
        "torch>=1.9.0"
    ],
    extras_require={
        "dev": [
            "numpy>=1.19.0",
            "matplotlib",
            "pytest"
        ]
    },
    classifiers=[
        "Programming Language :: Python :: 3",
        "License :: OSI Approved :: MIT License",
        "Operating System :: OS Independent",
        "Topic :: Scientific/Engineering :: Physics",
    ],
    python_requires='>=3.7',
)
