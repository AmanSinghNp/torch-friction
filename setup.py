from setuptools import setup, find_packages

setup(
    name="torch-friction",
    version="0.1.0",
    description="Differentiable Rate-and-State Friction layers for PyTorch",
    author="Your Name",  # You can add your name later
    packages=find_packages(),
    install_requires=[
        "torch>=1.9.0",
        "numpy>=1.19.0",
        "matplotlib"  # Optional, but good for the examples
    ],
    classifiers=[
        "Programming Language :: Python :: 3",
        "License :: OSI Approved :: MIT License",
        "Operating System :: OS Independent",
        "Topic :: Scientific/Engineering :: Physics",
    ],
    python_requires='>=3.7',
)
