
from importlib.metadata import version
from importlib.metadata import PackageNotFoundError
from pathlib import Path

ROOT = Path(__file__).resolve().parent

packages = [
    "torch",
    "torchvision",
    "scikit-learn",
    "numpy",
    "pandas",
    "streamlit",
    "plotly",
    "reportlab",
    "Pillow",
    "matplotlib",
    "joblib",
    "PyYAML",
    "graphviz",
    "tqdm",
    "scipy"
]

# Use the OpenCV distribution already installed.
opencv_packages = [
    "opencv-python",
    "opencv-python-headless",
    "opencv-contrib-python",
    "opencv-contrib-python-headless"
]

for package in opencv_packages:

    try:
        version(package)
        packages.append(package)
        break

    except PackageNotFoundError:
        continue

requirements = []
missing = []

for package in packages:

    try:

        installed = version(package)

        requirements.append(
            f"{package}=={installed}"
        )

    except PackageNotFoundError:

        missing.append(package)

if missing:
    raise RuntimeError(
        f"Missing dependencies: {missing}"
    )

(ROOT / "requirements.txt").write_text(
    "\n".join(requirements) + "\n",
    encoding="utf-8"
)

dev_requirements = [
    "-r requirements.txt",
    f"pytest=={version('pytest')}"
]

(ROOT / "requirements-dev.txt").write_text(
    "\n".join(dev_requirements) + "\n",
    encoding="utf-8"
)

print("Application requirements:")

print("\n".join(requirements))

print("\nRequirements generated successfully!")
