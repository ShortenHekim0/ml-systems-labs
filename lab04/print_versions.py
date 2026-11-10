import platform
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parents[1] / "results" / "versions.txt"

# Used by lab04 but not pinned in the lab manual (installed together with mlflow).
EXTRA_PACKAGES = ["PyYAML"]


def package_names():
    names = []
    for line in (ROOT / "requirements.txt").read_text().splitlines():
        line = line.strip()
        if line and not line.startswith("#"):
            names.append(line.split("==")[0])
    return names


def get_version(name):
    try:
        return version(name)
    except PackageNotFoundError:
        return "NOT INSTALLED"


lines = [f"Python {platform.python_version()}", f"Platform: {platform.platform()}", ""]
for name in package_names():
    lines.append(f"{name}=={get_version(name)}")
lines.append("")
lines.append("# extra packages used by this lab")
for name in EXTRA_PACKAGES:
    lines.append(f"{name}=={get_version(name)}")

text = "\n".join(lines)
print(text)

OUT.parent.mkdir(parents=True, exist_ok=True)
OUT.write_text(text + "\n", encoding="utf-8")
