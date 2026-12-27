"""Package a Linux x86_64 abi3 wheel and the text-only demo for a Gradio Space."""

import argparse
import re
import zipfile
from pathlib import Path

CARD = """---
title: EvidRoute Transit Desk
sdk: gradio
sdk_version: 6.34.0
app_file: app.py
python_version: "3.12"
---
Demo with synthetic data. Never paste private information.
"""


def package(wheel, output):
    if not re.fullmatch(
        r"evidroute-[0-9.]+-cp310-abi3-(?:manylinux[0-9_]*|linux)_x86_64(?:\.[a-z0-9_]+)*\.whl",
        wheel.name,
    ):
        raise ValueError("expected a Linux x86_64 EvidRoute abi3 wheel")
    with zipfile.ZipFile(wheel) as z:
        if z.testzip() or "evidroute/demo.py" not in z.namelist():
            raise ValueError("invalid demo wheel")
    with zipfile.ZipFile(output, "w", compression=zipfile.ZIP_DEFLATED) as z:
        z.write(Path(__file__).with_name("app.py"), "app.py")
        z.write(wheel, wheel.name)
        z.writestr("README.md", CARD)
        requirements = (
            Path(__file__).with_name("demo-requirements.txt").read_text(encoding="utf-8")
        )
        z.writestr("packages.txt", "libjpeg-dev\nzlib1g-dev\n")
        z.writestr("requirements.txt", f"./{wheel.name}\n" + requirements)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("wheel", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    package(args.wheel, args.output)
