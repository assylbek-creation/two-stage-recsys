"""Download the H&M competition CSVs (images are skipped, ~30 GB).

Requires a Kaggle API token (~/.kaggle/kaggle.json) and accepting the competition rules at
https://www.kaggle.com/competitions/h-and-m-personalized-fashion-recommendations/rules.
The data may not be redistributed, so it never goes into this repository.
"""

from __future__ import annotations

import argparse
import subprocess
import zipfile
from pathlib import Path

from recsys.config import load_config


def download(competition: str, files: list[str], out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    for name in files:
        if (out_dir / name).exists():
            print(f"skip {name}: already present")
            continue
        print(f"downloading {name} ...")
        subprocess.run(
            [
                "kaggle",
                "competitions",
                "download",
                "-c",
                competition,
                "-f",
                name,
                "-p",
                str(out_dir),
            ],
            check=True,
        )
    for archive in out_dir.glob("*.zip"):
        with zipfile.ZipFile(archive) as zf:
            zf.extractall(out_dir)
        archive.unlink()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=None)
    args = parser.parse_args()
    cfg = load_config(args.config)
    download(cfg["kaggle"]["competition"], cfg["kaggle"]["files"], cfg["paths"]["raw"])


if __name__ == "__main__":
    main()
