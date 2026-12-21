"""Download the Dronninglund 2014 monitoring data into data/external/dronninglund/.

Source: https://github.com/PitStorages/DronninglundData (Sifnaios et al. 2023,
Solar Energy 251, 68-76, doi:10.1016/j.solener.2022.12.046), file
``data/Dronninglund_treated_data_and_flow_rates_2014.csv``. The file is checked
against the SHA-256 of the copy the paper used.

Run: python scripts/fetch_dronninglund_data.py [--url URL]
"""
import argparse
import hashlib
import shutil
import urllib.request
from pathlib import Path

NAME = "Dronninglund_treated_data_and_flow_rates_2014.csv"
URL = f"https://raw.githubusercontent.com/PitStorages/DronninglundData/main/data/{NAME}"
SHA256 = "4269d29d5ab63f4aa522653459f2c6e5418133e8faed077dc78a5c761e09cd4b"
DEST = Path(__file__).resolve().parent.parent / "data" / "external" / "dronninglund" / NAME


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--url", default=URL)
    url = ap.parse_args().url
    DEST.parent.mkdir(parents=True, exist_ok=True)
    part = DEST.with_suffix(".part")
    with urllib.request.urlopen(url) as src, open(part, "wb") as dst:
        shutil.copyfileobj(src, dst)
    digest = hashlib.sha256(part.read_bytes()).hexdigest()
    if digest != SHA256:
        part.unlink()
        raise SystemExit(f"checksum mismatch for {url}: {digest} != {SHA256}")
    part.replace(DEST)
    print(f"wrote {DEST}")


if __name__ == "__main__":
    main()
