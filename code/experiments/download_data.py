#!/usr/bin/env python3
"""Download and verify the four public Kenneth French replay panels."""

from __future__ import annotations

import argparse
import hashlib
import json
import urllib.request
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory


BASE = "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp"
FILES = {
    "North_America_25_Portfolios_ME_BE-ME_CSV.zip": {
        "zip_sha256": "0b150d085773250f2c6b117a74a2f201b8d0bed727e075b2b3082da496588734",
        "csv": "North_America_25_Portfolios_ME_BE-ME.csv",
        "csv_sha256": "08839319ea97fd73427ed4d9fe2fad00138184de3b3f936b7788e81af5933318",
    },
    "Europe_25_Portfolios_ME_BE-ME_CSV.zip": {
        "zip_sha256": "ca008d106ee124d533a6ed1dbab13b2b6777c46938ea691b064f99fd48fbed75",
        "csv": "Europe_25_Portfolios_ME_BE-ME.csv",
        "csv_sha256": "d53dd4e9e940a40567bc1e42c1f64fdba981dde91ebfb8d8d87232137cb7b7f1",
    },
    "Japan_25_Portfolios_ME_BE-ME_CSV.zip": {
        "zip_sha256": "be0284e1fb4089f0c591e6eb344f957e01e3919c92af3a4ebe5dc20c8cdcc98c",
        "csv": "Japan_25_Portfolios_ME_BE-ME.csv",
        "csv_sha256": "2533d60028a03dfcda11e8b90d6d25618bbaf0599c3f4664e8165897cad7f1b9",
    },
    "Asia_Pacific_ex_Japan_25_Portfolios_ME_BE-ME_CSV.zip": {
        "zip_sha256": "1d5bcaa789ea93a17b5ad94600be70badc784a20aae4961d8d29ccf1bd316d51",
        "csv": "Asia_Pacific_ex_Japan_25_Portfolios_ME_BE-ME.csv",
        "csv_sha256": "49befae4e0ed37c5bbe8c6b66793834238d5c8ab83f5043791307c746267bff6",
    },
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def verified_csv_hashes(directory: Path) -> dict[str, str]:
    """Check every raw CSV, including inputs supplied without the download tool."""
    hashes = {}
    for expected in FILES.values():
        path = directory / expected["csv"]
        if not path.is_file():
            raise FileNotFoundError(f"Missing May 2026 CSV: {path}")
        actual = sha256(path)
        if actual != expected["csv_sha256"]:
            raise ValueError(
                f"CSV does not match the May 2026 panel {path.name}. "
                f"Expected {expected['csv_sha256']}, received {actual}."
            )
        hashes[path.name] = actual
    return hashes


def fetch_panels(directory: Path) -> dict:
    """Download to a temporary directory and verify the complete set before installation."""
    records = []
    (directory / "archives").mkdir()
    (directory / "raw").mkdir()
    for archive_name, expected in FILES.items():
        url = f"{BASE}/{archive_name}"
        archive = directory / "archives" / archive_name
        request = urllib.request.Request(url, headers={"User-Agent": "SafeAlpha-reproduction/1.0"})
        with urllib.request.urlopen(request, timeout=60) as response:
            archive.write_bytes(response.read())
        digest = sha256(archive)
        if digest != expected["zip_sha256"]:
            raise ValueError(
                f"Archive differs from the May 2026 reference for {archive_name}. "
                f"Expected {expected['zip_sha256']}, received {digest}. "
                "The provider may have updated the archive. No files were installed."
            )
        with zipfile.ZipFile(archive) as bundle:
            members = [name for name in bundle.namelist() if name.lower().endswith(".csv")]
            if len(members) != 1:
                raise ValueError(f"Expected one CSV in {archive_name}, found {members}")
            (directory / "raw" / expected["csv"]).write_bytes(bundle.read(members[0]))
        records.append({
            "url": url,
            "archive": archive_name,
            "archive_sha256": digest,
            "csv": expected["csv"],
            "csv_sha256": expected["csv_sha256"],
        })

    verified_csv_hashes(directory / "raw")
    return {
        "retrieved_vintage": "May 2026",
        "downloaded_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "data_note": "Monthly portfolio returns from the Kenneth R. French Data Library.",
        "files": records,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path(__file__).resolve().parents[2] / "data/french",
    )
    args = parser.parse_args()
    args.out_dir.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=args.out_dir) as temp:
        staging = Path(temp)
        try:
            manifest = fetch_panels(staging)
        except (OSError, ValueError, zipfile.BadZipFile) as error:
            parser.error(str(error))
        (staging / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        for folder in ("archives", "raw"):
            destination = args.out_dir / folder
            destination.mkdir(exist_ok=True)
            for path in (staging / folder).iterdir():
                path.replace(destination / path.name)
        (staging / "manifest.json").replace(args.out_dir / "manifest.json")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
