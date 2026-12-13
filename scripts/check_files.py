"""Verify the bytes of all files listed in checksums.sha256 using Python alone."""
from hashlib import sha256
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    manifest = ROOT / "checksums.sha256"
    lines = manifest.read_text(encoding="utf-8").splitlines()
    errors = []
    for line in lines:
        expected, name = line.split("  ", 1)
        path = ROOT / name
        if not path.is_file() or not path.resolve().is_relative_to(ROOT):
            errors.append(f"Missing or external: {name}")
        elif sha256(path.read_bytes()).hexdigest() != expected:
            errors.append(f"Changed: {name}")
    if errors or not lines:
        raise SystemExit("\n".join(errors) or "Empty checksum list")
    print(f"Verified {len(lines)} files against checksums.sha256.")


if __name__ == "__main__":
    main()
