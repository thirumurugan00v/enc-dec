"""Programmatic downloader & safe extractor for AI4Bharat Aksharantar (Tamil).

Features:
- Skips re-downloading if a valid extracted copy already exists.
- Streams download with progress bar to a temporary .part file.
- Validates ZIP integrity before extracting.
- Prevents zip-slip path traversal attacks during extraction.
- Inspects and prints the extracted file tree and formats.
"""

from __future__ import annotations

import argparse
import sys
import zipfile
from pathlib import Path

import requests
from tqdm import tqdm

_BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(_BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(_BACKEND_DIR))

from data.dataset_utils import discover_dataset_files

DEFAULT_AKSHARANTAR_TAM_URL = (
    "https://huggingface.co/datasets/ai4bharat/Aksharantar/resolve/main/tam.zip"
)
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_RAW_DIR = PROJECT_ROOT / "datasets" / "raw"


def verify_zip_archive(zip_path: Path) -> bool:
    """Return True if zip_path exists and passes ZIP CRC integrity check."""
    if not zip_path.is_file() or zip_path.stat().st_size == 0:
        return False
    try:
        with zipfile.ZipFile(zip_path, "r") as zf:
            bad_member = zf.testzip()
            return bad_member is None and len(zf.namelist()) > 0
    except (zipfile.BadZipFile, OSError):
        return False


def safe_extract_zip(zip_path: Path, extract_dir: Path) -> list[str]:
    """Safely extract ZIP archive while blocking path traversal (zip-slip)."""
    extract_dir.mkdir(parents=True, exist_ok=True)
    target_root = extract_dir.resolve()
    extracted_names: list[str] = []

    with zipfile.ZipFile(zip_path, "r") as zf:
        members = zf.infolist()
        for member in tqdm(members, desc="Extracting archive", unit="file"):
            destination = (target_root / member.filename).resolve()
            if not str(destination).startswith(str(target_root)):
                raise RuntimeError(f"Blocked unsafe zip entry path: {member.filename}")
            zf.extract(member, target_root)
            extracted_names.append(member.filename)

    return extracted_names


def download_file_with_progress(
    url: str,
    dest_path: Path,
    timeout: int = 60,
    chunk_size: int = 1024 * 256,
) -> Path:
    """Stream-download a file with retry-safe .part temp staging."""
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    part_path = dest_path.with_suffix(dest_path.suffix + ".part")

    try:
        with requests.get(url, stream=True, timeout=timeout, allow_redirects=True) as resp:
            resp.raise_for_status()
            total_size = int(resp.headers.get("content-length", 0))
            with part_path.open("wb") as out, tqdm(
                total=total_size if total_size > 0 else None,
                unit="B",
                unit_scale=True,
                unit_divisor=1024,
                desc=f"Downloading {dest_path.name}",
            ) as pbar:
                for chunk in resp.iter_content(chunk_size=chunk_size):
                    if chunk:
                        out.write(chunk)
                        pbar.update(len(chunk))

        if total_size > 0 and part_path.stat().st_size != total_size:
            raise IOError(
                f"Incomplete download: expected {total_size} bytes, got {part_path.stat().st_size}."
            )

        part_path.replace(dest_path)
        return dest_path
    except Exception:
        if part_path.exists():
            part_path.unlink(missing_ok=True)
        raise


def download_and_extract_dataset(
    url: str = DEFAULT_AKSHARANTAR_TAM_URL,
    raw_dir: Path = DEFAULT_RAW_DIR,
    force: bool = False,
) -> Path:
    """Download and extract the Aksharantar Tamil archive if not already valid."""
    raw_dir = Path(raw_dir)
    zip_path = raw_dir / "tam.zip"
    extract_dir = raw_dir / "tam_extracted"

    if not force and extract_dir.is_dir():
        existing_files = discover_dataset_files(extract_dir)
        if existing_files:
            print(f"[OK] Valid extracted dataset already exists at: {extract_dir}")
            for info in existing_files:
                print(
                    f"     - {info.path.relative_to(extract_dir)} "
                    f"(format={info.format}, split_hint={info.split_hint}, "
                    f"size={info.size_bytes:,} bytes)"
                )
            return extract_dir

    if force or not verify_zip_archive(zip_path):
        if zip_path.exists() and not verify_zip_archive(zip_path):
            print(f"[WARN] Existing archive {zip_path} is corrupted; re-downloading.")
        print(f"[INFO] Downloading Aksharantar Tamil dataset from:\n       {url}")
        download_file_with_progress(url, zip_path)
        if not verify_zip_archive(zip_path):
            raise zipfile.BadZipFile(
                f"Downloaded archive {zip_path} failed ZIP integrity verification."
            )
        print(f"[OK] Download verified ({zip_path.stat().st_size:,} bytes).")
    else:
        print(f"[OK] Using verified cached archive: {zip_path}")

    print(f"[INFO] Extracting archive into: {extract_dir}")
    safe_extract_zip(zip_path, extract_dir)

    discovered = discover_dataset_files(extract_dir)
    if not discovered:
        raise FileNotFoundError(
            f"No supported data files (.json, .jsonl, .tsv, .csv) found inside {extract_dir}."
        )

    print(f"[OK] Discovered {len(discovered)} dataset file(s):")
    for info in discovered:
        print(
            f"     - {info.path.relative_to(extract_dir)} "
            f"(format={info.format}, split_hint={info.split_hint}, "
            f"size={info.size_bytes:,} bytes)"
        )
    return extract_dir


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Download and extract the AI4Bharat Aksharantar Tamil dataset."
    )
    parser.add_argument("--url", default=DEFAULT_AKSHARANTAR_TAM_URL, help="Dataset ZIP URL.")
    parser.add_argument(
        "--raw-dir",
        type=Path,
        default=DEFAULT_RAW_DIR,
        help="Directory to store raw archive and extracted files.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Force re-download and re-extraction even if valid files exist.",
    )
    args = parser.parse_args()
    try:
        download_and_extract_dataset(url=args.url, raw_dir=args.raw_dir, force=args.force)
    except Exception as exc:
        print(f"[ERROR] Dataset download/extraction failed: {exc}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
