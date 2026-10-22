"""Download NVIDIA's large extension wheels with checked HTTP range requests.

All files stay inside this workspace. Completed chunks are reusable on retry.
"""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import shutil
import sys
import time
import urllib.request

ROOT = Path(__file__).resolve().parents[1]


def download(package: str) -> None:
    if package not in {
        "isaacsim-extscache-kit", "isaacsim-extscache-kit-sdk", "isaacsim-extscache-physics"
    }:
        raise ValueError("Only Isaac Sim extension cache packages are supported")
    filename = package.replace("-", "_") + "-5.1.0.0-cp311-none-manylinux_2_35_x86_64.whl"
    url = f"https://pypi.nvidia.com/{package}/{filename}"
    destination = ROOT / "vendor" / "wheels" / filename
    destination.parent.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(urllib.request.Request(url, method="HEAD"), timeout=60) as response:
        size = int(response.headers["Content-Length"])
    download_file(url, filename, size)


def download_file(url: str, filename: str, size: int) -> Path:
    if Path(filename).name != filename or not filename.endswith(".whl"):
        raise ValueError("Invalid wheel filename")
    destination = ROOT / "vendor" / "wheels" / filename
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists() and destination.stat().st_size == size:
        print(f"Already downloaded {filename}", flush=True)
        return destination
    chunks = ROOT / ".runtime" / "tmp" / (filename + ".chunks")
    chunks.mkdir(parents=True, exist_ok=True)
    count = 8
    part_size = (size + count - 1) // count
    print(f"Downloading {filename}: {size / 1e9:.2f} GB in {count} parts", flush=True)

    def fetch(index: int) -> Path:
        start, end = index * part_size, min((index + 1) * part_size, size) - 1
        part = chunks / f"{index:02d}.part"
        expected = end - start + 1
        if part.exists() and part.stat().st_size == expected:
            return part
        for attempt in range(3):
            try:
                request = urllib.request.Request(url, headers={"Range": f"bytes={start}-{end}"})
                with urllib.request.urlopen(request, timeout=120) as response:
                    if response.status != 206 or response.headers.get("Content-Range") != f"bytes {start}-{end}/{size}":
                        raise RuntimeError("Server did not honor the requested byte range")
                    with part.open("wb") as output:
                        shutil.copyfileobj(response, output, length=1024 * 1024)
                if part.stat().st_size != expected:
                    raise RuntimeError("Incomplete chunk")
                print(f"{filename}: part {index + 1}/{count} complete", flush=True)
                return part
            except Exception:
                if attempt == 2:
                    raise
                time.sleep(2 * (attempt + 1))
        raise RuntimeError("Download failed")

    with ThreadPoolExecutor(max_workers=count) as pool:
        parts = list(pool.map(fetch, range(count)))
    staging = destination.with_suffix(".assembling")
    with staging.open("wb") as output:
        for part in parts:
            with part.open("rb") as source:
                shutil.copyfileobj(source, output, length=1024 * 1024)
    if staging.stat().st_size != size:
        raise RuntimeError("Assembled wheel size mismatch")
    staging.replace(destination)
    # Delete only this downloader's completed chunk files after assembly.
    for part in parts:
        part.unlink()
    chunks.rmdir()
    print(f"Saved {destination.relative_to(ROOT)}", flush=True)
    return destination


if __name__ == "__main__":
    for name in sys.argv[1:]:
        download(name)
