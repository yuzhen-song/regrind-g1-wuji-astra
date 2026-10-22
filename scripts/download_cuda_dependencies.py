"""Fetch the pinned CUDA dependencies from PyPI into the local wheel directory."""
import hashlib
import json
import re
import shutil
import urllib.request
import urllib.parse
from html.parser import HTMLParser
from download_sim_cache import ROOT, download_file


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


text = (ROOT / "logs/torch_cuda128_dependencies.txt").read_text()
dependencies = re.findall(r"Requires-Dist: ((?:nvidia-[a-z0-9-]+|triton))==([0-9.]+)", text)
requirements = []
if not dependencies:
    raise RuntimeError("Missing pinned CUDA dependency list")
for package, version in dependencies:
    with urllib.request.urlopen(f"https://pypi.org/pypi/{package}/{version}/json", timeout=60) as response:
        metadata = json.load(response)
    wheels = [item for item in metadata["urls"] if item["packagetype"] == "bdist_wheel"
              and "manylinux" in item["filename"] and "x86_64" in item["filename"]
              and ("-py3-" in item["filename"] or "-cp311-" in item["filename"])]
    if len(wheels) != 1:
        raise RuntimeError(f"Expected one compatible wheel for {package}: {len(wheels)}")
    wheel = wheels[0]
    destination = ROOT / "vendor/wheels" / wheel["filename"]
    expected_hash = wheel["digests"]["sha256"]
    # Reuse already completed pip downloads from this workspace, never another cache.
    if not destination.exists():
        for existing in (ROOT / ".runtime/tmp").glob("pip-unpack-*/" + wheel["filename"]):
            if existing.stat().st_size == wheel["size"] and digest(existing) == expected_hash:
                shutil.copyfile(existing, destination)
                print(f"Reused local pip download: {wheel['filename']}", flush=True)
                break
    result = download_file(wheel["url"], wheel["filename"], wheel["size"])
    if digest(result) != expected_hash:
        raise RuntimeError(f"SHA256 mismatch: {wheel['filename']}")
    print(f"Verified {package}=={version}", flush=True)
    requirements.append(str(result))


class Links(HTMLParser):
    def __init__(self):
        super().__init__()
        self.links = []

    def handle_starttag(self, tag, attrs):
        if tag == "a":
            self.links.extend(value for key, value in attrs if key == "href")


for package, version in (("torch", "2.7.0"), ("torchvision", "0.22.0"), ("torchaudio", "2.7.0")):
    index = f"https://download.pytorch.org/whl/cu128/{package}/"
    with urllib.request.urlopen(index, timeout=60) as response:
        parser = Links()
        parser.feed(response.read().decode())
    prefix = f"{package}-{version}+cu128-cp311-cp311-"
    candidates = [urllib.parse.urljoin(index, link) for link in parser.links
                  if urllib.parse.unquote(urllib.parse.urlsplit(link).path).split("/")[-1].startswith(prefix)
                  and "manylinux" in link and "x86_64.whl" in link]
    if len(candidates) != 1:
        raise RuntimeError(f"Expected one pinned PyTorch wheel for {package}: {len(candidates)}")
    wheel_url, fragment = urllib.parse.urldefrag(candidates[0])
    # Some index links use the R2 mirror, which returns 403 on this machine.
    # Use PyTorch's documented download host for the same artifact and hash.
    wheel_url = wheel_url.replace("https://download-r2.pytorch.org/", "https://download.pytorch.org/")
    expected_hash = urllib.parse.parse_qs(fragment)["sha256"][0]
    filename = urllib.parse.unquote(urllib.parse.urlsplit(wheel_url).path).split("/")[-1]
    with urllib.request.urlopen(urllib.request.Request(wheel_url, method="HEAD"), timeout=60) as response:
        size = int(response.headers["Content-Length"])
    result = download_file(wheel_url, filename, size)
    if digest(result) != expected_hash:
        raise RuntimeError(f"SHA256 mismatch: {filename}")
    print(f"Verified {package}=={version}+cu128", flush=True)
    requirements.append(str(result))

(ROOT / ".runtime/cuda_wheels.txt").write_text("\n".join(requirements) + "\n")
print("CUDA wheel manifest complete", flush=True)
