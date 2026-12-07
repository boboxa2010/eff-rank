"""Download CIFAR-10, verifying torchvision's checksum even when using a mirror."""

from pathlib import Path
from urllib.error import URLError

from torchvision.datasets import CIFAR10
from torchvision.datasets.utils import download_and_extract_archive

ROOT = Path(__file__).resolve().parents[1] / "data" / "cifar10_raw"
MIRROR = (
    "https://huggingface.co/datasets/MIT-OL-AI-D/cifar-10-python/"
    "resolve/main/cifar-10-python.tar.gz"
)


def main():
    try:
        CIFAR10(str(ROOT), train=True, download=True)
    except (URLError, OSError):
        print("Using CIFAR-10 mirror; archive MD5 must match torchvision.")
        download_and_extract_archive(
            MIRROR, str(ROOT), filename=CIFAR10.filename, md5=CIFAR10.tgz_md5
        )
    for train in (True, False):
        dataset = CIFAR10(str(ROOT), train=train, download=False)
        print("train" if train else "test", len(dataset))


if __name__ == "__main__":
    main()
