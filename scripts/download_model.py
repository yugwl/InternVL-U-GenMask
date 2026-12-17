"""Download the pinned official Hugging Face checkpoint without embedding credentials."""

import argparse
import pathlib


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out", type=pathlib.Path, default=pathlib.Path("checkpoints/InternVL-U")
    )
    parser.add_argument(
        "--revision", default="f012d760e69712bb47f7d3d09a24280f346cee01"
    )
    args = parser.parse_args()
    from huggingface_hub import snapshot_download

    snapshot_download(
        repo_id="OpenGVLab/InternVL-U", revision=args.revision, local_dir=str(args.out)
    )


if __name__ == "__main__":
    main()
