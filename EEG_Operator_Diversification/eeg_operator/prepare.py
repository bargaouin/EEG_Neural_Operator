import argparse
from pathlib import Path
from .data import extract_raw, prepare_subset, preprocess_native, publisher_download


def main():
    parser = argparse.ArgumentParser(description="Prepare a real SAM40 subset, reusing your existing processed file when available")
    parser.add_argument("--source-npz", type=Path)
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--cache", type=Path, default=Path("data/source_cache"))
    parser.add_argument("--out", type=Path, default=Path("data/sam40_denoising_subset.npz"))
    parser.add_argument("--participants", type=int, default=24)
    parser.add_argument("--windows", type=int, default=36)
    args = parser.parse_args()
    source = args.source_npz
    if source is None and args.download:
        archive = publisher_download(args.cache)
        native = extract_raw(archive, args.cache / "extracted")
        source = preprocess_native(native, args.cache / "sam40.npz")
    if source is None:
        parser.error("Use --source-npz for the existing Athena data, or --download for the official source")
    out = prepare_subset(source, args.out, args.participants, args.windows)
    print(out.resolve())


if __name__ == "__main__":
    main()
