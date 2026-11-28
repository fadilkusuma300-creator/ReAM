#!/usr/bin/env python3
"""Build the eight source-specific, leave-one-city-out Geo-ER folds."""
import argparse
import json
from pathlib import Path

CITIES = ("singapore", "edinburgh", "toronto", "pittsburgh")
SOURCES = ("osm_fsq", "osm_yelp")


def build_manifest(root: Path) -> dict:
    manifest = {}
    for source in SOURCES:
        for city in CITIES:
            training_cities = [other for other in CITIES if other != city]
            manifest[f"{source}/{city}"] = {
                "train": [str(root / source / other / "train.jsonl") for other in training_cities],
                "valid": [str(root / source / other / "valid.jsonl") for other in training_cities],
                "test": str(root / source / city / "test.jsonl"),
            }
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(build_manifest(args.data_root), indent=2) + "\n", encoding="utf-8")
