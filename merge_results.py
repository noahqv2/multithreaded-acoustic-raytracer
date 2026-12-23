"""Merges the ir_output.json files collected from the cluster nodes into one."""

import argparse
import json
from pathlib import Path


def merge(results: list[dict]) -> dict:
    metadata = dict(results[0]["metadata"])
    hits = {name: [] for name in results[0]["hits"]}

    for key in ("rays_cast", "rays_received"):
        metadata[key] = sum(result["metadata"][key] for result in results)
    for result in results:
        for key in ("sample_rate", "wall_material", "band_centers_hz"):
            if result["metadata"][key] != metadata[key]:
                raise ValueError(f"nodes ran with different configs: {key} does not match")
        for name, values in result["hits"].items():
            hits[name] += values

    return {"metadata": metadata, "hits": hits}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("files", nargs="*", type=Path, help="default: ~/ir_node*.json")
    parser.add_argument("--output", type=Path, default=Path.home() / "ir_merged.json")
    args = parser.parse_args()

    files = args.files or sorted(Path.home().glob("ir_node*.json"))
    if not files:
        raise SystemExit("No node results found")

    merged = merge([json.loads(path.read_text()) for path in files])
    args.output.write_text(json.dumps(merged))
    print(f"Merged {merged['metadata']['rays_received']} hits from {len(files)} nodes into {args.output}")


if __name__ == "__main__":
    main()
