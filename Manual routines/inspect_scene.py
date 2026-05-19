from __future__ import annotations

import argparse

from manual_schema import DEFAULT_SCENE_IDS


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Export the rooms and objects available in a Coopera scene."
    )
    scene = parser.add_mutually_exclusive_group(required=True)
    scene.add_argument("--scene-id", help="Scene id, for example 103997919_171031233.")
    scene.add_argument("--scene-index", type=int, help="Index in Coopera's default scene list.")
    parser.add_argument("--collab-type", type=int, default=2, choices=[1, 2])
    parser.add_argument("--output", help="Optional JSON output path.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    scene_id = args.scene_id or DEFAULT_SCENE_IDS[args.scene_index]

    from manual_runtime import export_scene_objects

    output_path = export_scene_objects(scene_id, args.collab_type, args.output)
    print(f"Scene objects written to: {output_path}")


if __name__ == "__main__":
    main()
