from __future__ import annotations

import argparse
from typing import Any, Dict, Optional

from manual_schema import DEFAULT_SCENE_IDS, validate_routine


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Render one small manual action without writing a JSON file first."
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    pick_place = subparsers.add_parser("pick-place", help="Pick an object and place it elsewhere.")
    add_common_scene_args(pick_place)
    pick_place.add_argument("--agent", choices=["human", "robot"], default="human")
    pick_place.add_argument("--pick", help="Object name to pick.")
    pick_place.add_argument("--pick-id", type=int, help="Object id to pick.")
    pick_place.add_argument("--pick-kind", choices=["dynamic", "static", "any"], default="dynamic")
    pick_place.add_argument("--place-object", help="Object name to place near/on.")
    pick_place.add_argument("--place-id", type=int, help="Object id to place near/on.")
    pick_place.add_argument("--place-kind", choices=["dynamic", "static", "any"], default="static")
    pick_place.add_argument("--place-position", type=float, nargs=3, metavar=("X", "Y", "Z"))
    pick_place.add_argument("--mode", choices=["animated", "snap"], default="animated")
    pick_place.add_argument("--no-navigate", action="store_true")

    motion = subparsers.add_parser("motion", help="Play a named human motion.")
    add_common_scene_args(motion)
    motion.add_argument("--motion", required=True, help="Motion name or unique substring.")

    set_pos = subparsers.add_parser("set-object-position", help="Move an object to exact coordinates.")
    add_common_scene_args(set_pos)
    set_pos.add_argument("--object", help="Object name.")
    set_pos.add_argument("--object-id", type=int, help="Object id.")
    set_pos.add_argument("--object-kind", choices=["dynamic", "static", "any"], default="any")
    set_pos.add_argument("--position", type=float, nargs=3, required=True, metavar=("X", "Y", "Z"))
    return parser.parse_args()


def add_common_scene_args(parser: argparse.ArgumentParser) -> None:
    scene = parser.add_mutually_exclusive_group(required=True)
    scene.add_argument("--scene-id")
    scene.add_argument("--scene-index", type=int)
    parser.add_argument("--collab-type", type=int, default=2, choices=[1, 2])
    parser.add_argument("--output-name", default=None)
    parser.add_argument("--output-root", default=None)
    parser.add_argument("--no-videos", action="store_true")
    parser.add_argument("--extract-frames", action="store_true")


def main() -> None:
    args = parse_args()
    routine = build_routine(args)

    from manual_runtime import CooperaManualRuntime

    runtime = CooperaManualRuntime(
        scene_id=routine["scene_id"],
        collab_type=routine["collab_type"],
        output_root=args.output_root,
    )
    try:
        output_dir = runtime.run_routine(routine)
        print(f"Manual action rendered to: {output_dir}")
    finally:
        runtime.close()


def build_routine(args: argparse.Namespace) -> Dict[str, Any]:
    scene_id = args.scene_id or DEFAULT_SCENE_IDS[args.scene_index]
    output_name = args.output_name or f"manual_{args.command.replace('-', '_')}"
    base = {
        "schema_version": 1,
        "scene_id": scene_id,
        "collab_type": args.collab_type,
        "output_name": output_name,
        "render": {
            "make_videos": not args.no_videos,
            "extract_frames": args.extract_frames,
        },
    }

    if args.command == "pick-place":
        pick = object_spec(args.pick, args.pick_id, args.pick_kind, "pick")
        place = place_spec(args)
        base["routine"] = [
            {
                "action": "pick_and_place",
                "agent": args.agent,
                "pick": pick,
                "place": place,
                "navigate": not args.no_navigate,
                "mode": args.mode,
            }
        ]
    elif args.command == "motion":
        base["routine"] = [{"action": "motion", "agent": "human", "motion": args.motion}]
    elif args.command == "set-object-position":
        base["routine"] = [
            {
                "action": "set_object_position",
                "object": object_spec(args.object, args.object_id, args.object_kind, "object"),
                "position": args.position,
            }
        ]
    else:
        raise ValueError(f"Unsupported command: {args.command}")

    return validate_routine(base)


def object_spec(
    name: Optional[str],
    object_id: Optional[int],
    kind: str,
    label: str,
    id_label: Optional[str] = None,
) -> Dict[str, Any]:
    if object_id is None and not name:
        raise ValueError(f"Provide --{label} or --{id_label or label + '-id'}.")
    result: Dict[str, Any] = {"kind": kind}
    if object_id is not None:
        result["id"] = object_id
    if name:
        result["name"] = name
    return result


def place_spec(args: argparse.Namespace) -> Dict[str, Any]:
    if args.place_position is not None:
        return {"position": args.place_position}
    return object_spec(
        args.place_object,
        args.place_id,
        args.place_kind,
        "place-object",
        id_label="place-id",
    )


if __name__ == "__main__":
    main()
