from __future__ import annotations

import argparse
import json
from pathlib import Path

from manual_schema import DEFAULT_SCENE_IDS


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Treat free text as Coopera's human intention, retrieve motions/objects "
            "with Coopera's original semantic-similarity flow, print the generated "
            "routine JSON, and optionally render it."
        )
    )
    text_group = parser.add_mutually_exclusive_group(required=True)
    text_group.add_argument("--text", help="Free-text instruction to render.")
    text_group.add_argument("--text-file", help="Path to a text file containing the instruction.")

    scene = parser.add_mutually_exclusive_group()
    scene.add_argument("--scene-id")
    scene.add_argument("--scene-index", type=int, default=0)
    parser.add_argument("--collab-type", type=int, default=2, choices=[1, 2])
    parser.add_argument("--output-name", default="text_routine")
    parser.add_argument("--output-root")
    parser.add_argument("--save-routine", help="Optional path to save the interpreted JSON.")
    parser.add_argument("--dry-run", action="store_true", help="Only print/save the interpreted JSON.")
    parser.add_argument("--no-videos", action="store_true")
    parser.add_argument("--extract-frames", action="store_true")
    parser.add_argument("--time", default="9 am", help="Time label used in the Coopera-style intention text.")
    parser.add_argument("--gpu-id", default="0", help="GPU id for SentenceTransformer, matching Coopera scripts.")
    parser.add_argument("--sentence-model", default="all-MiniLM-L6-v2")
    parser.add_argument("--top-k-motions", type=int, default=5)
    parser.add_argument("--top-k-objects", type=int, default=30)
    parser.add_argument("--motion-rank", type=int, default=0, help="Which retrieved motion to execute, 0 means best.")
    parser.add_argument("--object-rank", type=int, default=0, help="Which retrieved static object to use, 0 means best.")
    parser.add_argument("--inhand-object-name", default="object provided by robot")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    text = args.text if args.text is not None else Path(args.text_file).read_text(encoding="utf-8")
    scene_id = args.scene_id or DEFAULT_SCENE_IDS[args.scene_index]

    from manual_runtime import CooperaManualRuntime
    from manual_intention import build_coopera_intention_routine

    runtime = CooperaManualRuntime(
        scene_id=scene_id,
        collab_type=args.collab_type,
        output_root=args.output_root,
    )
    try:
        runtime.setup()
        routine = build_coopera_intention_routine(
            intention=text,
            runtime=runtime,
            scene_id=scene_id,
            collab_type=args.collab_type,
            output_name=args.output_name,
            make_videos=not args.no_videos,
            extract_frames=args.extract_frames,
            time_label=args.time,
            top_k_motions=args.top_k_motions,
            top_k_objects=args.top_k_objects,
            motion_rank=args.motion_rank,
            object_rank=args.object_rank,
            inhand_object_name=args.inhand_object_name,
            sentence_model_name=args.sentence_model,
            sentence_model_device=f"cuda:{args.gpu_id}",
        )

        print("Coopera-style interpreted routine JSON:")
        print(json.dumps(routine, indent=2))

        if args.save_routine:
            save_path = Path(args.save_routine)
            save_path.parent.mkdir(parents=True, exist_ok=True)
            save_path.write_text(json.dumps(routine, indent=2), encoding="utf-8")
            print(f"Saved interpreted routine to: {save_path}")

        if args.dry_run:
            return

        output_dir = runtime.run_routine(routine)
        print(f"Rendered text routine to: {output_dir}")
    finally:
        runtime.close()


if __name__ == "__main__":
    main()
