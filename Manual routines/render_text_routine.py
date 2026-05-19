from __future__ import annotations

import argparse
import json
import traceback
from pathlib import Path

from manual_schema import DEFAULT_SCENE_IDS, ManualRoutineError
from terminal_output import item, section, suppress_native_output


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
    parser.add_argument(
        "--embedding-device",
        default="cpu",
        help="Device for SentenceTransformer retrieval. Default: cpu. Use cuda:0 only if enough GPU memory is free.",
    )
    parser.add_argument(
        "--gpu-id",
        default=None,
        help="Legacy shortcut for --embedding-device cuda:<id>. Ignored when --embedding-device is set.",
    )
    parser.add_argument("--sentence-model", default="all-MiniLM-L6-v2")
    parser.add_argument("--top-k-motions", type=int, default=5)
    parser.add_argument("--top-k-objects", type=int, default=30)
    parser.add_argument("--motion-rank", type=int, default=0, help="Which retrieved motion to execute, 0 means best.")
    parser.add_argument("--object-rank", type=int, default=0, help="Which retrieved static object to use, 0 means best.")
    parser.add_argument("--inhand-object-name", default="object provided by robot")
    parser.add_argument(
        "--show-engine-logs",
        action="store_true",
        help="Show raw Habitat/PyBullet/Magnum initialization logs.",
    )
    parser.add_argument(
        "--json-only",
        action="store_true",
        help="Print only the generated JSON. Useful for scripts.",
    )
    parser.add_argument(
        "--debug-traceback",
        action="store_true",
        help="Show the full Python traceback on errors.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    try:
        run(args)
    except Exception as exc:
        if args.debug_traceback:
            raise
        print_friendly_error(exc)


def run(args: argparse.Namespace) -> None:
    text = args.text if args.text is not None else Path(args.text_file).read_text(encoding="utf-8")
    scene_id = args.scene_id or DEFAULT_SCENE_IDS[args.scene_index]
    embedding_device = args.embedding_device
    if args.gpu_id is not None and args.embedding_device == "cpu":
        embedding_device = f"cuda:{args.gpu_id}"

    if not args.json_only:
        section("Manual Coopera Intention")
        item("Text intention", text.strip())
        item("Scene", f"{scene_id} (collab_type={args.collab_type})")
        item("Embedding model", f"{args.sentence_model} on {embedding_device}")
        if not args.show_engine_logs:
            print("Engine logs: hidden. Use --show-engine-logs to debug Habitat/PyBullet initialization.")

    with suppress_native_output(enabled=not args.show_engine_logs):
        from manual_runtime import CooperaManualRuntime
        from manual_intention import build_coopera_intention_routine

    if not args.json_only:
        section("1. Loading Scene")
        print("Creating Habitat environment and indexing scene objects...")

    runtime = CooperaManualRuntime(
        scene_id=scene_id,
        collab_type=args.collab_type,
        output_root=args.output_root,
    )
    try:
        with suppress_native_output(enabled=not args.show_engine_logs):
            runtime.setup()

        if not args.json_only:
            item("Dynamic pickable objects", len(runtime.dynamic_obj_trans_dict))
            item("Static interaction targets", len(runtime.static_obj_trans_dict))

            section("2. Coopera-Style Retrieval")
            print("Treating text as the human intention, then retrieving similar motions and static objects.")

        with suppress_native_output(enabled=not args.show_engine_logs):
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
                sentence_model_device=embedding_device,
            )

        if args.json_only:
            print(json.dumps(routine, indent=2))
        else:
            print_retrieval_summary(routine, args.motion_rank, args.object_rank)

        if args.save_routine:
            save_path = Path(args.save_routine)
            save_path.parent.mkdir(parents=True, exist_ok=True)
            save_path.write_text(json.dumps(routine, indent=2), encoding="utf-8")
            item("Saved interpreted routine", save_path)

        if args.dry_run:
            if not args.json_only:
                section("Dry Run Complete")
                print("No render was executed. Remove --dry-run to generate videos.")
            return

        if not args.json_only:
            section("3. Rendering")
            print("Executing navigation + selected motion in Habitat...")

        with suppress_native_output(enabled=not args.show_engine_logs):
            output_dir = runtime.run_routine(routine)

        if not args.json_only:
            section("Done")
            item("Rendered output", output_dir)
            item("Videos", "enabled" if not args.no_videos else "disabled")
    finally:
        with suppress_native_output(enabled=not args.show_engine_logs):
            runtime.close()


def print_retrieval_summary(routine: dict, motion_rank: int, object_rank: int) -> None:
    source = routine["source"]
    section("Selection")
    selected_obj = source["selected_static_object"]
    item("Selected motion", source["selected_motion"])
    item(
        "Selected static object",
        f"{selected_obj['name']} (id={selected_obj['id']}, room={selected_obj['room']})",
    )
    item("Coopera predicate", source["coopera_predicate_act"])

    print()
    print("Top retrieved motions:")
    for idx, motion in enumerate(source["sampled_motions"][:5]):
        marker = " <-- selected" if idx == motion_rank else ""
        print(f"  {idx}. {motion}{marker}")

    print()
    print("Top retrieved static objects:")
    for idx, obj in enumerate(source["sampled_static_objects"][:8]):
        marker = " <-- selected" if idx == object_rank else ""
        print(f"  {idx}. {obj['name']} (id={obj['id']}, room={obj['room']}){marker}")

    section("Generated Routine")
    print(json.dumps({"routine": routine["routine"], "source": routine["source"]}, indent=2))


def print_friendly_error(exc: Exception) -> None:
    section("Error")
    print(f"{type(exc).__name__}: {exc}")
    message = str(exc).lower()
    if "out of memory" in message or "cuda" in message:
        print()
        print("Suggestion:")
        print("  Re-run with CPU embeddings, which is now the default:")
        print("  python \"Manual routines/render_text_routine.py\" --scene-index 0 --collab-type 2 --text \"...\" --embedding-device cpu --dry-run")
        print()
        print("  If you explicitly used --gpu-id or --embedding-device cuda:0, remove it.")
    elif isinstance(exc, ManualRoutineError):
        print()
        print("Suggestion:")
        print("  Use --dry-run first, then adjust --motion-rank or --object-rank if the selected candidate is not what you want.")
    print()
    print("Use --debug-traceback to show the full Python traceback.")


if __name__ == "__main__":
    main()
