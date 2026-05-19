from __future__ import annotations

import argparse

from manual_schema import ManualRoutineError, load_and_validate


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Render a manually-authored Coopera routine JSON."
    )
    parser.add_argument("routine_json", help="Path to a manual routine JSON file.")
    parser.add_argument("--output-root", help="Optional output root directory.")
    parser.add_argument("--validate-only", action="store_true", help="Validate JSON and exit.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    routine = load_and_validate(args.routine_json)
    if args.validate_only:
        print("Routine JSON is valid.")
        return

    from manual_runtime import CooperaManualRuntime

    runtime = CooperaManualRuntime(
        scene_id=routine["scene_id"],
        collab_type=routine["collab_type"],
        output_root=args.output_root,
    )
    try:
        output_dir = runtime.run_routine(routine)
        print(f"Manual routine rendered to: {output_dir}")
    except ManualRoutineError:
        raise
    finally:
        runtime.close()


if __name__ == "__main__":
    main()
