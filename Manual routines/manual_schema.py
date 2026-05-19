from __future__ import annotations

import copy
import json
import re
from pathlib import Path
from typing import Any, Dict, List, MutableMapping, Optional


DEFAULT_SCENE_IDS = [
    "103997919_171031233",
    "108736635_177263256",
    "105515211_173104179",
    "108736872_177263607",
    "102344049",
]

VALID_ACTIONS = {
    "wait",
    "navigate_to",
    "pick",
    "place",
    "pick_and_place",
    "motion",
    "teleport_agent",
    "set_object_position",
}

VALID_AGENTS = {"human", "robot"}
VALID_KINDS = {"dynamic", "static", "any"}


class ManualRoutineError(ValueError):
    """Raised when a manual routine file is malformed."""


def load_json(path: str | Path) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, dict):
        raise ManualRoutineError("The routine file must contain a JSON object.")
    return data


def load_and_validate(path: str | Path) -> Dict[str, Any]:
    return validate_routine(load_json(path))


def sanitize_output_name(value: Optional[str], default: str = "manual_run") -> str:
    raw = value or default
    clean = re.sub(r"[^A-Za-z0-9_.-]+", "_", raw.strip())
    clean = clean.strip("._")
    return clean or default


def validate_routine(data: Dict[str, Any]) -> Dict[str, Any]:
    routine = copy.deepcopy(data)

    if "scene_id" not in routine:
        if "scene_index" in routine:
            scene_index = _expect_int(routine["scene_index"], "scene_index")
            if scene_index < 0 or scene_index >= len(DEFAULT_SCENE_IDS):
                raise ManualRoutineError(
                    f"scene_index must be between 0 and {len(DEFAULT_SCENE_IDS) - 1}."
                )
            routine["scene_id"] = DEFAULT_SCENE_IDS[scene_index]
        else:
            raise ManualRoutineError("A routine needs either scene_id or scene_index.")

    routine["scene_id"] = _expect_str(routine["scene_id"], "scene_id")
    routine["collab_type"] = _expect_int(routine.get("collab_type", 2), "collab_type")
    if routine["collab_type"] not in {1, 2}:
        raise ManualRoutineError("collab_type must be 1 or 2.")

    routine["schema_version"] = _expect_int(
        routine.get("schema_version", 1), "schema_version"
    )
    routine["output_name"] = sanitize_output_name(
        routine.get("output_name"), default="manual_run"
    )

    render = routine.get("render", {})
    if render is None:
        render = {}
    if not isinstance(render, dict):
        raise ManualRoutineError("render must be an object when provided.")
    routine["render"] = {
        "make_videos": bool(render.get("make_videos", True)),
        "extract_frames": bool(render.get("extract_frames", False)),
    }

    steps = routine.get("routine")
    if not isinstance(steps, list) or not steps:
        raise ManualRoutineError("routine must be a non-empty list of steps.")
    routine["routine"] = [_validate_step(step, idx) for idx, step in enumerate(steps)]

    return routine


def _validate_step(step: Any, idx: int) -> Dict[str, Any]:
    if not isinstance(step, dict):
        raise ManualRoutineError(f"Step {idx} must be an object.")

    normalized = copy.deepcopy(step)
    action = _expect_str(normalized.get("action"), f"routine[{idx}].action")
    if action not in VALID_ACTIONS:
        raise ManualRoutineError(
            f"Step {idx} uses unknown action '{action}'. "
            f"Valid actions: {', '.join(sorted(VALID_ACTIONS))}."
        )
    normalized["action"] = action

    if action in {"navigate_to", "pick", "place", "pick_and_place", "motion", "teleport_agent"}:
        normalized["agent"] = _validate_agent(normalized.get("agent", "human"), idx)

    if action == "wait":
        normalized["frames"] = _expect_int(normalized.get("frames", 60), f"routine[{idx}].frames")
        if normalized["frames"] < 1:
            raise ManualRoutineError(f"routine[{idx}].frames must be >= 1.")

    elif action == "navigate_to":
        normalized["target"] = _normalize_target(
            normalized.get("target", normalized.get("object")),
            f"routine[{idx}].target",
        )

    elif action == "pick":
        normalized["object"] = _normalize_object_spec(
            normalized.get("object", normalized.get("pick")),
            f"routine[{idx}].object",
            default_kind="dynamic",
        )
        normalized["navigate"] = bool(normalized.get("navigate", True))

    elif action == "place":
        normalized["target"] = _normalize_target(
            normalized.get("target", normalized.get("place")),
            f"routine[{idx}].target",
            default_kind="static",
        )
        normalized["navigate"] = bool(normalized.get("navigate", True))
        normalized["mode"] = _expect_str(normalized.get("mode", "animated"), f"routine[{idx}].mode")

    elif action == "pick_and_place":
        normalized["pick"] = _normalize_object_spec(
            normalized.get("pick"),
            f"routine[{idx}].pick",
            default_kind="dynamic",
        )
        normalized["place"] = _normalize_target(
            normalized.get("place"),
            f"routine[{idx}].place",
            default_kind="static",
        )
        normalized["navigate"] = bool(normalized.get("navigate", True))
        normalized["mode"] = _expect_str(normalized.get("mode", "animated"), f"routine[{idx}].mode")

    elif action == "motion":
        normalized["motion"] = _expect_str(normalized.get("motion"), f"routine[{idx}].motion")

    elif action == "teleport_agent":
        normalized["target"] = _normalize_target(
            normalized.get("target", normalized.get("position")),
            f"routine[{idx}].target",
        )

    elif action == "set_object_position":
        normalized["object"] = _normalize_object_spec(
            normalized.get("object"),
            f"routine[{idx}].object",
            default_kind="any",
        )
        normalized["position"] = _normalize_position(
            normalized.get("position"),
            f"routine[{idx}].position",
        )
        normalized["settle_frames"] = _expect_int(
            normalized.get("settle_frames", 30),
            f"routine[{idx}].settle_frames",
        )

    return normalized


def _validate_agent(value: Any, idx: int) -> str:
    agent = _expect_str(value, f"routine[{idx}].agent")
    if agent not in VALID_AGENTS:
        raise ManualRoutineError(
            f"routine[{idx}].agent must be one of: {', '.join(sorted(VALID_AGENTS))}."
        )
    return agent


def _normalize_object_spec(
    value: Any,
    field_name: str,
    default_kind: str = "any",
) -> Dict[str, Any]:
    if isinstance(value, str):
        value = {"name": value}
    elif isinstance(value, int):
        value = {"id": value}

    if not isinstance(value, dict):
        raise ManualRoutineError(
            f"{field_name} must be an object spec, string name, or integer id."
        )

    result = dict(value)
    kind = result.get("kind", default_kind)
    kind = _expect_str(kind, f"{field_name}.kind")
    if kind not in VALID_KINDS:
        raise ManualRoutineError(
            f"{field_name}.kind must be one of: {', '.join(sorted(VALID_KINDS))}."
        )
    result["kind"] = kind

    has_name = "name" in result and result["name"] not in (None, "")
    has_id = "id" in result and result["id"] is not None
    if not has_name and not has_id:
        raise ManualRoutineError(f"{field_name} needs either name or id.")
    if has_name:
        result["name"] = _expect_str(result["name"], f"{field_name}.name")
    if has_id:
        result["id"] = _expect_int(result["id"], f"{field_name}.id")

    return result


def _normalize_target(
    value: Any,
    field_name: str,
    default_kind: str = "any",
) -> Dict[str, Any]:
    if _looks_like_position(value):
        return {"position": _normalize_position(value, field_name)}

    if isinstance(value, dict) and "position" in value:
        result = dict(value)
        result["position"] = _normalize_position(result["position"], f"{field_name}.position")
        return result

    return {"object": _normalize_object_spec(value, field_name, default_kind=default_kind)}


def _normalize_position(value: Any, field_name: str) -> List[float]:
    if not _looks_like_position(value):
        raise ManualRoutineError(f"{field_name} must be a 3-number position [x, y, z].")
    return [float(value[0]), float(value[1]), float(value[2])]


def _looks_like_position(value: Any) -> bool:
    if not isinstance(value, list) or len(value) != 3:
        return False
    return all(isinstance(v, (int, float)) for v in value)


def _expect_str(value: Any, field_name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ManualRoutineError(f"{field_name} must be a non-empty string.")
    return value.strip()


def _expect_int(value: Any, field_name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ManualRoutineError(f"{field_name} must be an integer.")
    return int(value)

