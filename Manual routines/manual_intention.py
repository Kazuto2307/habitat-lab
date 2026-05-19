from __future__ import annotations

from typing import Any, Dict, List, Tuple

from manual_schema import ManualRoutineError, validate_routine


def build_coopera_intention_routine(
    intention: str,
    runtime: Any,
    scene_id: str,
    collab_type: int,
    output_name: str,
    time_label: str = "9 am",
    top_k_motions: int = 5,
    top_k_objects: int = 30,
    motion_rank: int = 0,
    object_rank: int = 0,
    inhand_object_name: str = "object provided by robot",
    make_videos: bool = True,
    extract_frames: bool = False,
    sentence_model: Any = None,
    sentence_model_name: str = "all-MiniLM-L6-v2",
    sentence_model_device: str = "cpu",
) -> Dict[str, Any]:
    """
    Treat free text as Coopera's human intention and follow Coopera's original
    intention -> semantic retrieval -> predicate -> render structure.

    This intentionally does not parse "pick/place" commands. The text is the
    intention sentence that Coopera would normally get from the human simulator.
    """

    intention = _expect_text(intention)
    if collab_type != 2:
        raise ManualRoutineError(
            "Free-text intention rendering currently follows Coopera collaboration_2, "
            "where intentions retrieve static objects and free-form motions."
        )

    model = sentence_model or load_sentence_model(sentence_model_name, sentence_model_device)
    runtime._ensure_motion_assets()

    conversation_hist = make_intention_conversation(time_label, intention)

    from human_utils import sample_motion_by_similarity, sample_obj_by_similarity

    intention_sentences, sampled_motion_lists = sample_motion_by_similarity(
        conversation_hist,
        runtime.motion_sets_list,
        model,
        top_k=top_k_motions,
    )
    _times, _intentions, sampled_static_obj_dicts = sample_obj_by_similarity(
        conversation_hist,
        runtime.static_obj_room_mapping,
        model,
        top_k=top_k_objects,
    )

    if not sampled_motion_lists or not sampled_motion_lists[0]:
        raise ManualRoutineError("No similar motions were retrieved from the motion dataset.")
    if not sampled_static_obj_dicts or not sampled_static_obj_dicts[0]:
        raise ManualRoutineError("No relevant static objects were retrieved from the scene.")

    selected_motion = _select_ranked(sampled_motion_lists[0], motion_rank, "motion")
    selected_object_name, selected_object_data = _select_ranked(
        list(sampled_static_obj_dicts[0].items()),
        object_rank,
        "static object",
    )
    selected_object_id = int(selected_object_data[0])
    selected_object_room = selected_object_data[1]

    coopera_predicate_act = [
        1,
        selected_object_id,
        selected_object_name,
        inhand_object_name,
        selected_motion,
    ]
    coopera_extracted_planning = {
        time_label: {
            "Intention": intention_sentences[0] if intention_sentences else intention,
            "Predicate_Acts": [coopera_predicate_act],
            "Predicate_Thoughts": [
                [
                    (
                        "Manual free-text intention converted with Coopera-style "
                        "semantic retrieval: static object + free-form motion."
                    )
                ]
            ],
        }
    }

    routine = {
        "schema_version": 1,
        "scene_id": scene_id,
        "collab_type": collab_type,
        "output_name": output_name,
        "render": {
            "make_videos": make_videos,
            "extract_frames": extract_frames,
        },
        "source": {
            "type": "coopera_free_text_intention",
            "intention": intention,
            "time": time_label,
            "sentence_model": sentence_model_name,
            "sentence_model_device": sentence_model_device,
            "selected_motion": selected_motion,
            "selected_static_object": {
                "id": selected_object_id,
                "name": selected_object_name,
                "room": selected_object_room,
            },
            "sampled_motions": sampled_motion_lists[0],
            "sampled_static_objects": [
                {
                    "name": name,
                    "id": int(data[0]),
                    "room": data[1],
                }
                for name, data in sampled_static_obj_dicts[0].items()
            ],
            "coopera_predicate_act": coopera_predicate_act,
            "coopera_extracted_planning": coopera_extracted_planning,
        },
        "routine": [
            {
                "action": "navigate_to",
                "agent": "human",
                "target": {
                    "kind": "static",
                    "name": selected_object_name,
                    "id": selected_object_id,
                },
            },
            {
                "action": "motion",
                "agent": "human",
                "motion": selected_motion,
            },
        ],
    }
    return validate_routine(routine)


def make_intention_conversation(time_label: str, intention: str) -> List[List[str]]:
    return [["", f"Time: {time_label}\nIntention: {intention}"]]


def load_sentence_model(model_name: str, device: str) -> Any:
    from sentence_transformers import SentenceTransformer

    try:
        return SentenceTransformer(model_name, device=device)
    except Exception as exc:
        message = str(exc).lower()
        if "cuda" in device.lower() and ("out of memory" in message or "cuda" in message):
            raise ManualRoutineError(
                "SentenceTransformer failed on CUDA. Re-run with "
                "`--embedding-device cpu` or free GPU memory. The manual "
                "intention flow now uses CPU by default to avoid this."
            ) from exc
        raise


def _select_ranked(items: List[Any], rank: int, label: str) -> Any:
    if rank < 0 or rank >= len(items):
        raise ManualRoutineError(
            f"{label} rank {rank} is out of range; retrieved {len(items)} candidates."
        )
    return items[rank]


def _expect_text(text: str) -> str:
    if not isinstance(text, str) or not text.strip():
        raise ManualRoutineError("Free-text intention cannot be empty.")
    return text.strip()
