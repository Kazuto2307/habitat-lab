from __future__ import annotations

import datetime as _dt
import json
import os
import shutil
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

from manual_schema import DEFAULT_SCENE_IDS, ManualRoutineError, sanitize_output_name


MANUAL_DIR = Path(__file__).resolve().parent
HABITAT_ROOT = MANUAL_DIR.parent
COOPERA_MAIN = HABITAT_ROOT / "coopera_main"
DATA_DIR = HABITAT_ROOT / "data"
RESULTS_DIR = HABITAT_ROOT / "results"
DEFAULT_OUTPUT_ROOT = RESULTS_DIR / "replays" / "manual"


def _append_git_safe_directory(repo_path: Path) -> None:
    """Trust this repo for subprocess git calls without changing global config."""

    count = int(os.environ.get("GIT_CONFIG_COUNT", "0"))
    os.environ[f"GIT_CONFIG_KEY_{count}"] = "safe.directory"
    os.environ[f"GIT_CONFIG_VALUE_{count}"] = str(repo_path)
    os.environ["GIT_CONFIG_COUNT"] = str(count + 1)


def configure_runtime_imports() -> None:
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    _append_git_safe_directory(HABITAT_ROOT)

    os.chdir(HABITAT_ROOT)
    for path in (COOPERA_MAIN, HABITAT_ROOT / "habitat-lab", HABITAT_ROOT / "habitat-baselines"):
        path_str = str(path)
        if path_str not in sys.path:
            sys.path.insert(0, path_str)


configure_runtime_imports()

import magnum as mn  # noqa: E402
import numpy as np  # noqa: E402
from habitat.articulated_agent_controllers import HumanoidRearrangeController  # noqa: E402
from habitat.config.default_structured_configs import (  # noqa: E402
    AgentConfig,
    HeadRGBSensorConfig,
    ThirdRGBSensorConfig,
    TopRGBSensorConfig,
)

from human_utils import create_motion_sets, get_motion_pkl_path  # noqa: E402
from robot_utils import extract_frames  # noqa: E402
from skill_utils import (  # noqa: E402
    create_agent_action,
    customized_humanoid_motion,
    make_videos,
    move_hand_and_place,
    pick_up_human,
    pick_up_robot,
    place_robot,
    select_pick_place_obj,
    set_seed_everywhere,
    walk_to,
    walk_to_relaxed,
    walk_to_robot,
    walk_to_with_timeout,
)


@dataclass
class ResolvedObject:
    kind: str
    name: str
    object_id: int
    translation: Any
    bounding_box: Any


class CooperaManualRuntime:
    def __init__(
        self,
        scene_id: str,
        collab_type: int = 2,
        output_root: Optional[str | Path] = None,
        seed: int = 42,
    ) -> None:
        self.scene_id = scene_id
        self.collab_type = collab_type
        self.output_root = Path(output_root) if output_root else DEFAULT_OUTPUT_ROOT
        self.seed = seed

        self.env = None
        self.humanoid_controller = None
        self.observations: List[Dict[str, Any]] = []
        self.room_dict = {}
        self.static_obj_trans_dict = {}
        self.dynamic_obj_trans_dict = {}
        self.static_obj_room_mapping = {}
        self.dynamic_obj_room_mapping = {}
        self.motion_sets_list = None
        self.motion_dict = None
        self.motion_folder_dict = None
        self.motion_convert_helper = None
        self.npy_file_folder_list = None
        self.human_urdf_path = None
        self.step_log: List[Dict[str, Any]] = []
        self._navigation_count = 0

    def setup(self) -> None:
        if not DATA_DIR.exists():
            raise RuntimeError(
                f"Missing Coopera data directory: {DATA_DIR}. "
                "Download the Habitat datasets before running manual renders."
            )

        set_seed_everywhere(self.seed)
        robot_agent_config, human_agent_config = self._build_agent_configs()
        self.humanoid_controller = HumanoidRearrangeController(
            human_agent_config.motion_data_path
        )

        agent_dict = {"agent_0": robot_agent_config, "agent_1": human_agent_config}
        self.env = create_agent_action(agent_dict, self.scene_id, collab_type=self.collab_type)
        self.env.reset()
        (
            self.room_dict,
            self.static_obj_trans_dict,
            self.dynamic_obj_trans_dict,
            self.static_obj_room_mapping,
            self.dynamic_obj_room_mapping,
            _aom,
            _rom,
        ) = select_pick_place_obj(self.env, self.scene_id, 0, 0, collab_type=self.collab_type)
        self.env.reset()
        self.observations = []

    def close(self) -> None:
        if self.env is not None:
            self.env.close()
            self.env = None

    def _build_agent_configs(self) -> Tuple[AgentConfig, AgentConfig]:
        robot_agent_config = AgentConfig()
        robot_agent_config.articulated_agent_urdf = str(
            DATA_DIR / "robots" / "hab_fetch" / "robots" / "hab_fetch.urdf"
        )
        robot_agent_config.articulated_agent_type = "FetchRobot"

        human_agent_config = AgentConfig()
        self.human_urdf_path = str(
            DATA_DIR / "hab3_bench_assets" / "humanoids" / "female_0" / "female_0.urdf"
        )
        motion_data_path = str(
            DATA_DIR
            / "hab3_bench_assets"
            / "humanoids"
            / "female_0"
            / "female_0_motion_data_smplx.pkl"
        )
        human_agent_config.articulated_agent_urdf = self.human_urdf_path
        human_agent_config.articulated_agent_type = "KinematicHumanoid"
        human_agent_config.motion_data_path = motion_data_path

        robot_agent_config.motion_data_path = motion_data_path
        robot_agent_config.sim_sensors = {
            "third_rgb": ThirdRGBSensorConfig(),
            "head_rgb": HeadRGBSensorConfig(),
        }
        human_agent_config.sim_sensors = {
            "third_rgb": ThirdRGBSensorConfig(),
            "head_rgb": HeadRGBSensorConfig(),
            "top_rgb": TopRGBSensorConfig(),
        }
        return robot_agent_config, human_agent_config

    def scene_objects_json(self) -> Dict[str, Any]:
        return {
            "scene_id": self.scene_id,
            "collab_type": self.collab_type,
            "rooms": self.room_dict,
            "dynamic_objects": self._objects_to_json(self.dynamic_obj_trans_dict),
            "static_objects": self._objects_to_json(self.static_obj_trans_dict),
            "default_scene_ids": DEFAULT_SCENE_IDS,
        }

    def run_routine(self, routine: Dict[str, Any], output_name: Optional[str] = None) -> Path:
        if self.env is None:
            self.setup()

        output_dir = self._create_output_dir(output_name or routine.get("output_name"))
        _write_json(output_dir / "routine_used.json", routine)
        _write_json(output_dir / "scene_objects_initial.json", self.scene_objects_json())

        for idx, step in enumerate(routine["routine"]):
            self.run_step(step, idx)

        if not self.observations:
            self.wait(1)

        render_cfg = routine.get("render", {})
        if render_cfg.get("make_videos", True):
            make_videos(self.observations, str(output_dir))
            if render_cfg.get("extract_frames", False):
                self._extract_default_frames(output_dir)

        summary = {
            "scene_id": self.scene_id,
            "collab_type": self.collab_type,
            "output_dir": str(output_dir),
            "num_observations": len(self.observations),
            "steps": self.step_log,
        }
        _write_json(output_dir / "scene_objects_final.json", self.scene_objects_json())
        _write_json(output_dir / "run_summary.json", summary)
        return output_dir

    def run_step(self, step: Dict[str, Any], idx: int) -> None:
        action = step["action"]
        if action == "wait":
            self.wait(step["frames"])
            self._log(idx, step, "ok")
        elif action == "navigate_to":
            self.navigate(step["agent"], step["target"])
            self._log(idx, step, "ok")
        elif action == "pick":
            obj = self.resolve_object(step["object"])
            if step.get("navigate", True):
                self.navigate_to_object(step["agent"], obj)
            self.pick(step["agent"], obj)
            self._log(idx, step, "ok", object_id=obj.object_id)
        elif action == "place":
            self.place(step["agent"], step["target"], navigate=step.get("navigate", True), mode=step.get("mode", "animated"))
            self._log(idx, step, "ok")
        elif action == "pick_and_place":
            obj = self.resolve_object(step["pick"])
            if step.get("navigate", True):
                self.navigate_to_object(step["agent"], obj)
            self.pick(step["agent"], obj)
            self.place(step["agent"], step["place"], navigate=step.get("navigate", True), mode=step.get("mode", "animated"))
            self._log(idx, step, "ok", object_id=obj.object_id)
        elif action == "motion":
            self.play_motion(step["motion"])
            self._log(idx, step, "ok")
        elif action == "teleport_agent":
            pos = self.resolve_target_position(step["target"])
            self.teleport_agent(step["agent"], pos)
            self._log(idx, step, "ok", position=_vector_to_list(pos))
        elif action == "set_object_position":
            obj = self.resolve_object(step["object"])
            self.set_object_position(obj, step["position"], step.get("settle_frames", 30))
            self._log(idx, step, "ok", object_id=obj.object_id)
        else:
            raise ManualRoutineError(f"Unsupported action: {action}")

    def wait(self, frames: int) -> None:
        for _ in range(frames):
            self.observations.append(self.env.step({"action": (), "action_args": {}}))

    def navigate(self, agent: str, target: Dict[str, Any]) -> None:
        if "position" in target:
            self.navigate_to_position(agent, _to_vector3(target["position"]))
        else:
            self.navigate_to_object(agent, self.resolve_object(target["object"]))

    def navigate_to_object(self, agent: str, obj: ResolvedObject) -> None:
        obj = self.refresh_object(obj)
        predicate_idx = 0 if self._navigation_count == 0 else 999
        if agent == "human":
            result = walk_to_with_timeout(
                self.env,
                self.observations,
                predicate_idx,
                self.humanoid_controller,
                obj.translation,
                obj.bounding_box,
                self._object_dict_for_kind(obj.kind),
                self.room_dict,
                timeout=30,
            )
            if result == "timeout" or (isinstance(result, tuple) and not result[0]):
                walk_to_relaxed(
                    self.env,
                    self.observations,
                    predicate_idx,
                    self.humanoid_controller,
                    obj.translation,
                    obj.bounding_box,
                    self._object_dict_for_kind(obj.kind),
                    self.room_dict,
                )
        elif agent == "robot":
            walk_to_robot(
                self.env,
                self.observations,
                predicate_idx,
                self.humanoid_controller,
                obj.translation,
                obj.bounding_box,
                self._object_dict_for_kind(obj.kind),
                self.room_dict,
            )
        else:
            raise ManualRoutineError(f"Unknown agent '{agent}'.")
        self._navigation_count += 1

    def navigate_to_position(
        self,
        agent: str,
        position: Any,
        max_steps: int = 600,
        threshold: float = 0.45,
    ) -> None:
        target = _to_vector3(position)
        agent_idx = _agent_index(agent)
        action_name = "agent_1_humanoid_navigate_action" if agent == "human" else "agent_0_oracle_coord_action"
        arg_prefix = "agent_1" if agent == "human" else "agent_0"
        if agent == "human":
            self.humanoid_controller.reset(
                self.env.sim.agents_mgr[1].articulated_agent.base_transformation
            )

        stuck_steps = 0
        prev_pos = None
        for _ in range(max_steps):
            cur_pos = self.env.sim.agents_mgr[agent_idx].articulated_agent.base_pos
            if (cur_pos - target).length() <= threshold:
                break
            action_dict = {
                "action": action_name,
                "action_args": {
                    f"{arg_prefix}_oracle_nav_lookat_action": target,
                    f"{arg_prefix}_mode": 1,
                },
            }
            self.observations.append(self.env.step(action_dict))
            new_pos = self.env.sim.agents_mgr[agent_idx].articulated_agent.base_pos
            if prev_pos is not None and (new_pos - prev_pos).length() < 1e-4:
                stuck_steps += 1
                if stuck_steps > 30:
                    break
            else:
                stuck_steps = 0
            prev_pos = mn.Vector3(new_pos)

    def pick(self, agent: str, obj: ResolvedObject) -> None:
        obj = self.refresh_object(obj)
        if agent == "human":
            pick_up_human(self.env, self.observations, self.humanoid_controller, obj.object_id, obj.translation)
        elif agent == "robot":
            pick_up_robot(self.env, self.observations, obj.object_id, obj.translation)
        else:
            raise ManualRoutineError(f"Unknown agent '{agent}'.")

    def place(
        self,
        agent: str,
        target: Dict[str, Any],
        navigate: bool = True,
        mode: str = "animated",
    ) -> None:
        if "position" in target:
            position = _to_vector3(target["position"])
            if navigate:
                self.navigate_to_position(agent, position)
            if mode == "snap":
                self.release_held_object_at(agent, position)
            else:
                if agent == "human":
                    self.place_human_at_position(position)
                elif agent == "robot":
                    self.place_robot_at_position(position)
                else:
                    raise ManualRoutineError(f"Unknown agent '{agent}'.")
            return

        obj = self.resolve_object(target["object"])
        obj = self.refresh_object(obj)
        if navigate:
            self.navigate_to_object(agent, obj)
        if agent == "human":
            move_hand_and_place(
                self.env,
                self.observations,
                self.humanoid_controller,
                obj.object_id,
                obj.translation,
            )
        elif agent == "robot":
            place_robot(self.env, self.observations, obj.object_id, obj.translation)
        else:
            raise ManualRoutineError(f"Unknown agent '{agent}'.")

    def place_human_at_position(self, position: Any, max_reach: float = 0.809) -> None:
        target = _to_vector3(position)
        self.humanoid_controller.reset(
            self.env.sim.agents_mgr[1].articulated_agent.base_transformation
        )
        offset = self.env.sim.agents_mgr[1].articulated_agent.base_transformation.transform_vector(
            mn.Vector3(0, 0.3, 0)
        )
        hand_pose_original = self.env.sim.agents_mgr[1].articulated_agent.ee_transform(0).translation + offset
        hand_target = _reachable_hand_target(hand_pose_original, target, max_reach)

        for hand_pose in _interpolate_points(hand_pose_original, hand_target, 10):
            self.humanoid_controller.calculate_reach_pose(hand_pose, index_hand=0)
            new_pose = self.humanoid_controller.get_pose()
            action_dict = {
                "action": "agent_1_humanoid_joint_action",
                "action_args": {"agent_1_human_joints_trans": new_pose},
            }
            self.observations.append(self.env.step(action_dict))
        self.release_held_object_at("human", target)

    def place_robot_at_position(self, position: Any) -> None:
        target = _to_vector3(position)
        ee_transform = self.env.sim.agents_mgr[0].articulated_agent.ee_transform()
        ee_start = ee_transform.translation

        for hand_pose in _interpolate_points(ee_start, target, 50):
            joint_positions = self.env.sim.agents_mgr[0].articulated_agent.calculate_ee_inverse_kinematics(hand_pose)
            self.env.sim.agents_mgr[0].articulated_agent.arm_joint_pos = joint_positions
            self.observations.append(self.env.step({"action": (), "action_args": {}}))
        self.release_held_object_at("robot", target)
        for hand_pose in _interpolate_points(target, ee_start, 50):
            joint_positions = self.env.sim.agents_mgr[0].articulated_agent.calculate_ee_inverse_kinematics(hand_pose)
            self.env.sim.agents_mgr[0].articulated_agent.arm_joint_pos = joint_positions
            self.observations.append(self.env.step({"action": (), "action_args": {}}))

    def release_held_object_at(self, agent: str, position: Any) -> None:
        mgr = self.env.sim.agents_mgr[_agent_index(agent)].grasp_mgr
        if not mgr.is_grasped:
            raise ManualRoutineError(f"Agent '{agent}' is not holding an object.")
        held_obj = mgr.snap_rigid_obj
        mgr.desnap(True)
        held_obj.transformation = mn.Matrix4.translation(_to_vector3(position))
        self.wait(20)

    def teleport_agent(self, agent: str, position: Any) -> None:
        agent_idx = _agent_index(agent)
        self.env.sim.agents_mgr[agent_idx].articulated_agent.base_pos = _to_vector3(position)
        if agent == "human":
            self.humanoid_controller.reset(
                self.env.sim.agents_mgr[1].articulated_agent.base_transformation
            )
        self.wait(5)

    def set_object_position(self, obj: ResolvedObject, position: Iterable[float], settle_frames: int = 30) -> None:
        self._desnap_if_held(obj.object_id)
        rigid_obj = self.env.sim.get_rigid_object_manager().get_object_by_id(obj.object_id)
        rigid_obj.transformation = mn.Matrix4.translation(_to_vector3(position))
        self.wait(settle_frames)

    def play_motion(self, motion_name: str) -> None:
        self._ensure_motion_assets()
        selected_motion = self._resolve_motion_name(motion_name)
        customized_humanoid_motion(
            self.env,
            self.observations,
            self.motion_convert_helper,
            self.motion_folder_dict,
            self.human_urdf_path,
            self.npy_file_folder_list,
            get_motion_pkl_path(selected_motion, self.motion_dict),
        )

    def resolve_target_position(self, target: Dict[str, Any]) -> Any:
        if "position" in target:
            return _to_vector3(target["position"])
        return self.refresh_object(self.resolve_object(target["object"])).translation

    def resolve_object(self, spec: Dict[str, Any]) -> ResolvedObject:
        pools = self._candidate_pools(spec.get("kind", "any"))

        if "id" in spec:
            obj_id = int(spec["id"])
            matches = [
                ResolvedObject(kind, name, data[0], data[1], data[2])
                for kind, pool in pools
                for name, data in pool.items()
                if int(data[0]) == obj_id
            ]
            if matches:
                return self.refresh_object(matches[0])
            raise ManualRoutineError(f"No object with id {obj_id} was found.")

        query = _normalize_name(spec["name"])
        exact = [
            ResolvedObject(kind, name, data[0], data[1], data[2])
            for kind, pool in pools
            for name, data in pool.items()
            if _normalize_name(name) == query
        ]
        if exact:
            return self.refresh_object(exact[0])

        partial = [
            ResolvedObject(kind, name, data[0], data[1], data[2])
            for kind, pool in pools
            for name, data in pool.items()
            if query in _normalize_name(name)
        ]
        if len(partial) == 1:
            return self.refresh_object(partial[0])
        if len(partial) > 1:
            names = ", ".join(f"{m.kind}:{m.name}({m.object_id})" for m in partial[:12])
            raise ManualRoutineError(
                f"Object name '{spec['name']}' is ambiguous. Matches: {names}"
            )

        candidates = self._candidate_names(pools, limit=20)
        raise ManualRoutineError(
            f"No object named '{spec['name']}' was found. First candidates: {candidates}"
        )

    def refresh_object(self, obj: ResolvedObject) -> ResolvedObject:
        rigid_obj = self.env.sim.get_rigid_object_manager().get_object_by_id(obj.object_id)
        if rigid_obj is None:
            raise ManualRoutineError(f"Object id {obj.object_id} no longer exists.")
        return ResolvedObject(obj.kind, obj.name, obj.object_id, rigid_obj.translation, rigid_obj.aabb)

    def _candidate_pools(self, kind: str) -> List[Tuple[str, Dict[str, Any]]]:
        if kind == "dynamic":
            return [("dynamic", self.dynamic_obj_trans_dict)]
        if kind == "static":
            return [("static", self.static_obj_trans_dict)]
        return [("dynamic", self.dynamic_obj_trans_dict), ("static", self.static_obj_trans_dict)]

    def _object_dict_for_kind(self, kind: str) -> Dict[str, Any]:
        return self.dynamic_obj_trans_dict if kind == "dynamic" else self.static_obj_trans_dict

    def _candidate_names(self, pools: List[Tuple[str, Dict[str, Any]]], limit: int = 20) -> str:
        names = []
        for kind, pool in pools:
            for name, data in pool.items():
                names.append(f"{kind}:{name}({data[0]})")
        return ", ".join(names[:limit])

    def _desnap_if_held(self, object_id: int) -> None:
        for agent_idx in (0, 1):
            mgr = self.env.sim.agents_mgr[agent_idx].grasp_mgr
            if mgr.snap_idx == object_id:
                mgr.desnap(True)

    def _ensure_motion_assets(self) -> None:
        if self.motion_sets_list is not None:
            return
        motion_dir = DATA_DIR / "humanoids" / "humanoid_data" / "all_motion"
        if not motion_dir.exists():
            raise RuntimeError(
                f"Missing motion directory: {motion_dir}. "
                "Download the curated human motion dataset first."
            )
        self.npy_file_folder_list = [str(motion_dir)]
        (
            self.motion_sets_list,
            self.motion_dict,
            self.motion_folder_dict,
            self.motion_convert_helper,
        ) = create_motion_sets(self.npy_file_folder_list, self.human_urdf_path, update=False)

    def _resolve_motion_name(self, query: str) -> str:
        query_norm = _normalize_name(query)
        exact = [m for m in self.motion_sets_list if _normalize_name(m) == query_norm]
        if exact:
            return exact[0]
        partial = [m for m in self.motion_sets_list if query_norm in _normalize_name(m)]
        if len(partial) == 1:
            return partial[0]
        if len(partial) > 1:
            raise ManualRoutineError(
                f"Motion '{query}' is ambiguous. Matches: {', '.join(partial[:20])}"
            )
        raise ManualRoutineError(
            f"Motion '{query}' was not found. First candidates: {', '.join(self.motion_sets_list[:20])}"
        )

    def _create_output_dir(self, output_name: Optional[str]) -> Path:
        name = sanitize_output_name(output_name, default="manual_run")
        timestamp = _dt.datetime.now().strftime("%Y-%m-%d-%H-%M-%S")
        output_dir = self.output_root / name / timestamp
        output_dir.mkdir(parents=True, exist_ok=True)
        return output_dir

    def _extract_default_frames(self, output_dir: Path) -> None:
        for stem in ("robot_scene_camera_rgb_video", "human_third_rgb_video"):
            video_path = output_dir / f"{stem}.mp4"
            if video_path.exists():
                extract_frames(str(video_path), str(output_dir / stem))

    def _objects_to_json(self, objects: Dict[str, Any]) -> List[Dict[str, Any]]:
        return [
            {
                "name": name,
                "id": int(data[0]),
                "translation": _vector_to_list(data[1]),
                "aabb": _bbox_to_json(data[2]),
            }
            for name, data in sorted(objects.items(), key=lambda item: item[0].lower())
        ]

    def _log(self, idx: int, step: Dict[str, Any], status: str, **extra: Any) -> None:
        record = {"index": idx, "action": step["action"], "status": status}
        record.update(extra)
        self.step_log.append(record)


def export_scene_objects(scene_id: str, collab_type: int, output_path: Optional[str | Path] = None) -> Path:
    runtime = CooperaManualRuntime(scene_id=scene_id, collab_type=collab_type)
    try:
        runtime.setup()
        out_path = Path(output_path) if output_path else MANUAL_DIR / f"scene_objects_{scene_id}.json"
        _write_json(out_path, runtime.scene_objects_json())
        return out_path
    finally:
        runtime.close()


def copy_example_to(path: str | Path, example_name: str = "simple_pick_place.json") -> None:
    source = MANUAL_DIR / "examples" / example_name
    shutil.copyfile(source, path)


def _agent_index(agent: str) -> int:
    if agent == "robot":
        return 0
    if agent == "human":
        return 1
    raise ManualRoutineError(f"Unknown agent '{agent}'.")


def _normalize_name(value: str) -> str:
    return " ".join(value.lower().replace("_", " ").split())


def _to_vector3(value: Any) -> Any:
    if isinstance(value, mn.Vector3):
        return value
    return mn.Vector3(float(value[0]), float(value[1]), float(value[2]))


def _vector_to_list(value: Any) -> List[float]:
    return [float(value[0]), float(value[1]), float(value[2])]


def _bbox_to_json(bbox: Any) -> Optional[Dict[str, List[float]]]:
    if bbox is None:
        return None
    return {"min": _vector_to_list(bbox.min), "max": _vector_to_list(bbox.max)}


def _interpolate_points(start: Any, end: Any, steps: int) -> List[Any]:
    return [start + (end - start) * (i / steps) for i in range(1, steps + 1)]


def _reachable_hand_target(hand_pose: Any, target: Any, max_reach: float) -> Any:
    initial_distance = np.linalg.norm(target - hand_pose)
    if initial_distance <= max_reach:
        return target

    direction = target - hand_pose
    direction.y = 0
    horizontal_distance = np.linalg.norm(direction)
    if horizontal_distance == 0:
        new_target = mn.Vector3(target)
        new_target.y += max_reach
        return new_target
    scaled = direction * (max_reach / horizontal_distance)
    new_target = target + scaled
    new_target.y += max_reach - np.linalg.norm(scaled)
    return new_target


def _write_json(path: str | Path, data: Dict[str, Any]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)
