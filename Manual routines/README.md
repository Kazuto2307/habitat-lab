# Manual routines for Coopera

This folder adds a manual control layer on top of Coopera's existing Habitat
simulation code. It does not use `IRI-TFG-PROGRAM` and does not require LLM
outputs. You write a small JSON routine, then render it through the Coopera
scene, object, navigation, pick, place, motion, and video utilities.

## 1. Inspect a scene

Run this first so you can copy real object names or ids into your routine:

```bash
python "Manual routines/inspect_scene.py" --scene-index 0 --collab-type 2
```

The script writes a file like:

```text
Manual routines/scene_objects_103997919_171031233.json
```

Use `dynamic_objects` for things that can be picked and `static_objects` for
large surfaces or furniture that are useful as place targets.

## 2. Render a full JSON routine

Edit one of the files in `Manual routines/examples`, replacing the placeholder
object names with values from the scene inspection JSON.

```bash
python "Manual routines/render_manual_routine.py" "Manual routines/examples/simple_pick_place.json"
```

Videos are written under:

```text
results/replays/manual/<output_name>/<timestamp>/
```

## 3. Render one small action from the command line

Pick one object and place it on or near another object:

```bash
python "Manual routines/render_manual_action.py" pick-place \
  --scene-index 0 \
  --collab-type 2 \
  --agent human \
  --pick "OBJECT_NAME_FROM_INSPECT_SCENE" \
  --place-object "STATIC_TARGET_NAME_FROM_INSPECT_SCENE"
```

Pick one object and place it at exact world coordinates:

```bash
python "Manual routines/render_manual_action.py" pick-place \
  --scene-index 0 \
  --collab-type 2 \
  --agent robot \
  --pick "OBJECT_NAME_FROM_INSPECT_SCENE" \
  --place-position 1.0 0.8 1.0 \
  --mode snap
```

`--mode animated` tries to move the hand/end-effector toward the coordinate
before releasing. `--mode snap` places the held object exactly at the coordinate,
which is useful for deterministic tiny demos.

## 4. Render from free-text intention

This path follows Coopera's original human-simulation structure more closely:
the free text is treated as the human intention, not as a command parser input.
The script creates the same minimal text structure Coopera uses
(`Time: ...` + `Intention: ...`), retrieves similar motions with
`sample_motion_by_similarity`, retrieves relevant static objects with
`sample_obj_by_similarity`, then renders a `collaboration_2` type-1 predicate:
walk to the selected static object and execute the selected free-form motion.

```bash
python "Manual routines/render_text_routine.py" \
  --scene-index 0 \
  --collab-type 2 \
  --text "I want to relax in the living room"
```

To inspect what it retrieved before rendering, use `--dry-run`:

```bash
python "Manual routines/render_text_routine.py" \
  --scene-index 0 \
  --collab-type 2 \
  --text "I want to relax in the living room" \
  --dry-run
```

By default this hides verbose Habitat/PyBullet engine logs and runs
SentenceTransformer retrieval on CPU to avoid competing with Habitat for GPU
memory. Use raw logs only when debugging:

```bash
python "Manual routines/render_text_routine.py" \
  --scene-index 0 \
  --collab-type 2 \
  --text "I want to relax in the living room" \
  --dry-run \
  --show-engine-logs
```

If you explicitly want embeddings on GPU:

```bash
python "Manual routines/render_text_routine.py" \
  --scene-index 0 \
  --collab-type 2 \
  --text "I want to relax in the living room" \
  --embedding-device cuda:0
```

The printed JSON includes the selected motion, selected static object, top
retrieved motions, top retrieved static objects, and the Coopera-style predicate
act:

```text
[type, inter_obj_id, inter_obj_name, inhand_obj_name, motion]
```

You can choose a non-best retrieved candidate without changing the text:

```bash
python "Manual routines/render_text_routine.py" \
  --scene-index 0 \
  --collab-type 2 \
  --text "I want to relax in the living room" \
  --motion-rank 1 \
  --object-rank 2
```

You can save the interpreted routine:

```bash
python "Manual routines/render_text_routine.py" \
  --scene-index 0 \
  --collab-type 2 \
  --text "I want to relax in the living room" \
  --save-routine "Manual routines/examples/generated_from_intention.json"
```

## JSON format

Minimal routine:

```json
{
  "schema_version": 1,
  "scene_index": 0,
  "collab_type": 2,
  "output_name": "demo",
  "render": {
    "make_videos": true,
    "extract_frames": false
  },
  "routine": [
    {
      "action": "pick_and_place",
      "agent": "human",
      "pick": {
        "kind": "dynamic",
        "name": "OBJECT_NAME"
      },
      "place": {
        "kind": "static",
        "name": "TARGET_NAME"
      }
    }
  ]
}
```

Supported actions:

- `wait`: idle for `frames`.
- `navigate_to`: move `human` or `robot` to an object or position.
- `pick`: pick an object.
- `place`: place the currently held object at an object or position.
- `pick_and_place`: convenience macro for pick followed by place.
- `motion`: play a named human motion from the downloaded motion dataset.
- `teleport_agent`: directly set the human or robot base position.
- `set_object_position`: directly set an object position.

Object specs can use a name or id:

```json
{ "kind": "dynamic", "name": "mug" }
{ "kind": "static", "id": 123 }
```

Targets can be object specs or positions:

```json
{ "kind": "static", "name": "table" }
{ "position": [1.0, 0.8, 1.0] }
```

## Notes

- The scripts expect the Coopera/Habitat datasets under `data/`, as described
  in the project setup docs.
- The object resolver first tries exact case-insensitive names, then unique
  substring matches. If a substring is ambiguous, the error lists candidates.
- The implementation reuses `coopera_main/skill_utils.py` primitives wherever
  possible and keeps all new code in this folder.
