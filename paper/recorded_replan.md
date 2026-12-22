# RoboCasa replan

The replan command runs WhereMoves at any K from 1 to 256 per camera, predicts the next 32 states, and transfers the predicted displacements to 256 policy points per camera. It can also sample the action diffusion policy's 32 actions and return the initial 16 for execution.

```bash
python -m wheremoves.control observation.npz --k 8 --output outputs/replan.npz
```

Build the observation directly from a recorded RoboCasa v0.2 demonstration with RGB and proprioception. See the extractor setup for the archive and asset paths. [RoboCasa extractor](../robocasa_trajectories/README.md) This command uses the episode's language annotation with OpenAI CLIP ViT-B/32.

```bash
pip install -e '.[eval,replay]'
pip install 'clip @ git+https://github.com/openai/CLIP.git@d05afc436d78f1c48dc0dbf8e5980a9d471f35f6'
MUJOCO_GL=egl python -m wheremoves.recorded_observation \
  --archive /path/to/OpenSingleDoor.hdf5 --video-id OpenSingleDoor/demo_1 --frame-index 17 \
  --robocasa-assets /path/to/robocasa/robocasa/models/assets \
  --robosuite-assets /path/to/robosuite/robosuite/models/assets --output observation.npz
```

To supply your own observations, write an NPZ with these arrays:

| Field | Shape and meaning |
| --- | --- |
| `images` | `(2, 3, 128, 128, 3)` upright uint8 RGB, chronological |
| `xyz` | `(3, 128, 128, 3)` current per-pixel world XYZ, in meters |
| `valid` | `(3, 128, 128)` boolean, indicating valid XYZ |
| `proprio` | `(2, 9)` end-effector position, XYZW quaternion and two gripper positions |
| `base_rotation` | `(3, 3)` robot base-to-world rotation |
| `text`, `text_valid` | `(77, 512)` CLIP text tokens and their `(77,)` boolean attention mask |

Use left agent, right agent, and wrist camera order. The standalone extractor's query tracks and `xy` can populate `xyz` and `valid` for a recorded demonstration. The optional `--language` switch uses the language-conditioned selector and accepts `selector_text` and `selector_text_valid` with the same shape as the WAM text inputs.

For `--actions`, install the policy dependencies and follow the [OAT setup](README.md#install-oat-for-policy-training-and-evaluation) once per checkout.

```bash
pip install -e '.[eval,control]'
```

Run the policy with the recorded observation.

```bash
PYTHONPATH="$PWD/deps/oat:${PYTHONPATH:-}" \
  python -m wheremoves.control observation.npz --k 8 --actions --output outputs/replan.npz
```
