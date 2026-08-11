# Tiny VLA + DISCOVERSE closed-loop Lift test

This project is a small end-to-end validation pipeline:

```text
robomimic Lift MH -> behavior cloning -> tiny VLA -> DISCOVERSE Panda -> MP4
```

It is intentionally not a competition-scale model. It does not use OpenVLA, a 7B
model, object detection, or a task planner.

## What is implemented

- Input: `agentview_image`, 45-dimensional Panda state, and the fixed instruction
  `pick up the box`.
- Output: one 7-dimensional robomimic action per observation (`action_horizon: 1`).
- Vision: torchvision ResNet18.
- Language: frozen DistilBERT when Transformers and its weights are available;
  otherwise a learned byte embedding is selected automatically.
- Fusion/action head: feature concatenation followed by a small MLP.
- Training: per-dimension normalized behavior cloning with padding-aware weighted
  MSE; the gripper dimension has weight 5 and all other dimensions weight 1.
- Augmentation: training-only random brightness and random crop; validation and
  deployment images are not augmented.
- Runtime: a real DISCOVERSE Panda/MuJoCo scene, online camera observations,
  receding-horizon VLA inference, `env.step(action)`, success detection, and MP4.

The robomimic action is operational-space control:

```text
[dx, dy, dz, dRx, dRy, dRz, gripper]
```

`DiscoverseLiftEnv.step()` uses a damped MuJoCo Jacobian to convert that 7D action
to the eight position actuators of the official DISCOVERSE Panda. The scene and
home pose are calibrated against the first robomimic demonstration. As an interface
validation, replaying that recorded expert trajectory closes both fingers on the
box and passes the 5 cm lift criterion at step 46.

## Directory

```text
/mnt/mydata/gjy/vla_test/
├── train_vla.py
├── evaluate_discoverse.py
├── debug_action.py
├── discoverse_lift_env.py
├── vla_core.py
├── models/
│   ├── __init__.py
│   ├── tiny_vla.py
│   └── discoverse_lift.xml
├── checkpoints/
│   ├── best_model.pt
│   ├── latest_model.pt
│   └── action_stats.json
├── videos/
│   └── episode_001.mp4
├── logs/
│   ├── training_history.json
│   └── evaluation_result.json
├── config.yaml
├── requirements.txt
└── README.md
```

Every output and cache path is under `/mnt/mydata/gjy`. The evaluation script uses
Mesa surfaceless EGL, so it does not need an X desktop. The generated video is
640x480 MP4 at 20 FPS and includes the instruction, box height, grasp, and success
status as an overlay.

## Environment

Use the existing environment; do not reinstall it:

```bash
conda activate discoverse
cd /mnt/mydata/gjy/vla_test
python -c "import discoverse, torch, torchvision, numpy, h5py, cv2, mujoco, yaml; print('OK')"
```

The current server has all required packages. Transformers is optional and is not
currently installed, so the tested path uses the lightweight text fallback. No
language model download is required. If Transformers and DistilBERT are installed
later, keep their cache in `/mnt/mydata/gjy/cache`; set `allow_model_download: true`
only when a download is explicitly desired.

## Train

```bash
conda activate discoverse
cd /mnt/mydata/gjy/vla_test
python train_vla.py --config config.yaml
```

Defaults are batch size 16, 50 epochs, action horizon 1, and AdamW learning rate
`1e-4`. The script prints HDF5 root keys, trajectory count, observation keys,
selected image/state keys, action dimensions, and train/validation sizes. It writes:

- `/mnt/mydata/gjy/vla_test/checkpoints/best_model.pt`
- `/mnt/mydata/gjy/vla_test/checkpoints/latest_model.pt`
- `/mnt/mydata/gjy/vla_test/checkpoints/action_stats.json`
- `/mnt/mydata/gjy/vla_test/logs/training_history.json`

Targets are normalized as `(action - mean) / (std + epsilon)`. Evaluation loads the
same JSON, checks it against checkpoint metadata, and denormalizes the model output
before calling the environment. A mismatch or missing statistics file is a hard error.

CUDA is selected automatically when visible. On CPU, wall time depends heavily on
the server load. For a quick interface-only test:

```bash
python train_vla.py --config config.yaml --epochs 1 --max-steps 1 --max-samples 64
```

That command is only a smoke test and does not produce a competent policy.

## Run the DISCOVERSE closed loop

```bash
conda activate discoverse
cd /mnt/mydata/gjy/vla_test
python evaluate_discoverse.py --config config.yaml
```

The evaluator performs the following loop until success or 250 action steps:

```text
DISCOVERSE RGB/state -> tiny VLA -> denormalized 7D action -> env.step(action) -> replan
```

Success requires both a commanded closed grasp near the box and box height more than
5 cm above its reset height. Results are saved to:

- `/mnt/mydata/gjy/vla_test/videos/episode_001.mp4`
- `/mnt/mydata/gjy/vla_test/logs/evaluation_result.json`

To use another checkpoint or episode number:

```bash
python evaluate_discoverse.py --config config.yaml \
  --checkpoint /mnt/mydata/gjy/vla_test/checkpoints/latest_model.pt \
  --episode 2
```

For an inexpensive closed-loop interface test:

```bash
python evaluate_discoverse.py --config config.yaml --max-steps 20
```

Inspect raw expert actions and whole-dataset action statistics with:

```bash
python debug_action.py
```

## Interpretation

The old loss could decrease while the robot failed because it averaged seven raw
action dimensions, trained ten future steps jointly, and gave the infrequent binary
gripper command no extra importance. Rotation dimensions also have much smaller raw
standard deviations than translation. The revised pipeline normalizes every action
dimension, weights gripper error by 5, predicts one action, then denormalizes before
the unchanged DISCOVERSE OSC adapter.

The included checkpoint may be overwritten by a short smoke run during validation.
Run the full training command before judging grasp success. The environment/action
bridge has been validated with a recorded expert trajectory, but a poorly trained
checkpoint is expected to reach `max_episode_steps` with `success: false`. This
distinguishes policy quality from a broken DISCOVERSE connection.
