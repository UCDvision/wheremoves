# Reproduce WhereMoves

Run the commands from the repository root. To evaluate the released checkpoints, download the evaluation inputs and models in step 1, then follow the checkpoint instructions in steps 3, 5 or 6. To train your own models, follow the steps in order.

## 1. Download and prepare the data

Use Python 3.10. The prepared selector training data takes about 229 GB and the trajectory evaluation data takes about 201 GB. RoboCasa demonstrations, simulator assets and training caches require additional space. Use the dataset, shard or task filters below for a smaller download.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e '.[eval,replay,control]'
```

### Option A. Download the prepared selector data

```bash
python -m wheremoves.download selector-train --output data/wheremoves
```

This downloads the training shards and epoch plans used by the selector recipe. For a one-shard run, add `--datasets robocasa --shards 0`. [Released training data](https://huggingface.co/datasets/reachomk/wheremoves-data/tree/e9135ddf8009a5b20ba73aeb83beab592d0c45b0)

### Option B. Build the selector data from the upstream datasets

Download RoboCasa, Syn4D, SynthVerse and Im2Flow2Act individually. The preparation commands extract query windows, filter trajectories, cluster the moving points and write training shards and epoch plans. See the [source data preparation guide](prepare_data.md) for the commands and dataset-specific settings.

### Shared evaluation and robotics inputs

```bash
python -m wheremoves.download trajectory-eval --output data/wheremoves
python -m wheremoves.download models --output data/models
python -m wheremoves.download robocasa --output data/robocasa
```

The evaluation download supplies the fixed paper splits for either selector training path. The model download supplies pretrained checkpoints for the evaluation commands. For a one-task RoboCasa preparation run, add `--tasks OpenSingleDoor --sources human` to the RoboCasa download. The launcher uses resumable downloads and names task archives `data/robocasa/{human,mimicgen}/<Task>.hdf5`. Dataset and checkpoint terms are in the artifact cards. [WhereMoves models](https://huggingface.co/reachomk/wheremoves-models/tree/277b561edf211bd5d1c587f8fb5fa4a4a407ca94) · [WhereMoves data](https://huggingface.co/datasets/reachomk/wheremoves-data/tree/e9135ddf8009a5b20ba73aeb83beab592d0c45b0)

### Stereo4D inputs for Table 3

The WhereMoves shards supply the query images. The Table 3 evaluator pairs them with the [MolmoMotion-1M track subset](https://huggingface.co/datasets/allenai/molmo-motion-1m/tree/c3dec07d796ddeccdc8f5a35bf4920b3ee044feb/stereo4d) reconstructed from the [Stereo4D test files](https://stereo4d.github.io/). Prepare these annotations before evaluation to keep network downloads off the GPU job.

```bash
python -m wheremoves.stereo4d --dataset-root data/wheremoves --workers 4
```

The full split transfers about 102 GB in addition to the WhereMoves shards. Each worker uses `curl` to download one source file at a time and keeps only the 33-frame annotations. Rerun the command to continue. Step 3 also prepares any missing windows on demand.

- To reuse local files, pass `--npz-root /path/to/npz/test` and optionally `--track-index /path/to/stereo4d_track_index.json`.
- For a quick check, use `--datasets stereo4d --shards 0` on the trajectory download and `--limit 1` on both preparation and Stereo4D evaluation.

The [MolmoMotion Stereo4D data card](https://huggingface.co/datasets/allenai/molmo-motion-1m/blob/c3dec07d796ddeccdc8f5a35bf4920b3ee044feb/stereo4d/README.md) describes the reconstruction, attribution and terms for the index and derived annotations.

### RoboCasa simulator

Set up the RoboCasa v0.2 simulator before building WAM and policy caches or running rollouts.

```bash
mkdir -p deps
git clone https://github.com/robocasa/robocasa.git deps/robocasa
git -C deps/robocasa checkout 3756598a5be52e052339bb2d957426e39015c2afb
git clone https://github.com/ARISE-Initiative/robosuite.git deps/robosuite
git -C deps/robosuite checkout a071383d53568ab798eb315c0e95357911be922d
pip install -e deps/robosuite -e deps/robocasa
python deps/robocasa/robocasa/scripts/download_kitchen_assets.py
pip install 'clip @ git+https://github.com/openai/CLIP.git@d05afc436d78f1c48dc0dbf8e5980a9d471f35f6'

export MUJOCO_GL=egl
export ROBOCASA_ASSETS="$PWD/deps/robocasa/robocasa/models/assets"
export ROBOSUITE_ASSETS="$PWD/deps/robosuite/robosuite/models/assets"
```

For standalone extraction at an arbitrary saved frame and horizon, see the [RoboCasa trajectory extractor](../robocasa_trajectories/).

## 2. Train the WhereMoves selector

The trainer reads the training TARs and epoch plans. Use `--dataset-root data/rebuilt` if you built the shards from upstream data. The eight-rank recipe gives each rank a homogeneous image resolution and K, while the global batch mixes datasets and K. The loss uses Hungarian coordinate matching and the class-balanced dense InfoNCE objective. Authenticate with Hugging Face for gated DINOv3 weights. [DINOv3 ViT-S](https://huggingface.co/timm/vit_small_patch16_dinov3.lvd1689m)

```bash
torchrun --standalone --nproc-per-node=8 -m wheremoves.train_selector \
  --dataset-root data/wheremoves --output outputs/selector

python -m wheremoves.train_selector --dataset-root data/wheremoves \
  --output outputs/selector-smoke --device cpu --smoke --scratch-vision
```

The full recipe trains for 301,470 optimizer updates and exports `model.safetensors`. The InfoNCE weight rises linearly from zero at step 6,250 to 0.2 at step 10,000 and stays at 0.2 thereafter.

Pass `--resume outputs/selector/last.pt` to continue. The eight-rank epoch layout can also run on 1, 2 or 4 ranks by accumulating the logical rank batches on each physical rank. Use `--microbatch` to bound memory. To train the language-conditioned variant, add `--language` and choose a separate output directory. Use `--captions captions.json` to replace the released instruction mapping with your own `source_id` strings. Missing captions use no text tokens. The image-only checkpoint is the one used for the trajectory tables.

## 3. Run trajectory evaluation

The commands score the selector trained in step 2. To score the released checkpoint, pass `--selector data/models/standard/model.safetensors` or omit `--selector` for an automatic download. Use `--shards 0 --limit 2 --methods ours` for a quick in-distribution check.

```bash
for dataset in im2flow2act robocasa syn4d synthverse; do
  wheremoves-eval --dataset "$dataset" --dataset-root data/wheremoves \
    --selector outputs/selector/model.safetensors --device cuda \
    --output "outputs/trajectory/${dataset}.csv"
done
for dataset in tapvid_rgb_stacking cmu_panoptic libero stereo4d; do
  wheremoves-eval --split zero_shot --dataset "$dataset" --dataset-root data/wheremoves \
    --selector outputs/selector/model.safetensors --device cuda \
    --output "outputs/zero_shot/${dataset}.csv"
done
```

Format the scores after running all datasets, methods and K values for each requested split. The evaluator marks runs with `--limit` or `--shards` as subsets. Inspect those CSVs directly. The table formatter rejects subsets, duplicate rows and missing comparisons.

```bash
python paper/summarize_runs.py --trajectory outputs/trajectory \
  --zero-shot outputs/zero_shot --output outputs/tables
```

The evaluator uses the frozen scored-window lists for each in-distribution K, and the published five-pixel snap cap. Errors are in pixels for 2D tracks and millimeters for 3D tracks. For each threshold, PWT counts the fraction of visible point-frame pairs below that error and averages these fractions over thresholds. It is expressed as a percentage. A trajectory can contribute some frames even when other frames exceed the threshold. `C` uses oracle displacement assignment. `C+NN` uses each method's assignment. Table 2 gives each K equal weight. Tables 9–21 show the individual K values.

The zero-shot output is `table_3_zero_shot.csv`. The formatter checks that Stereo4D rows use the pinned [MolmoMotion subset](#stereo4d-inputs-for-table-3).

**Stereo4D protocol.** At K=8, the evaluator uses one 33-frame window per clip, starting at the earliest annotated motion onset and shifting earlier as needed. It keeps one track per valid query pixel and scores targets visible at both endpoints with more than 5 mm of displacement. All methods share the same targets after removing accepted centers. Clips with fewer than eight query tracks or no shared moving targets contribute no score. Clips are averaged within each source video, then videos are weighted equally.

The Syn4D oracle is re-clustered from the distributed tracks. CUDA clustering and BF16 inference can vary by GPU and library version.

## 4. Train the RoboCasa WAM and action policy

### Prepare the training caches

Build the compact training caches from the selected demonstration states and camera images. The checked-in cohorts contain 69,311 WAM episodes and 1,198 human policy episodes. The WAM uses query stride 10, current visible XYZ, two camera observations and simulated 32-state future displacement. The policy uses persistent first-frame material points, 32-action targets and 256 moving tracks per camera.

```bash
for component in wam policy; do
  python -m wheremoves.robocasa.prepare "$component" \
    --human data/robocasa/human --mimicgen data/robocasa/mimicgen \
    --robocasa-assets "$ROBOCASA_ASSETS" --robosuite-assets "$ROBOSUITE_ASSETS" \
    --output data/robocasa-cache --workers 4
done
```

Preparation can run with `--shard N --num-shards M` and the same cache directory. Cache entries are written atomically. Use the same `--tasks` and `--limit` in preparation and training for subset runs. The WAM uses RGB from the HDF5 observations; the original MimicGen run read encoded videos of those observations.

### Install OAT for policy training and evaluation

The policy uses the OAT observation encoder. The patch corrects the encoder's input-channel argument for the pinned robomimic version and lets the trainer control ImageNet weight initialization.

```bash
git clone https://github.com/Chaoqi-LIU/oat.git deps/oat
git -C deps/oat checkout 1da92695ef12c23b7000a0b1a76cab0aef4750e6
git -C deps/oat apply "$PWD/patches/oat-robomimic-encoder.patch"
export PYTHONPATH="$PWD/deps/oat:${PYTHONPATH:-}"
```

### Training commands

The WAM runs four distinct-K microbatches per update with 8 examples per GPU. It uses a 300K-step cosine schedule and stops at step 100K. The policy normalizer is fitted to the selected human training frames. The policy uses batch 256, trains 50K updates, and exports the step-40K EMA used in the paper.

```bash
torchrun --standalone --nproc-per-node=8 -m wheremoves.robocasa.train wam \
  --cache data/robocasa-cache --output outputs/wam
torchrun --standalone --nproc-per-node=4 -m wheremoves.robocasa.train policy \
  --cache data/robocasa-cache --output outputs/policy
```

Both trainers support `--resume <output>/last.pt`. For smoke training, use `--small --scratch-vision --steps 1 --microbatch 1 --workers 0 --device cpu --tasks OpenSingleDoor --limit 1` after preparing that subset. Add `--ks 4 --accumulation 1` for the WAM smoke test. A [single recorded-observation replan](recorded_replan.md) is also available.

## 5. Run RoboCasa robotics evaluation

For evaluation with released weights, complete the [RoboCasa simulator setup](#robocasa-simulator) and [OAT installation](#install-oat-for-policy-training-and-evaluation). You can skip building the training caches and running the trainers.

The runner restores each saved episode, renders new observations, generates point trajectories and executes up to 16 actions between replans. It writes individual episode successes and aggregates them by method, K and task. The default split is the paper's 50 validation episodes per task. The test split is also available.

```bash
python -m wheremoves.robocasa.rollout --archives data/robocasa/mimicgen \
  --model-root data/models --selector outputs/selector/model.safetensors \
  --wam outputs/wam/step_100000.pt --policy outputs/policy/step_040000.pt \
  --methods ours random grid dinov2 dinov3 random2048 grid2048 \
  --ks 4 8 16 32 64 128 256 --profile-flops --output outputs/robocasa
```

Omit `--selector`, `--wam` and `--policy` to use released weights. The `ours_language` method uses the released language selector unless `--language-selector` supplies a trained one. For the `sam3` method, install `pip install -e '.[semantic]'` and accept the pinned SAM 3 model terms. Run these methods with their own output directory if adding them after a sweep. Use `--tasks OpenSingleDoor --limit 1 --ks 4 --max-steps 1` to check simulator setup, `--resume` to continue the same run, or distinct shard directories for multiple processes. Use `--assets-archive` with an older v0.2 Objaverse asset zip if the installed object XMLs lack the sizing sites needed by the archived scenes.

Use a fresh output directory for a new run. Resuming checks the settings, cohort and checkpoint hashes. The `random2048` and `grid2048` baselines each generate one batch per camera and keep 256 points ranked by their largest predicted displacement from the first forecast position. This defines the motion ranking in Section 4.2. The plot uses only the methods you run. The separate Base DP comparison from Figure 5 has no training or rollout path in this release.

Aggregate raw episode receipts from one or several nonoverlapping shard directories. Keep the `rollout_config.json` files alongside their receipts. The sweep and plot identify partial runs, including shortened horizons and custom episodes.

```bash
python paper/summarize_runs.py --rollouts outputs/robocasa --output outputs/tables
pip install matplotlib
python paper/plot_robocasa.py --results outputs/tables/robocasa_sweep.csv \
  --output outputs/tables/robocasa_sweep.pdf
```

Fresh timings exclude the shared WAM encoding and include selection, snapping and filling. They use eager inference. The paper reports optimized RTX 3090 timing for neural selection, so timing values can differ. The rollout initializes from published HDF5 states and the frozen episode IDs. The paper also saved extra simulator integration and RNG state for matched starts, so fresh closed-loop results can differ across initialization and rendering versions. The GFLOP columns estimate decoder and learned-selector matrix operations on the first replan of each episode. They exclude shared encoding and policy inference. DINO clustering and SAM 3 compute are left blank in this runner.

## 6. Run Im2Flow2Act robotics evaluation

Use the Im2Flow2Act simulator environment and its released epoch-1800 AnimateFlow generator, decoder, epoch-300 action policy and TAPIR checkpoint. Arrange the files under the upstream checkout as described by Im2Flow2Act. The simulator patch restores recorded object models for rigid-play replay, sets the rollout horizon and suppresses automatic cloth scoring. [Im2Flow2Act installation and downloads](https://github.com/real-stanford/im2Flow2Act#-installation)

```bash
git clone https://github.com/real-stanford/im2Flow2Act.git deps/im2flow2act
git -C deps/im2flow2act checkout f44b368b76195c30bf38074f6419fc8b9f8feb5f
git -C deps/im2flow2act apply "$PWD/patches/im2flow2act-simulator.patch"
mkdir -p deps/im2flow2act/data
curl -fL https://real.stanford.edu/im2flow2act/data/simulation_evaluation.zip \
  -o deps/im2flow2act/data/simulation_evaluation.zip
unzip -n deps/im2flow2act/data/simulation_evaluation.zip -d deps/im2flow2act/data
curl -fL https://real.stanford.edu/im2flow2act/checkpoints.zip -o deps/im2flow2act/checkpoints.zip
unzip -n deps/im2flow2act/checkpoints.zip -d deps/im2flow2act
```

Keep the upstream simulator dependencies in their own environment. Install the selector and CLIP dependencies there for the generation stage.

```bash
conda env create -f deps/im2flow2act/environment.yml
conda run -n im2flow2act pip install timm==1.0.29 safetensors \
  'clip @ git+https://github.com/openai/CLIP.git@d05afc436d78f1c48dc0dbf8e5980a9d471f35f6'
```

Generate trajectories first, then pass them to the frozen upstream policy in the simulator. The generator replaces distinct slots in the native 1,024-position input grid and retains K forecasts. At K=8 the forecasts are transferred to 128 policy points. The `native` method keeps the upstream 1,024-to-128 rule. To use the released selector, replace `outputs/selector/model.safetensors` with `data/models/standard/model.safetensors`. For a single episode, add `--tasks drawer_open --ks 8 --methods ours --episodes 1` to both commands.

```bash
PYTHONPATH="$PWD" conda run -n im2flow2act python -m wheremoves.im2flow2act generate --im2-root deps/im2flow2act \
  --selector outputs/selector/model.safetensors --wheremoves-data data/wheremoves \
  --output outputs/im2flow2act
PYTHONPATH="$PWD" conda run -n im2flow2act python -m wheremoves.im2flow2act evaluate --im2-root deps/im2flow2act \
  --output outputs/im2flow2act
```

Use a new output directory for each experiment and the same task, method, K and episode options in both commands. Existing plans or rollout outcomes are never silently reused. The generator runs all 1,024 slots, so lowering K here does not reduce its compute. The replacement methods use up to 20 action chunks on the three rigid tasks. The native baseline and cloth videos use the upstream limit of 25. Point selection and upsampling are recomputed, so individual query locations may differ from the paper runs.

**Judge cloth folding manually.** The [Im2Flow2Act folding simulator](https://github.com/real-stanford/im2Flow2Act/blob/f44b368b76195c30bf38074f6419fc8b9f8feb5f/im2flow2act/simulation_env/environment/task/folding.py#L154-L156) leaves success to human review. Its `check_success()` always returns false. Open `outputs/im2flow2act/cloth_videos.csv` and review the listed camera videos for each method, K and episode. Video paths are relative to the output directory. Cloth runs produce no success counts or rates. A cloth-only run creates no `results.csv`.

For pick and place, pouring and drawer opening, `results.csv` reports successes from the simulator. The `--wheremoves-data` option uses the prepared query images and pixel support from step 1. Alternatively, pass `--query-pixels` to use saved query-time geometry from simulator trajectory extraction. With the evaluation archive alone, the driver uses the recorded query image and available depth, or all image pixels when depth is absent. That changes the available point set relative to an exact run with the original extracted-query inputs. Provide the upstream intrinsic and camera pose files through `--camera-intrinsics` and `--camera-pose` if they are outside the documented checkout layout.
