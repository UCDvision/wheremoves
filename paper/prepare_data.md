# Build the selector training data from source

This workflow takes the four upstream training collections through query sampling, trajectory extraction, motion filtering and k-medoids clustering. It writes selector training TARs and epoch plans under `data/rebuilt/train`. Use the released selector download in [step 1](README.md#1-download-and-prepare-the-data) to train on the exact distributed shards and epoch order. Both paths use the same downloaded evaluation splits in [step 3](README.md#3-run-trajectory-evaluation).

A source rebuild can produce different labels and a different epoch order as upstream data, simulator versions and clustering change. The [exclusion lists](../wheremoves/prepare_data/exclusions.py) omit 20 sphere demonstrations that match drawer evaluation scenes, 83 SynthVerse Human sequences sharing benchmark content, four incomplete Human sequences and six RoboCasa demonstrations missing from the distributed labels. The same exclusions apply to imported windows with the canonical source IDs.

Run commands from the WhereMoves checkout after installing the environment in step 1. Use CUDA for the full clustering run. Each dataset can be prepared independently.

```bash
pip install 'opencv-python>=4.8,<5'
mkdir -p data/raw
```

## RoboCasa v0.2

Follow the [RoboCasa simulator setup](README.md#robocasa-simulator) to install the simulator and assets. Download the MimicGen demonstrations for selector training. The human archives supply held-out trajectory evaluation and the demonstrations used for policy training. [RoboCasa datasets](https://robocasa.ai/docs/use_cases/downloading_datasets.html)

```bash
python -m wheremoves.download robocasa --sources mimicgen --output data/robocasa
python -m wheremoves.prepare_data build robocasa \
  --input data/robocasa/mimicgen --output data/rebuilt
```

The builder replays saved states and tracks query-visible material points from the three 128×128 cameras. It uses 33 states per query, a stride of 10 states and a 1 mm endpoint motion threshold. Pass one task HDF5 file to `--input` for a subset. Use `--robocasa-cache` to share the intermediate WAM cache with [step 4](README.md#4-train-the-robocasa-wam-and-action-policy).

## Syn4D

Download the V1 stride-5 release with the official reader. Extract the scene archives beside the `mp4` directory. From BEDLAM2, obtain the clothing `.tar` archives and their `archive_map.json`. Place them under `data/raw/syn4d/data/metadata/b2_assetdata_download/clothing/npz`. Follow the conversion guide to generate the animated body vertex caches under `data/raw/syn4d/data/metadata/bedlam2_smpl_npz`. [Syn4D release](https://huggingface.co/datasets/Syn4D/Syn4D/tree/bb08d13faabc0649a4a938030025e9e2b32a6189) · [BEDLAM2 downloads](https://bedlam2.is.tue.mpg.de/) · [BEDLAM2 conversion](https://huggingface.co/datasets/Syn4D/Syn4D/blob/bb08d13faabc0649a4a938030025e9e2b32a6189/code/bedlam2/README.md)

```bash
hf download Syn4D/Syn4D --repo-type dataset \
  --revision bb08d13faabc0649a4a938030025e9e2b32a6189 \
  --include 'data/syn4d_v1_stride_5/**' --include 'data/metadata/**' --include 'code/**' \
  --exclude 'data/syn4d_v1_stride_5/castle.tar.zst' --exclude 'data/syn4d_v1_stride_5/village.tar.zst' \
  --exclude 'data/syn4d_v1_stride_5/mp4/castle/**' --exclude 'data/syn4d_v1_stride_5/mp4/village/**' \
  --local-dir data/raw/syn4d
syn4d=data/raw/syn4d/data/syn4d_v1_stride_5
for archive in "$syn4d"/*.tar.zst; do
  tar -I zstd -xf "$archive" -C "$syn4d"
done
pip install -r data/raw/syn4d/code/visualizer/requirements.txt
python -m wheremoves.prepare_data build syn4d --input "$syn4d" \
  --syn4d-code data/raw/syn4d/code/visualizer \
  --syn4d-metadata data/raw/syn4d/data/metadata --output data/rebuilt
```

The reader reconstructs metric world-space tracks at 640×360. The builder holds out `castle` and `village`, uses 33 consecutive frames with a query stride of 10 and keeps trajectories with more than 1 mm of excursion. Pass `--scenes arena` for a scene subset.

## SynthVerse

Download and extract the Embodied and Human training archives. The benchmark is held out. [SynthVerse training release](https://huggingface.co/datasets/InternRobotics/SynthVerse/tree/97273f51ae8ece58774706e1b327286122524946)

```bash
hf download InternRobotics/SynthVerse --repo-type dataset \
  --revision 97273f51ae8ece58774706e1b327286122524946 \
  --include 'embodied/*.tar.gz' --include 'human/*.tar' --local-dir data/raw/synthverse
mkdir -p data/raw/synthverse-train
for archive in data/raw/synthverse/embodied/*.tar.gz data/raw/synthverse/human/*.tar; do
  tar -xf "$archive" -C data/raw/synthverse-train
done
python -m wheremoves.prepare_data build synthverse \
  --input data/raw/synthverse-train --output data/rebuilt
```

The builder reads the query-visible annotations and repairs the Embodied world-coordinate transform before measuring motion. It uses 49-frame windows with a stride of 20 and a 1 mm excursion threshold. The native image sizes after resizing are 160×120, 256×256 and 320×180.

## Im2Flow2Act

Follow the simulator, patch and checkpoint setup in [step 6](README.md#6-run-im2flow2act-robotics-evaluation). Download the three simulated-play archives and the sphere demonstrations for training. [Im2Flow2Act data downloads](https://real.stanford.edu/im2flow2act/data/)

```bash
im2="$PWD/deps/im2flow2act"
mkdir -p "$im2/data/simulated_play" data/raw/im2flow2act
base=https://real.stanford.edu/im2flow2act/data
for task in rigid articulated deformable; do
  curl -fL --retry 5 -C - "$base/simulated_play/$task.zip" -o "data/raw/im2flow2act/$task.zip"
  unzip -n "data/raw/im2flow2act/$task.zip" -d "$im2/data/simulated_play"
done
curl -fL --retry 5 -C - "$base/simulation_sphere_demonstration.zip" \
  -o data/raw/im2flow2act/simulation_sphere_demonstration.zip
unzip -n data/raw/im2flow2act/simulation_sphere_demonstration.zip -d "$im2/data"

for collection in simulated_play simulation_sphere_demonstration; do
  PYTHONPATH="$PWD" conda run --no-capture-output -n im2flow2act \
    python -m wheremoves.prepare_data.im2flow2act --im2-root "$im2" \
    --collection "$collection" --output data/raw/im2flow2act-windows
done
python -m wheremoves.prepare_data build im2flow2act \
  --input data/raw/im2flow2act-windows --format windows --output data/rebuilt
```

The exporter binds each query image's pixels to simulated material points. It queries every 10 sampled frames and uses all remaining sampled states for the future. Robot, image-region, task-object and motion filters determine the clustering candidates. The exported windows contain simulator tracks and query images.

## Create the epoch plans and train

```bash
python -m wheremoves.prepare_data plan --output data/rebuilt

torchrun --standalone --nproc-per-node=8 -m wheremoves.train_selector \
  --dataset-root data/rebuilt --output outputs/selector
```

The plan uses each eligible query and K pair once per epoch and batches examples of the same resolution, source and K together. The released plans record the original sample order. Rebuilt labels and eligible windows can differ because of simulator, decoder, metadata and clustering differences. Use `--limit` and `--ks 4` on a build to try a small subset. For parallel preparation of a source, choose a common `--parts M` and run `build` once for each `--part` from `0` through `M-1` before generating the plan. Im2Flow2Act replay also accepts these flags independently.

To cluster your own unlabelled windows, use `build ... --format windows`. Each input `.npz` must contain `source_id` (scalar string), `frame` and `camera` (scalar integers), `rgb` (uint8 H×W×3), `xy` (N×2 visible query coordinates in pixel units) and `tracks` (N×T×D). Use D=3 for metric world-space tracks and D=2 for Im2Flow2Act pixel tracks. An optional length-N boolean `candidates` array overrides the motion filter and is required for Im2Flow2Act's task-specific filtering.
