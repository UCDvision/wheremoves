# WhereMoves

**Informative and Efficient Point Trajectory WAMs by Anticipating Where Motion Will Occur**

Om Khangaonkar, Ahmadreza Moradipari, Kyungtae Han, Shatadal Mishra, Soheil Kolouri, and Hamed Pirsiavash

[Paper on arXiv](https://arxiv.org/abs/2612.36837) · [Project and demos](https://reachomk.github.io/wheremoves/) · [Model checkpoints](https://huggingface.co/reachomk/wheremoves-models) · [Training and evaluation data](https://huggingface.co/datasets/reachomk/wheremoves-data)

WhereMoves predicts representative pixels and groups other pixels by their anticipated motion. A trajectory world-action model forecasts the representative points and transfers their displacements within each group to condition a robot policy.

## Reproduce the paper

1. [Download prepared data or build it from the upstream datasets](paper/README.md#1-download-and-prepare-the-data)
2. [Train the WhereMoves selector](paper/README.md#2-train-the-wheremoves-selector)
3. [Run trajectory evaluation](paper/README.md#3-run-trajectory-evaluation)
4. [Train the RoboCasa WAM and action policy](paper/README.md#4-train-the-robocasa-wam-and-action-policy)
5. [Run RoboCasa robotics evaluation](paper/README.md#5-run-robocasa-robotics-evaluation)
6. [Run Im2Flow2Act robotics evaluation](paper/README.md#6-run-im2flow2act-robotics-evaluation)

The evaluation scripts build tables and plots from your runs. You can use the released checkpoints or train your own models.

**Im2Flow2Act cloth folding requires manual video review.** The [upstream simulator](https://github.com/real-stanford/im2Flow2Act/blob/f44b368b76195c30bf38074f6419fc8b9f8feb5f/im2flow2act/simulation_env/environment/task/folding.py#L154-L156) always returns false for folding, including successful folds. [Step 6](paper/README.md#6-run-im2flow2act-robotics-evaluation) explains how to find the videos.

## Extract a RoboCasa trajectory window

[robocasa_trajectories/](robocasa_trajectories/) is a standalone tool for retrieving simulator ground-truth tracks from a **video ID**, **zero-based frame index**, and **horizon length**. It reads saved RoboCasa v0.2 states and meshes and returns world-space 3D tracks for the visible pixels of the requested camera. A horizon of 33 includes the query frame and 32 future states.

## Citation

```bibtex
@misc{khangaonkar_wheremoves,
  title = {{WhereMoves}: Informative and Efficient Point Trajectory {WAMs}
           by Anticipating Where Motion Will Occur},
  author = {Khangaonkar, Om and Moradipari, Ahmadreza and
            Han, Kyungtae and Mishra, Shatadal and
            Kolouri, Soheil and Pirsiavash, Hamed},
  year = {2026},
  eprint = {2612.36837},
  archivePrefix = {arXiv},
  primaryClass = {cs.CV},
  url = {https://arxiv.org/abs/2612.36837}
}
```

## License

WhereMoves source code is MIT-licensed. Upstream code, assets, datasets and model weights have their own terms. [Source license](LICENSE) · [Model terms](https://huggingface.co/reachomk/wheremoves-models) · [Data attribution and terms](https://huggingface.co/datasets/reachomk/wheremoves-data#source-attribution)
