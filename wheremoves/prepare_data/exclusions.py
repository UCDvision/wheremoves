"""Source identifiers omitted from the prepared selector training data."""

# These drawer scenes coincide with evaluation episodes 0 through 19.
DRAWER_SCENES = {
    f"simulation_sphere_demonstration/drawer_open/episode_{i}"
    for i in range(800, 1000, 10)
}

# 83 sequences shared frame or annotation content with the benchmark.
# Four other Human sequences were incomplete.
HUMAN_SEQUENCES = {
    f"data/train/human/human/{name}"
    for name in """
    1334 2869 2906 2920 2922 2925 4809 4825 4844 4864 4884 4901 4913 4950 4963
    4968 4973 4974 4978 5003 5018 5024 5038 5046 5052 5074 5084 5089 5110 5133
    5142 5146 5172 5191 5200 5260 5272 5279 5289 5328 5345 5363 5391 5436 5451
    5458 5461 5488 5507 5512 5515 5516 5528 5552 5571 5578 5595 5614 5616 5625
    5634 5656 5668 5679 5732 5737 5751 5761 5812 5823 5828 5834 5842 5850 5862
    5873 5880 5885 5898 5911 5916 5919 5934 5947 5950 5976 5986
    """.split()
}

# The distributed training set lacks complete labels for these demonstrations.
MICROWAVE_DEMOS = {
    f"v02_all_tasks/TurnOffMicrowave/episode_{demo:06d}"
    for demo in (490, 746, 1216, 1857, 2603, 2911)
}

EXCLUDED = {
    "im2flow2act": DRAWER_SCENES,
    "synthverse": HUMAN_SEQUENCES,
    "robocasa": MICROWAVE_DEMOS,
    "syn4d": set(),
}
