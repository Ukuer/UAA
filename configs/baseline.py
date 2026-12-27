from configs.default import AugmentationConfig, make_config

config = make_config(
    experiment="baseline",
    output="runs/baseline",
    augmentation=AugmentationConfig(geometric=False, textural=False, momentum=False),
)
