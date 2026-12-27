from configs.default import AugmentationConfig, make_config

config = make_config(
    experiment="uaa",
    output="runs/uaa",
    augmentation=AugmentationConfig(geometric=True, textural=True, momentum=True, serial=True),
)
