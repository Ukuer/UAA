from configs.default import AugmentationConfig, make_config

config = make_config(
    experiment="uaa_p",
    output="runs/uaa_p",
    augmentation=AugmentationConfig(geometric=True, textural=True, momentum=True, serial=False),
)
