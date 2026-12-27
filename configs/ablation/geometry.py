from configs.default import AugmentationConfig, make_config

config = make_config(
    experiment="ablation_geometry",
    output="runs/ablation_geometry",
    augmentation=AugmentationConfig(geometric=True, textural=False, momentum=False),
)
