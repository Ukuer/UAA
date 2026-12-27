from configs.default import AugmentationConfig, make_config

config = make_config(
    experiment="ablation_without_momentum",
    output="runs/ablation_without_momentum",
    augmentation=AugmentationConfig(geometric=True, textural=True, momentum=False),
)
