from configs.default import AugmentationConfig, make_config

config = make_config(
    experiment="ablation_texture",
    output="runs/ablation_texture",
    augmentation=AugmentationConfig(geometric=False, textural=True, momentum=False),
)
