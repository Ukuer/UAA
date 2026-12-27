from .iresnet import IResNet, iresnet18, iresnet50


def get_backbone(name: str, *, num_features: int = 512, use_se: bool = False, in_channels: int = 3):
    if use_se:
        raise ValueError("SE blocks are not part of the released UAA checkpoints")
    factories = {"ir18": iresnet18, "ir50": iresnet50}
    if name not in factories:
        raise ValueError(f"Unsupported backbone {name!r}; supported: {sorted(factories)}")
    return factories[name](num_features=num_features, in_channels=in_channels)


def get_identity_encoder(num_features: int = 512):
    return get_backbone("ir18", num_features=num_features, in_channels=1)

__all__ = ["IResNet", "get_backbone", "get_identity_encoder", "iresnet18", "iresnet50"]
