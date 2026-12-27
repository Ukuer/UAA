from torchvision import transforms
from torchvision.datasets import ImageFolder


def build_transform(image_size: int = 112):
    return transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5] * 3, std=[0.5] * 3),
        ]
    )


class PalmDataset(ImageFolder):
    def __init__(self, root: str, transform=None, target_transform=None):
        super().__init__(root, transform=transform, target_transform=target_transform)
