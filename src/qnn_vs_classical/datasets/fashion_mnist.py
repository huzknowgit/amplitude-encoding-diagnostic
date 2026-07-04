from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from .common import DatasetBundle, make_dataset_bundle

FASHION_MNIST_LABELS = {
    0: "T-shirt/top",
    1: "Trouser",
    2: "Pullover",
    3: "Dress",
    4: "Coat",
    5: "Sandal",
    6: "Shirt",
    7: "Sneaker",
    8: "Bag",
    9: "Ankle boot",
}


def _load_torchvision_fashion_mnist(root: Path) -> tuple[np.ndarray, np.ndarray]:
    try:
        from torchvision.datasets import FashionMNIST
    except ModuleNotFoundError as exc:
        raise ModuleNotFoundError(
            "Fashion-MNIST requires torchvision. Install project dependencies with "
            "`pip install -r requirements.txt`."
        ) from exc

    train = FashionMNIST(root=str(root), train=True, download=True)
    test = FashionMNIST(root=str(root), train=False, download=True)
    data = torch.cat([train.data, test.data], dim=0)
    targets = torch.cat([train.targets, test.targets], dim=0)
    return data.numpy(), targets.numpy()


def load_dataset(
    classes: Sequence[int] | None = None,
    test_size: float = 0.25,
    split_seed: int = 2027,
    data_dir: str | Path | None = None,
    image_size: tuple[int, int] = (8, 8),
    max_per_class: int | None = 1600,
    preprocessing_variant: str = "baseline",
    **_: object,
) -> DatasetBundle:
    """Load a binary Fashion-MNIST task through torchvision.

    The official train and test splits are merged and re-split with the shared
    protocol so every dataset in the suite uses one uniform split procedure.

    ``max_per_class`` caps the number of samples drawn per class (stratified,
    deterministic in ``split_seed``, applied before the train/test split and
    therefore identically for both models). Without the cap the ~14,000-sample
    binary task dwarfs the other datasets' 200-450-sample pools, which would
    make the "5% of training data" condition larger than other datasets' full
    pools and distort the cross-dataset data-efficiency comparison. The default
    of 1,600 per class yields a 2,400-sample training pool at ``test_size=0.25``.
    """

    resolved_classes = (2, 4) if classes is None else (int(classes[0]), int(classes[1]))
    if len(resolved_classes) != 2:
        raise ValueError("Fashion-MNIST experiments require exactly two classes.")

    root = Path(data_dir) if data_dir is not None else Path("data")
    images, labels = _load_torchvision_fashion_mnist(root)
    mask = np.isin(labels, list(resolved_classes))

    if max_per_class is not None:
        if max_per_class < 1:
            raise ValueError("max_per_class must be positive when provided.")
        rng = np.random.default_rng(split_seed)
        keep = np.zeros(len(labels), dtype=bool)
        for class_value in resolved_classes:
            class_indices = np.flatnonzero(mask & (labels == class_value))
            take = min(max_per_class, len(class_indices))
            keep[rng.choice(class_indices, size=take, replace=False)] = True
        mask = keep

    selected = torch.as_tensor(images[mask], dtype=torch.float32).unsqueeze(1) / 255.0
    resized = F.interpolate(selected, size=image_size, mode="bilinear", align_corners=False)
    raw_X = resized.squeeze(1).reshape(resized.shape[0], -1).numpy().astype(np.float32)
    selected_labels = labels[mask].astype(np.int64)

    class_a, class_b = resolved_classes
    display = (
        f"Fashion-MNIST {FASHION_MNIST_LABELS.get(class_a, str(class_a))} "
        f"vs {FASHION_MNIST_LABELS.get(class_b, str(class_b))}"
    )
    return make_dataset_bundle(
        raw_X=raw_X,
        labels=selected_labels,
        classes=resolved_classes,
        dataset_name="fashion_mnist",
        display_name=display,
        source="torchvision.datasets.FashionMNIST",
        test_size=test_size,
        split_seed=split_seed,
        standardize=False,
        preprocessing_variant=preprocessing_variant,
        image_shape=image_size,
        preprocessing=(
            "scale_pixels_by_255",
            f"resize_to_{image_size[0]}x{image_size[1]}",
            *(
                (f"stratified_cap_{max_per_class}_per_class_seed_{split_seed}",)
                if max_per_class is not None
                else ()
            ),
        ),
    )
