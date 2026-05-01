from __future__ import annotations

from dataclasses import dataclass

from datasets import Dataset, load_dataset


LABEL_NAMES = ["World", "Sports", "Business", "Sci/Tech"]


@dataclass(frozen=True)
class AgNewsSplits:
    train: Dataset
    test: Dataset
    attack: Dataset


def load_agnews_splits(
    train_samples: int,
    test_samples: int,
    attack_samples: int,
    seed: int,
) -> AgNewsSplits:
    """Load shuffled AG News subsets for training, clean test, and attack eval."""
    raw = load_dataset("ag_news")
    train = raw["train"].shuffle(seed=seed).select(range(train_samples))
    test = raw["test"].shuffle(seed=seed).select(range(test_samples))
    attack = test.select(range(min(attack_samples, len(test))))
    return AgNewsSplits(train=train, test=test, attack=attack)
