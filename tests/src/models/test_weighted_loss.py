"""Class-weighted loss in train_roberta.WeightedLossTrainer (used by the v3 email config)."""

from types import SimpleNamespace

import torch

from src.models.train_roberta import WeightedLossTrainer


class _Model(torch.nn.Module):
    def __init__(self, logits: torch.Tensor):
        super().__init__()
        self.logits = logits

    def forward(self, **_):
        return SimpleNamespace(logits=self.logits)


def _loss(weights: list[float]) -> torch.Tensor:
    trainer = WeightedLossTrainer.__new__(WeightedLossTrainer)  # skip Trainer setup
    trainer.class_weights = torch.tensor(weights)
    logits = torch.tensor([[2.0, 0.5, 0.1], [0.2, 0.3, 1.5], [0.1, 2.0, 0.3]])
    labels = torch.tensor([0, 2, 2])
    return trainer.compute_loss(_Model(logits), {"labels": labels, "input_ids": None})


def test_uniform_weights_equal_plain_cross_entropy():
    logits = torch.tensor([[2.0, 0.5, 0.1], [0.2, 0.3, 1.5], [0.1, 2.0, 0.3]])
    expected = torch.nn.functional.cross_entropy(logits, torch.tensor([0, 2, 2]))
    assert torch.allclose(_loss([1.0, 1.0, 1.0]), expected)


def test_upweighting_a_misclassified_class_raises_loss():
    # the third example (label 2) is misclassified, so up-weighting class 2 must raise the loss
    assert _loss([1.0, 1.0, 3.0]) > _loss([1.0, 1.0, 1.0])


def test_trainer_normalises_loss_for_gradient_accumulation():
    # Trainer divides the loss by gradient_accumulation_steps only when this flag is False.
    from transformers import TrainingArguments

    model = torch.nn.Linear(2, 3)
    args = TrainingArguments(output_dir="/tmp/wlt", gradient_accumulation_steps=2, report_to=[])
    trainer = WeightedLossTrainer(model=model, args=args, class_weights=[1.0, 1.0, 3.0])
    assert trainer.model_accepts_loss_kwargs is False
