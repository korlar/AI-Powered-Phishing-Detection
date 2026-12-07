from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml
from datasets import load_from_disk
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    Trainer,
    TrainingArguments,
)

# Automatically load environment variables from the .env file if available
try:
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:
    pass


def compute_metrics(eval_pred):
    """Calculates accuracy, precision, recall, and F1 score during evaluation."""
    logits, labels = eval_pred
    predictions = np.argmax(logits, axis=-1)

    precision, recall, f1, _ = precision_recall_fscore_support(
        labels, predictions, average="macro", zero_division=0
    )
    acc = accuracy_score(labels, predictions)

    return {"accuracy": acc, "f1": f1, "precision": precision, "recall": recall}


class WeightedLossTrainer(Trainer):
    """Trainer with class-weighted cross-entropy (used only when the config sets class_weights)."""

    def __init__(self, *args, class_weights: list[float], **kwargs):
        super().__init__(*args, **kwargs)
        # The loss below is a per-batch mean that ignores num_items_in_batch, so Trainer must divide it by
        # gradient_accumulation_steps itself (as for the built-in loss used by v1/v2).
        self.model_accepts_loss_kwargs = False
        self.class_weights = torch.tensor(class_weights, dtype=torch.float)

    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        labels = inputs.pop("labels")
        outputs = model(**inputs)
        logits = outputs.logits
        loss_fct = torch.nn.CrossEntropyLoss(
            weight=self.class_weights.to(logits.device, logits.dtype)
        )
        loss = loss_fct(logits.view(-1, logits.size(-1)), labels.view(-1))
        return (loss, outputs) if return_outputs else loss


def train(task: str, config_path: Path, resume: bool = False) -> None:
    """Fine-tunes a RoBERTa-base model for a given task (email or url) using configurations from training.yaml."""
    # Load hyperparameters
    with open(config_path) as f:
        config = yaml.safe_load(f)[task]

    print(f"Loading tokenized dataset from {config['dataset_dir']}...")
    dataset = load_from_disk(config["dataset_dir"])

    # Load HF token from environment variables
    hf_token = os.environ.get("HF_TOKEN")

    print(f"Initializing {config['model_name_or_path']} for {task.upper()} classification...")
    model = AutoModelForSequenceClassification.from_pretrained(
        config["model_name_or_path"], num_labels=config["num_labels"], token=hf_token
    )

    tokenizer = AutoTokenizer.from_pretrained(config["model_name_or_path"], token=hf_token)

    data_collator = DataCollatorWithPadding(tokenizer=tokenizer)

    training_args = TrainingArguments(
        output_dir=config["output_dir"],
        learning_rate=float(config["learning_rate"]),
        per_device_train_batch_size=config["per_device_train_batch_size"],
        per_device_eval_batch_size=config["per_device_eval_batch_size"],
        num_train_epochs=config["num_train_epochs"],
        warmup_ratio=config["warmup_ratio"],
        gradient_accumulation_steps=config["gradient_accumulation_steps"],
        weight_decay=config["weight_decay"],
        eval_strategy="epoch",  # Fixed parameter name for newer transformers versions
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="f1",
        logging_dir=f"runs/{task}",
        logging_steps=100,
        fp16=True,  # Enables Mixed Precision training for significant speedups on modern GPUs
    )

    # Optional class-weighted loss: list of per-class weights in label order (absent = plain loss,
    # exactly as v1/v2 were trained).
    class_weights = config.get("class_weights")
    trainer_cls: type[Trainer] = Trainer
    extra: dict[str, Any] = {}
    if class_weights is not None:
        if len(class_weights) != config["num_labels"]:
            raise ValueError("class_weights must have one entry per label")
        print(f"Using class-weighted loss: {class_weights}")
        trainer_cls, extra = (
            WeightedLossTrainer,
            {"class_weights": [float(w) for w in class_weights]},
        )

    trainer = trainer_cls(
        **extra,
        model=model,
        args=training_args,
        train_dataset=dataset["train"],
        eval_dataset=dataset["validation"],
        processing_class=tokenizer,
        data_collator=data_collator,
        compute_metrics=compute_metrics,
    )

    print(f"Starting {task.upper()} training loop...")
    # resume=True continues from the latest checkpoint in output_dir (e.g. after an interruption)
    train_result = trainer.train(resume_from_checkpoint=True if resume else None)

    # Persist wall-clock training metrics (train_runtime, samples/s) for the paper's compute disclosure.
    Path(config["output_dir"]).mkdir(parents=True, exist_ok=True)
    (Path(config["output_dir"]) / "train_metrics.json").write_text(
        json.dumps(train_result.metrics, indent=2)
    )

    print(f"Training complete! Saving best model to {config['output_dir']}...")
    trainer.save_model(config["output_dir"])
    tokenizer.save_pretrained(config["output_dir"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Fine-tune RoBERTa for email or URL classification"
    )
    parser.add_argument("--task", choices=["email", "url"], required=True, help="Task to train on")
    parser.add_argument("--config", type=Path, default=Path("configs/training.yaml"))
    parser.add_argument(
        "--resume", action="store_true", help="Resume from the latest checkpoint in output_dir"
    )
    args = parser.parse_args()

    train(args.task, args.config, resume=args.resume)
