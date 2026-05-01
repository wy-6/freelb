from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm.auto import tqdm
from transformers import AutoModelForSequenceClassification, AutoTokenizer, DataCollatorWithPadding

ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT))

from src.agnews_utils import LABEL_NAMES, load_agnews_splits
from src.freelb_trainer import FreeLBConfig, evaluate_clean, freelb_step


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train BERT on AG News with FreeLB.")
    parser.add_argument("--model_name", default="bert-base-uncased")
    parser.add_argument("--output_dir", default="outputs/freelb-bert-agnews")
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--train_samples", type=int, default=20000)
    parser.add_argument("--test_samples", type=int, default=7000)
    parser.add_argument("--attack_samples", type=int, default=1000)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--max_length", type=int, default=128)
    parser.add_argument("--max_train_steps", type=int, default=0)
    parser.add_argument("--freelb_steps", type=int, default=3)
    parser.add_argument("--adv_lr", type=float, default=1e-1)
    parser.add_argument("--adv_eps", type=float, default=1e-1)
    parser.add_argument("--adv_init_mag", type=float, default=5e-2)
    parser.add_argument("--adv_max_norm", type=float, default=0.0)
    parser.add_argument("--smoke_test", action="store_true")
    return parser.parse_args()


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def resolve_device(device_name: str) -> torch.device:
    if device_name == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available. Use --device cpu or install a CUDA-enabled PyTorch.")
    return torch.device(device_name)


def apply_smoke_overrides(args: argparse.Namespace) -> None:
    if not args.smoke_test:
        return
    args.train_samples = min(args.train_samples, 64)
    args.test_samples = min(args.test_samples, 64)
    args.attack_samples = min(args.attack_samples, 8)
    args.epochs = 1
    args.batch_size = min(args.batch_size, 4)
    args.max_length = min(args.max_length, 64)
    args.max_train_steps = args.max_train_steps or 2
    args.freelb_steps = min(args.freelb_steps, 2)


def tokenize_dataset(dataset, tokenizer, max_length: int):
    tokenized = dataset.map(
        lambda examples: tokenizer(examples["text"], truncation=True, max_length=max_length),
        batched=True,
    )
    tokenized = tokenized.rename_column("label", "labels")
    tokenized.set_format(type="torch", columns=["input_ids", "attention_mask", "labels"])
    return tokenized


def main() -> None:
    args = parse_args()
    apply_smoke_overrides(args)
    set_seed(args.seed)
    device = resolve_device(args.device)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    splits = load_agnews_splits(
        train_samples=args.train_samples,
        test_samples=args.test_samples,
        attack_samples=args.attack_samples,
        seed=args.seed,
    )

    tokenizer = AutoTokenizer.from_pretrained(args.model_name, use_fast=True)
    model = AutoModelForSequenceClassification.from_pretrained(
        args.model_name,
        num_labels=len(LABEL_NAMES),
        id2label={idx: label for idx, label in enumerate(LABEL_NAMES)},
        label2id={label: idx for idx, label in enumerate(LABEL_NAMES)},
    ).to(device)

    train_dataset = tokenize_dataset(splits.train, tokenizer, args.max_length)
    test_dataset = tokenize_dataset(splits.test, tokenizer, args.max_length)
    collator = DataCollatorWithPadding(tokenizer=tokenizer)
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, collate_fn=collator)
    test_loader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False, collate_fn=collator)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    freelb_config = FreeLBConfig(
        adv_steps=args.freelb_steps,
        adv_lr=args.adv_lr,
        adv_eps=args.adv_eps,
        adv_init_mag=args.adv_init_mag,
        adv_max_norm=args.adv_max_norm,
    )

    global_step = 0
    for epoch in range(args.epochs):
        progress = tqdm(train_loader, desc=f"epoch {epoch + 1}/{args.epochs}")
        for batch in progress:
            batch = {key: value.to(device) for key, value in batch.items()}
            loss = freelb_step(model, batch, optimizer, freelb_config)
            global_step += 1
            progress.set_postfix(loss=f"{loss:.4f}")

            if args.max_train_steps and global_step >= args.max_train_steps:
                break

        eval_loss, eval_acc = evaluate_clean(model, test_loader, device)
        print(f"epoch={epoch + 1} eval_loss={eval_loss:.4f} eval_acc={eval_acc:.4f}")

        if args.max_train_steps and global_step >= args.max_train_steps:
            break

    model.save_pretrained(output_dir)
    tokenizer.save_pretrained(output_dir)
    with (output_dir / "training_args.json").open("w", encoding="utf-8") as f:
        json.dump(vars(args), f, ensure_ascii=False, indent=2)
    print(f"saved model to {output_dir}")


if __name__ == "__main__":
    main()
