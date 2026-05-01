from __future__ import annotations

import argparse
import random
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from tqdm.auto import tqdm
from transformers import AutoModelForSequenceClassification, AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT))

from src.agnews_utils import LABEL_NAMES, load_agnews_splits


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate FreeLB BERT robustness with TextAttack.")
    parser.add_argument("--model_dir", default="outputs/freelb-bert-agnews")
    parser.add_argument("--attack_method", choices=["textfooler", "textbugger", "all"], default="all")
    parser.add_argument("--output_dir", default="outputs/attacks")
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--train_samples", type=int, default=20000)
    parser.add_argument("--test_samples", type=int, default=7000)
    parser.add_argument("--attack_samples", type=int, default=1000)
    parser.add_argument("--max_length", type=int, default=128)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--query_budget", type=int, default=0)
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
    args.test_samples = min(args.test_samples, 64)
    args.attack_samples = min(args.attack_samples, 4)
    args.max_length = min(args.max_length, 64)
    args.batch_size = min(args.batch_size, 4)


@torch.no_grad()
def clean_accuracy(model, tokenizer, examples, device: torch.device, max_length: int, batch_size: int) -> float:
    model.eval()
    correct = 0
    total = 0

    for start in tqdm(range(0, len(examples), batch_size), desc="clean eval"):
        batch = examples[start : start + batch_size]
        texts = [item["text"] for item in batch]
        labels = torch.tensor([item["label"] for item in batch], device=device)
        encoded = tokenizer(
            texts,
            truncation=True,
            padding=True,
            max_length=max_length,
            return_tensors="pt",
        )
        encoded = {key: value.to(device) for key, value in encoded.items()}
        logits = model(**encoded).logits
        predictions = logits.argmax(dim=-1)
        correct += int((predictions == labels).sum().item())
        total += len(batch)

    return correct / total if total else 0.0


def build_attack(method: str, model_wrapper):
    if method == "textfooler":
        from textattack.attack_recipes import TextFoolerJin2019

        return TextFoolerJin2019.build(model_wrapper)
    if method == "textbugger":
        from textattack.attack_recipes import TextBuggerLi2018

        return TextBuggerLi2018.build(model_wrapper)
    raise ValueError(f"Unsupported attack method: {method}")


def run_attack(args: argparse.Namespace, method: str, model_wrapper, examples, output_dir: Path, clean_acc: float) -> Path:
    from textattack import AttackArgs, Attacker
    from textattack.datasets import Dataset

    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    output_path = output_dir / f"{method}-{timestamp}.txt"
    attack = build_attack(method, model_wrapper)
    dataset = Dataset([(item["text"], int(item["label"])) for item in examples])

    attack_kwargs = {
        "num_examples": len(examples),
        "shuffle": False,
        "random_seed": args.seed,
        "log_to_txt": str(output_path),
        "disable_stdout": False,
    }
    if args.query_budget > 0:
        attack_kwargs["query_budget"] = args.query_budget

    attacker = Attacker(attack, dataset, AttackArgs(**attack_kwargs))
    attacker.attack_dataset()

    with output_path.open("a", encoding="utf-8") as f:
        f.write("\n\n=== Evaluation Metadata ===\n")
        f.write(f"attack_method: {method}\n")
        f.write(f"model_dir: {args.model_dir}\n")
        f.write(f"labels: {LABEL_NAMES}\n")
        f.write(f"seed: {args.seed}\n")
        f.write(f"test_samples: {args.test_samples}\n")
        f.write(f"attack_samples: {len(examples)}\n")
        f.write(f"clean_accuracy_on_attack_subset: {clean_acc:.4f}\n")
        f.write(f"device: {args.device}\n")
    return output_path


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
    examples = [splits.attack[i] for i in range(len(splits.attack))]

    tokenizer = AutoTokenizer.from_pretrained(args.model_dir, use_fast=True)
    model = AutoModelForSequenceClassification.from_pretrained(args.model_dir).to(device)
    clean_acc = clean_accuracy(model, tokenizer, examples, device, args.max_length, args.batch_size)
    print(f"clean accuracy on attack subset: {clean_acc:.4f}")

    from textattack.models.wrappers import HuggingFaceModelWrapper

    model_wrapper = HuggingFaceModelWrapper(model, tokenizer)
    methods = ["textfooler", "textbugger"] if args.attack_method == "all" else [args.attack_method]
    for method in methods:
        output_path = run_attack(args, method, model_wrapper, examples, output_dir, clean_acc)
        print(f"{method} attack log saved to {output_path}")


if __name__ == "__main__":
    main()
