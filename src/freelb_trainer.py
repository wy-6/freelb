from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn


@dataclass(frozen=True)
class FreeLBConfig:
    adv_steps: int = 3
    adv_lr: float = 1e-1
    adv_eps: float = 1e-1
    adv_init_mag: float = 5e-2
    adv_max_norm: float = 0.0


def _l2_normalize(grad: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    denom = torch.norm(grad.view(grad.size(0), -1), dim=1).view(-1, 1, 1)
    return grad / (denom + eps)


def _project_delta(delta: torch.Tensor, eps: float) -> torch.Tensor:
    if eps <= 0:
        return delta
    delta_norm = torch.norm(delta.view(delta.size(0), -1), dim=1)
    exceed_mask = delta_norm > eps
    if exceed_mask.any():
        reweights = eps / (delta_norm[exceed_mask] + 1e-8)
        delta[exceed_mask] = delta[exceed_mask] * reweights.view(-1, 1, 1)
    return delta


def _capture_rng_state() -> tuple[torch.Tensor, list[torch.Tensor]]:
    cuda_states = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []
    return torch.get_rng_state(), cuda_states


def _restore_rng_state(cpu_state: torch.Tensor, cuda_states: list[torch.Tensor]) -> None:
    torch.set_rng_state(cpu_state)
    if cuda_states:
        torch.cuda.set_rng_state_all(cuda_states)


def freelb_step(
    model: nn.Module,
    batch: dict[str, torch.Tensor],
    optimizer: torch.optim.Optimizer,
    config: FreeLBConfig,
) -> float:
    """Run one FreeLB update on a batch and return averaged training loss."""
    model.train()
    optimizer.zero_grad()

    input_ids = batch["input_ids"]
    attention_mask = batch["attention_mask"]
    labels = batch["labels"]
    token_type_ids = batch.get("token_type_ids")

    embeds_init = model.get_input_embeddings()(input_ids)
    delta = torch.zeros_like(embeds_init).uniform_(-1, 1)
    if config.adv_init_mag > 0:
        input_lengths = attention_mask.sum(dim=1).clamp(min=1)
        dims = input_lengths * embeds_init.size(-1)
        mag = config.adv_init_mag / torch.sqrt(dims.float())
        delta = delta * mag.view(-1, 1, 1)
    delta = delta * attention_mask.unsqueeze(-1)
    delta.requires_grad_()

    total_loss = 0.0
    dropout_rng_state = _capture_rng_state()
    for step in range(config.adv_steps):
        # FreeLB uses the same dropout mask across inner ascent steps.
        _restore_rng_state(*dropout_rng_state)
        inputs_embeds = embeds_init + delta
        outputs = model(
            attention_mask=attention_mask,
            token_type_ids=token_type_ids,
            inputs_embeds=inputs_embeds,
            labels=labels,
        )
        loss = outputs.loss / config.adv_steps
        total_loss += float(loss.detach().cpu())
        loss.backward()

        if step == config.adv_steps - 1:
            break

        delta_grad = delta.grad.detach()
        if config.adv_max_norm > 0:
            delta_grad = _l2_normalize(delta_grad)
        delta = delta + config.adv_lr * delta_grad
        delta = delta * attention_mask.unsqueeze(-1)
        delta = _project_delta(delta, config.adv_eps)
        embeds_init = embeds_init.detach()
        delta = delta.detach()
        delta.requires_grad_()

    optimizer.step()
    return total_loss


@torch.no_grad()
def evaluate_clean(model: nn.Module, dataloader, device: torch.device) -> tuple[float, float]:
    model.eval()
    correct = 0
    total = 0
    total_loss = 0.0

    for batch in dataloader:
        batch = {key: value.to(device) for key, value in batch.items()}
        outputs = model(**batch)
        logits = outputs.logits
        loss = F.cross_entropy(logits, batch["labels"])
        predictions = logits.argmax(dim=-1)
        correct += int((predictions == batch["labels"]).sum().item())
        total += int(batch["labels"].size(0))
        total_loss += float(loss.cpu()) * batch["labels"].size(0)

    accuracy = correct / total if total else 0.0
    avg_loss = total_loss / total if total else 0.0
    return avg_loss, accuracy
