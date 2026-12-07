import math

def cosine_with_warmup(step: int, warmup_steps: int, total_steps: int, base_lr: float) -> float:
    # TODO: piecewise linear warmup, then half-cosine decay
    if step < 0 or step > total_steps:
        return 0.0

    if step < warmup_steps:
        return float(base_lr * (step / warmup_steps))

    decay_steps = total_steps - warmup_steps
    if decay_steps <= 0:
        return float(base_lr)

    progress = (step - warmup_steps) / decay_steps
    cosine_factor = 0.5 * (1.0 + math.cos(math.pi * progress))
    return float(base_lr * cosine_factor)