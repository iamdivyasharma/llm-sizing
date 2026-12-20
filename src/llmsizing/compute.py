"""Training time and serving speed.

Training: FLOPs ~= 6 * N * D for full training (2ND forward, 4ND backward);
LoRA skips the weight gradients of the frozen base, so ~4 * N * D; activation
checkpointing reruns the forward pass, adding 2 * N * D.

Serving: prefill (reading the prompt) is compute-bound, ~2 * N FLOPs per token.
Decoding one token at a time is memory-bound: every step reads all the weights
(and each sequence's KV cache) from GPU memory, so tokens/s is capped by
bandwidth / bytes read. Batching shares one weight read across many sequences,
which is why batch size drives serving cost.
"""

from __future__ import annotations

from .memory import kv_cache, weights
from .specs import GPU, Model


def training_flops(m: Model, tokens: float, method: str = "full", checkpointing: bool = False) -> float:
    per_token = {"full": 6.0, "lora": 4.0, "qlora": 4.0}[method] + (2.0 if checkpointing else 0.0)
    return per_token * m.params * tokens


def training_hours(flops: float, g: GPU, n_gpus: int = 1, mfu: float = 0.4) -> float:
    """Wall-clock hours at a given model FLOPs utilisation (0.3-0.5 is good for big runs)."""
    return flops / (n_gpus * g.tflops_16bit * 1e12 * mfu) / 3600


def achieved_mfu(flops: float, seconds: float, g: GPU, n_gpus: int = 1) -> float:
    """Back out utilisation from a measured run."""
    return flops / seconds / (n_gpus * g.tflops_16bit * 1e12)


def decode_tokens_per_s(
    m: Model,
    g: GPU,
    batch: int = 1,
    context: int = 2048,
    weight_dtype: str = "bf16",
    kv_dtype: str = "bf16",
    efficiency: float = 0.7,
) -> dict[str, float]:
    """Upper-bound decode throughput, the lower of the memory and compute limits."""
    bytes_per_step = weights(m, weight_dtype) + kv_cache(m, context, batch, kv_dtype)
    mem_steps = g.bandwidth_gbs * 1e9 * efficiency / bytes_per_step
    compute_tokens = g.tflops_16bit * 1e12 * efficiency / (2 * m.params)
    total = min(mem_steps * batch, compute_tokens)
    return {
        "tokens_per_s_total": total,
        "tokens_per_s_per_user": total / batch,
        "bound": "memory" if mem_steps * batch < compute_tokens else "compute",
    }


def prefill_seconds(m: Model, g: GPU, prompt_tokens: int, efficiency: float = 0.5) -> float:
    return 2 * m.params * prompt_tokens / (g.tflops_16bit * 1e12 * efficiency)
