"""GPU memory: weights, KV cache, training state, activations.

Every function returns bytes. The formulas are the ones you can derive on a
whiteboard; tests pin them to worked examples, and scripts/measure.py checks
them against real GPU measurements.
"""

from __future__ import annotations

from .specs import BYTES, Model

LORA_TARGETS = ("q", "k", "v", "o", "gate", "up", "down")
QLORA_ACTIVATION_FACTOR = 1.5


def weights(m: Model, dtype: str = "bf16") -> float:
    """Parameters x bytes per parameter."""
    return m.params * BYTES[dtype]


def embedding_params(m: Model) -> float:
    """Token embedding plus output layer (one matrix when tied)."""
    return m.vocab * m.hidden * (1 if m.tied else 2)


def logits(m: Model, batch: int, seq: int) -> float:
    """Training holds the output scores over the whole vocabulary for every token in fp32:
    the logits, their softmax and their gradient, about 3 copies. With a 150k vocabulary and
    short sequences this can exceed all other activations combined."""
    return 3 * batch * seq * m.vocab * 4


def kv_cache_per_token(m: Model, dtype: str = "bf16") -> float:
    """K and V, for every layer, for every KV head: 2 * layers * kv_heads * head_dim * bytes."""
    return 2 * m.layers * m.kv_heads * m.head_dim * BYTES[dtype]


def kv_cache(m: Model, tokens: int, batch: int = 1, dtype: str = "bf16") -> float:
    return kv_cache_per_token(m, dtype) * tokens * batch


def lora_params(m: Model, r: int, targets: tuple[str, ...] = LORA_TARGETS) -> int:
    """A LoRA adapter on a d_in x d_out matrix adds r * (d_in + d_out) parameters."""
    q_out, kv_out = m.heads * m.head_dim, m.kv_heads * m.head_dim
    shapes = {
        "q": (m.hidden, q_out),
        "k": (m.hidden, kv_out),
        "v": (m.hidden, kv_out),
        "o": (q_out, m.hidden),
        "gate": (m.hidden, m.intermediate),
        "up": (m.hidden, m.intermediate),
        "down": (m.intermediate, m.hidden),
    }
    per_layer = sum(r * (shapes[t][0] + shapes[t][1]) for t in targets)
    return per_layer * m.layers


def activations(m: Model, batch: int, seq: int, checkpointing: bool = False, flash: bool = True,
                lora: bool = False) -> float:
    """Rough activation memory for training in 16-bit.

    Per layer, without recomputation: seq * batch * hidden * (34 + 5 * heads * seq / hidden)
    bytes (Korthikanti et al., 2022), derived for a GPT block with a 4x-wide MLP. Two
    corrections found by checking against a measured QLoRA run:
    - SwiGLU MLPs wider than 4x (Qwen2.5-1.5B: 5.8x) store more: about 5 extra bytes per
      token per hidden unit for each extra multiple of hidden.
    - LoRA keeps, for each adapted matrix, a dropout copy of its input plus the dropout mask
      (2 + 1 bytes per value): with all seven projections adapted that is 3 x (6 x hidden +
      MLP width) bytes per token per layer, about as much as the whole base block.
    FlashAttention never stores the seq x seq attention matrix, removing the second term.
    With full activation checkpointing only each layer's input is kept (2 * seq * batch *
    hidden bytes per layer). Treat the result as an estimate (+/- 25%).
    """
    sbh = seq * batch * m.hidden
    if checkpointing:
        return 2 * sbh * m.layers
    attn = 0 if flash else 5 * m.heads * seq / m.hidden
    swiglu = 5 * max(0.0, m.intermediate / m.hidden - 4)
    per_layer = sbh * (34 + swiglu + attn)
    if lora:
        per_layer += 3 * seq * batch * (6 * m.hidden + m.intermediate)
    return per_layer * m.layers


def training_state(m: Model, method: str = "full", lora_r: int = 16) -> dict[str, float]:
    """Weights, gradients and Adam state for full fine-tuning, LoRA or QLoRA.

    Full (mixed precision, Adam): 2 (bf16 weights) + 2 (grads) + 4 (fp32 master)
    + 4 + 4 (Adam m, v) = 16 bytes per parameter.
    LoRA: frozen base in bf16 (2 bytes/param) + 16 bytes per adapter parameter.
    QLoRA: frozen base in 4-bit (~0.5 bytes/param) + 16 bytes per adapter parameter. Only the
    linear layers are quantized: the embedding and output layer stay unquantized, and the usual
    QLoRA setup (peft's prepare_model_for_kbit_training) upcasts them to fp32, 4 bytes/param.
    """
    if method == "full":
        return {"weights": m.params * 2, "grads": m.params * 2, "optimizer": m.params * 12, "trainable": m.params}
    if method not in {"lora", "qlora"}:
        raise ValueError("method must be full, lora or qlora")
    adapters = lora_params(m, lora_r)
    if method == "qlora":
        emb = embedding_params(m)
        base = (m.params - emb) * BYTES["int4"] + emb * 4
    else:
        base = weights(m, "bf16")
    return {"weights": base + adapters * 2, "grads": adapters * 2, "optimizer": adapters * 12, "trainable": adapters}


def training_total(
    m: Model, method: str, batch: int, seq: int, lora_r: int = 16, checkpointing: bool = True, overhead_gib: float = 1.0
) -> dict[str, float]:
    state = training_state(m, method, lora_r)
    act = activations(m, batch, seq, checkpointing=checkpointing, lora=method != "full")
    if method == "qlora" and not checkpointing:
        # Measured on Qwen2.5-1.5B (same job, same GPU): QLoRA activations were ~1.5x LoRA's.
        # Likely cause: the standard QLoRA setup upcasts layer norms to fp32, so part of the
        # saved activations are 4 bytes instead of 2. Empirical until profiled.
        act *= QLORA_ACTIVATION_FACTOR
    lg = logits(m, batch, seq)
    total = state["weights"] + state["grads"] + state["optimizer"] + act + lg + overhead_gib * 2**30
    return {**state, "activations": act, "logits": lg, "overhead": overhead_gib * 2**30, "total": total}


def inference_total(
    m: Model,
    context: int,
    batch: int = 1,
    weight_dtype: str = "bf16",
    kv_dtype: str = "bf16",
    overhead_gib: float = 1.0,
) -> dict[str, float]:
    w = weights(m, weight_dtype)
    kv = kv_cache(m, context, batch, kv_dtype)
    return {"weights": w, "kv_cache": kv, "overhead": overhead_gib * 2**30, "total": w + kv + overhead_gib * 2**30}


def max_batch(
    m: Model,
    gpu_memory_gib: float,
    context: int,
    weight_dtype: str = "bf16",
    kv_dtype: str = "bf16",
    usable: float = 0.9,
    overhead_gib: float = 1.0,
) -> int:
    """How many sequences of `context` tokens fit next to the weights (vLLM-style budget)."""
    free = gpu_memory_gib * 2**30 * usable - weights(m, weight_dtype) - overhead_gib * 2**30
    return max(0, int(free // kv_cache(m, context, 1, kv_dtype)))
