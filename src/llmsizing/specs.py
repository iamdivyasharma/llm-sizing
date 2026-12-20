"""Model architectures and GPU datasheet numbers.

Model shapes come from each model's published config.json. GPU numbers are
datasheet peaks for dense (non-sparse) tensor-core math and memory bandwidth;
real jobs reach a fraction of them (that fraction is the MFU).
"""

from __future__ import annotations

from dataclasses import dataclass

GIB = 2**30


@dataclass(frozen=True)
class Model:
    name: str
    params: float  # total parameters
    layers: int
    hidden: int
    heads: int
    kv_heads: int  # fewer than heads = grouped-query attention (smaller KV cache)
    head_dim: int
    intermediate: int  # MLP width (SwiGLU: gate, up, down)
    vocab: int
    tied: bool = False  # input embedding and output layer share one matrix


MODELS: dict[str, Model] = {
    m.name: m
    for m in [
        Model("qwen2.5-0.5b", 0.494e9, 24, 896, 14, 2, 64, 4864, 151936, tied=True),
        Model("qwen2.5-1.5b", 1.54e9, 28, 1536, 12, 2, 128, 8960, 151936, tied=True),
        Model("qwen2.5-7b", 7.62e9, 28, 3584, 28, 4, 128, 18944, 152064),
        Model("llama-3.1-8b", 8.03e9, 32, 4096, 32, 8, 128, 14336, 128256),
        Model("llama-3.1-70b", 70.6e9, 80, 8192, 64, 8, 128, 28672, 128256),
    ]
}


@dataclass(frozen=True)
class GPU:
    name: str
    memory_gib: float
    tflops_16bit: float  # dense FP16/BF16 tensor-core peak
    bandwidth_gbs: float  # memory bandwidth, GB/s
    bf16: bool = True


GPUS: dict[str, GPU] = {
    g.name: g
    for g in [
        GPU("t4", 16, 65, 320, bf16=False),
        GPU("l4", 24, 121, 300),
        GPU("a10", 24, 125, 600),
        GPU("a100-40", 40, 312, 1555),
        GPU("a100-80", 80, 312, 2039),
        GPU("h100-sxm", 80, 989, 3350),
    ]
}

# Bytes per stored value. int4 adds per-group scales (e.g. one 16-bit scale per
# 64 weights adds 0.25 bit), so we round its effective size up slightly.
BYTES = {"fp32": 4.0, "bf16": 2.0, "fp16": 2.0, "int8": 1.0, "int4": 0.53}


def model(name: str) -> Model:
    try:
        return MODELS[name]
    except KeyError:
        raise KeyError(f"unknown model {name!r}; choose from {sorted(MODELS)}") from None


def gpu(name: str) -> GPU:
    try:
        return GPUS[name]
    except KeyError:
        raise KeyError(f"unknown GPU {name!r}; choose from {sorted(GPUS)}") from None
