"""Command line: python -m llmsizing serve|train ...

python -m llmsizing serve --model llama-3.1-8b --gpu a100-80 --context 8192 --weights int4
python -m llmsizing train --model qwen2.5-7b --gpu a100-80 --method qlora --batch 8 --seq 2048 --tokens 2e7
"""

from __future__ import annotations

import argparse

from . import compute, memory
from .specs import GIB, GPUS, MODELS, gpu, model


def _gib(x: float) -> str:
    return f"{x / GIB:,.1f} GiB"


def serve(a) -> None:
    m, g = model(a.model), gpu(a.gpu)
    mem = memory.inference_total(m, a.context, a.batch, a.weights, a.kv)
    fits = mem["total"] <= g.memory_gib * GIB * 0.9
    dec = compute.decode_tokens_per_s(m, g, a.batch, a.context, a.weights, a.kv)
    print(
        f"{m.name} on {g.name} ({g.memory_gib:g} GiB), weights {a.weights}, KV {a.kv}, {a.batch} x {a.context:,} tokens"
    )
    for k in ("weights", "kv_cache", "overhead", "total"):
        print(f"  {k:<10} {_gib(mem[k])}")
    print(f"  fits in 90% of GPU memory: {'yes' if fits else 'NO'}")
    print(f"  KV cache per token: {memory.kv_cache_per_token(m, a.kv) / 1024:,.0f} KiB")
    fit = memory.max_batch(m, g.memory_gib, a.context, a.weights, a.kv)
    print(f"  max concurrent sequences at this context: {fit}")
    print(
        f"  decode: ~{dec['tokens_per_s_total']:,.0f} tokens/s total, ~{dec['tokens_per_s_per_user']:,.0f} per user "
        f"({dec['bound']}-bound upper estimate)"
    )
    print(f"  prefill of {a.context:,} tokens: ~{compute.prefill_seconds(m, g, a.context):.2f} s")


def train(a) -> None:
    m, g = model(a.model), gpu(a.gpu)
    mem = memory.training_total(m, a.method, a.batch, a.seq, a.lora_r, checkpointing=not a.no_checkpointing)
    print(f"{m.name} {a.method} on {g.name} ({g.memory_gib:g} GiB), batch {a.batch} x seq {a.seq}")
    print(f"  trainable params: {mem['trainable'] / 1e6:,.1f}M ({100 * mem['trainable'] / m.params:.2f}%)")
    for k in ("weights", "grads", "optimizer", "activations", "logits", "overhead", "total"):
        print(f"  {k:<11} {_gib(mem[k])}")
    need = mem["total"] / (g.memory_gib * GIB * 0.9)
    print(f"  fits on one GPU: {'yes' if need <= 1 else f'NO (~{need:.1f}x one GPU; shard with FSDP/ZeRO)'}")
    if a.tokens:
        flops = compute.training_flops(m, a.tokens, a.method, checkpointing=not a.no_checkpointing)
        for mfu in (0.2, 0.4):
            h = compute.training_hours(flops, g, a.gpus, mfu)
            print(f"  {a.tokens:,.0f} tokens on {a.gpus} x {g.name} at {mfu:.0%} MFU: {h:,.1f} h")


def main() -> None:
    p = argparse.ArgumentParser(prog="llmsizing")
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("serve")
    t = sub.add_parser("train")
    for q in (s, t):
        q.add_argument("--model", required=True, choices=sorted(MODELS))
        q.add_argument("--gpu", required=True, choices=sorted(GPUS))
    s.add_argument("--context", type=int, default=4096)
    s.add_argument("--batch", type=int, default=1)
    s.add_argument("--weights", default="bf16", choices=["bf16", "fp16", "int8", "int4"])
    s.add_argument("--kv", default="bf16", choices=["bf16", "fp16", "int8"])
    t.add_argument("--method", default="qlora", choices=["full", "lora", "qlora"])
    t.add_argument("--batch", type=int, default=8)
    t.add_argument("--seq", type=int, default=2048)
    t.add_argument("--lora-r", type=int, default=16)
    t.add_argument("--no-checkpointing", action="store_true")
    t.add_argument("--tokens", type=float, help="training tokens (examples x tokens x epochs)")
    t.add_argument("--gpus", type=int, default=1)
    a = p.parse_args()
    (serve if a.cmd == "serve" else train)(a)


if __name__ == "__main__":
    main()
