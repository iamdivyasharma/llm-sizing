"""Measure real GPU numbers and compare them with the formulas (run on Kaggle or any CUDA GPU).

    python scripts/measure.py --model Qwen/Qwen2.5-1.5B-Instruct --preset qwen2.5-1.5b --gpu t4

For 16-bit, 8-bit and 4-bit weights it records:
  - memory after loading the weights      vs memory.weights()
  - extra memory per generated token (KV) vs memory.kv_cache_per_token()
  - decode tokens/s at batch 1 and 16     vs compute.decode_tokens_per_s()
and writes results/measure_<preset>_<gpu>.json plus a markdown table.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from llmsizing import compute, memory
from llmsizing.specs import GIB, gpu, model


def load(name: str, bits: int):
    import torch
    from transformers import AutoModelForCausalLM, BitsAndBytesConfig

    dtype = torch.float16
    kwargs = {"dtype": dtype, "device_map": {"": 0}}
    if bits == 8:
        kwargs["quantization_config"] = BitsAndBytesConfig(load_in_8bit=True)
    elif bits == 4:
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=dtype
        )
    return AutoModelForCausalLM.from_pretrained(name, **kwargs).eval()


def decode_speed(mdl, batch: int, prompt_len: int = 128, new_tokens: int = 128) -> tuple[float, float]:
    """Return (decode tokens/s across the batch, peak memory GiB during generation)."""
    import torch

    ids = torch.randint(100, 10000, (batch, prompt_len), device="cuda")
    mdl.generate(ids, max_new_tokens=8, do_sample=False, min_new_tokens=8)  # warm-up
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    mdl.generate(ids, max_new_tokens=1, do_sample=False, min_new_tokens=1)  # prefill only
    torch.cuda.synchronize()
    prefill = time.perf_counter() - t0
    t0 = time.perf_counter()
    mdl.generate(ids, max_new_tokens=new_tokens, do_sample=False, min_new_tokens=new_tokens)
    torch.cuda.synchronize()
    total = time.perf_counter() - t0
    return batch * (new_tokens - 1) / max(total - prefill, 1e-6), torch.cuda.max_memory_allocated() / GIB


def kv_per_token(mdl, tokens: int = 2048) -> float:
    """Extra bytes held per cached token, from a long forward pass with use_cache."""
    import torch

    torch.cuda.synchronize()
    base = torch.cuda.memory_allocated()
    ids = torch.randint(100, 10000, (1, tokens), device="cuda")
    with torch.no_grad():
        out = mdl(ids, use_cache=True)
    torch.cuda.synchronize()
    held = torch.cuda.memory_allocated() - base - out.logits.numel() * out.logits.element_size()
    del out
    torch.cuda.empty_cache()
    return held / tokens


def main() -> None:
    import torch

    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="Hugging Face model id")
    ap.add_argument("--preset", required=True, help="llmsizing model preset with the same architecture")
    ap.add_argument("--gpu", required=True, help="llmsizing GPU preset for the card you are on")
    ap.add_argument("--bits", default="16,8,4")
    args = ap.parse_args()
    m, g = model(args.preset), gpu(args.gpu)
    rows = []
    for bits in (int(b) for b in args.bits.split(",")):
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        mdl = load(args.model, bits)
        dtype = {16: "fp16", 8: "int8", 4: "int4"}[bits]
        row = {
            "bits": bits,
            "weights_gib_measured": torch.cuda.memory_allocated() / GIB,
            "weights_gib_predicted": memory.weights(m, dtype) / GIB,
            "kv_kib_per_token_measured": kv_per_token(mdl) / 1024,
            "kv_kib_per_token_predicted": memory.kv_cache_per_token(m, "fp16") / 1024,
        }
        for batch in (1, 16):
            tps, peak = decode_speed(mdl, batch)
            pred = compute.decode_tokens_per_s(m, g, batch, 256, dtype)["tokens_per_s_total"]
            row[f"decode_tps_b{batch}_measured"] = tps
            row[f"decode_tps_b{batch}_predicted_upper"] = pred
            row[f"peak_gib_b{batch}"] = peak
        rows.append(row)
        print(json.dumps(row, indent=2))
        del mdl
    out = Path("results")
    out.mkdir(exist_ok=True)
    stem = f"measure_{args.preset}_{args.gpu}"
    (out / f"{stem}.json").write_text(json.dumps({"model": args.model, "gpu": g.name, "rows": rows}, indent=2))
    lines = [
        "| Weights | Memory measured | predicted | KV KiB/token measured | predicted | "
        "Decode tok/s b=1 measured | upper bound | b=16 measured | upper bound |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for r in rows:
        lines.append(
            f"| {r['bits']}-bit | {r['weights_gib_measured']:.2f} GiB | {r['weights_gib_predicted']:.2f} GiB | "
            f"{r['kv_kib_per_token_measured']:.0f} | {r['kv_kib_per_token_predicted']:.0f} | "
            f"{r['decode_tps_b1_measured']:.0f} | {r['decode_tps_b1_predicted_upper']:.0f} | "
            f"{r['decode_tps_b16_measured']:.0f} | {r['decode_tps_b16_predicted_upper']:.0f} |"
        )
    (out / f"{stem}.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
