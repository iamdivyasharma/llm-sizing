import pytest

from llmsizing import compute, memory
from llmsizing.specs import GIB, gpu, model

L8, Q15, L70 = model("llama-3.1-8b"), model("qwen2.5-1.5b"), model("llama-3.1-70b")


def test_kv_cache_llama8b():
    # 2 (K,V) * 32 layers * 8 KV heads * 128 dims * 2 bytes = 128 KiB per token
    assert memory.kv_cache_per_token(L8) == 131072
    assert memory.kv_cache(L8, 8192) == 1 * GIB  # 8k tokens = 1 GiB per sequence


def test_gqa_shrinks_kv_cache():
    # If Llama-3.1-8B used one KV head per query head (32 instead of 8) its cache would be 4x
    assert memory.kv_cache_per_token(L8) * 4 == 2 * 32 * 32 * 128 * 2


def test_weights_by_precision():
    assert memory.weights(L70, "bf16") / 1e9 == pytest.approx(141.2, rel=1e-3)  # needs 2 x 80 GB
    assert memory.weights(L70, "int4") / GIB < 40  # one 80 GB GPU


def test_lora_params_qwen15b():
    # per layer: q,o 16*(1536+1536); k,v 16*(1536+256); gate,up,down 16*(1536+8960)
    assert memory.lora_params(Q15, 16) == 659_456 * 28 == 18_464_768


def test_full_finetune_is_16_bytes_per_param():
    s = memory.training_state(L8, "full")
    assert (s["weights"] + s["grads"] + s["optimizer"]) / L8.params == 16


def test_qlora_much_smaller_than_full():
    full = memory.training_total(L8, "full", batch=1, seq=2048)["total"]
    q = memory.training_total(L8, "qlora", batch=1, seq=2048)["total"]
    assert full / GIB > 100 and q / GIB < 16


def test_checkpointing_cuts_activations():
    assert memory.activations(L8, 8, 2048, checkpointing=True) < memory.activations(L8, 8, 2048) / 10


def test_training_time_formula():
    flops = compute.training_flops(model("qwen2.5-0.5b"), 1e9)  # 6 * 0.494e9 * 1e9
    assert flops == pytest.approx(2.964e18)
    hours = compute.training_hours(flops, gpu("a100-80"), mfu=0.4)
    assert hours == pytest.approx(2.964e18 / (312e12 * 0.4) / 3600)


def test_decode_memory_bound_at_batch_1():
    d = compute.decode_tokens_per_s(L8, gpu("a100-80"), batch=1, context=1024)
    assert d["bound"] == "memory"
    # ~16 GB of weights read per token on ~2 TB/s at 70% -> roughly 85-90 tokens/s
    assert 70 < d["tokens_per_s_total"] < 100


def test_int4_decodes_faster_than_bf16():
    a = compute.decode_tokens_per_s(L8, gpu("l4"), weight_dtype="bf16")["tokens_per_s_total"]
    b = compute.decode_tokens_per_s(L8, gpu("l4"), weight_dtype="int4")["tokens_per_s_total"]
    assert b > 3 * a


def test_max_batch():
    assert memory.max_batch(L8, 80, 8192) > 40
    assert memory.max_batch(L70, 80, 8192) == 0  # 70B bf16 weights alone exceed one GPU


def test_unknown_names():
    with pytest.raises(KeyError):
        model("gpt-9")
    with pytest.raises(ValueError):
        memory.training_state(L8, "prompt-tuning")


def test_matches_measured_qlora_run():
    # intent-qlora on a Kaggle T4: Qwen2.5-1.5B, QLoRA r=16 all linear, batch 16, ~64-96 tokens.
    # Measured: 18,464,768 trainable parameters; peak allocated 5.4 GB.
    assert memory.lora_params(Q15, 16) == 18_464_768
    lo = memory.training_total(Q15, "qlora", 16, 64, overhead_gib=0)["total"] / 1e9
    hi = memory.training_total(Q15, "qlora", 16, 96, overhead_gib=0)["total"] / 1e9
    assert lo < 5.4 * 1.0 and hi > 5.4 * 0.85  # within ~15% below the measurement


def test_logits_dominate_small_batches_of_short_text():
    t = memory.training_total(Q15, "qlora", 16, 64)
    assert t["logits"] > t["activations"] * 10


MEASURED = [  # (model, method, activation checkpointing, peak GB on a Kaggle T4); batch 16, <= 96 tokens
    ("qwen2.5-1.5b", "qlora", True, 5.40),
    ("qwen2.5-1.5b", "qlora", False, 13.68),
    ("qwen2.5-1.5b", "lora", False, 12.08),
    ("qwen2.5-0.5b", "qlora", False, 8.14),
]


@pytest.mark.parametrize(("name", "method", "ckpt", "measured"), MEASURED)
def test_formula_within_15_percent_of_measured_runs(name, method, ckpt, measured):
    pred = memory.training_total(model(name), method, 16, 96, checkpointing=ckpt, overhead_gib=0)["total"] / 1e9
    assert 0.85 * measured < pred <= measured  # slightly low: allocator overhead is not modelled


def test_qlora_saves_memory_only_when_weights_dominate():
    small_no_ckpt = [memory.training_total(Q15, m, 16, 96, checkpointing=False)["total"] for m in ("lora", "qlora")]
    big_ckpt = [memory.training_total(L8, m, 16, 96, checkpointing=True)["total"] for m in ("lora", "qlora")]
    assert small_no_ckpt[1] > small_no_ckpt[0]  # measured too: 13.7 vs 12.1 GB
    assert big_ckpt[1] < 0.65 * big_ckpt[0]


def test_lora_inputs_roughly_double_activations():
    base = memory.activations(Q15, 16, 96)
    assert 1.8 < memory.activations(Q15, 16, 96, lora=True) / base < 2.3
