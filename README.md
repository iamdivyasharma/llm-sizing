# llm-sizing

**How much GPU memory does this model need? How long will training take? What does
4-bit quantization actually buy?** This repo answers those with formulas you can
derive on a whiteboard, a small calculator, and measurements that check the formulas
on real GPUs.

```bash
pip install -e ".[dev]"
python -m llmsizing serve --model llama-3.1-8b --gpu a100-80 --context 8192
python -m llmsizing train --model llama-3.1-8b --gpu a100-80 --method full --batch 8 --seq 2048 --tokens 1e8 --gpus 8
```

Models: Qwen2.5 0.5B / 1.5B / 7B, Llama 3.1 8B / 70B. GPUs: T4, L4, A10, A100 40/80 GB, H100 SXM.

## The formulas

### Memory for serving

| Piece | Formula | Llama 3.1 8B |
| --- | --- | --- |
| Weights | parameters x bytes per parameter (bf16 2, int8 1, int4 ~0.5) | 15.0 GiB bf16, ~4 GiB int4 |
| KV cache per token | 2 (K and V) x layers x KV heads x head dim x bytes | 2 x 32 x 8 x 128 x 2 = **128 KiB** |
| KV cache per sequence | per-token x context | 8,192 tokens = **1 GiB** |
| Concurrent sequences | (90% of GPU memory - weights - ~1 GiB overhead) / KV per sequence | 56 sequences at 8k on one A100 80 GB |

Grouped-query attention (8 KV heads for 32 query heads) makes Llama 3.1 8B's cache 4x
smaller than it would otherwise be. At long contexts and high concurrency, **the KV
cache, not the weights, decides how many users fit on a GPU.**

### Memory for training

| Method | Bytes per parameter | Llama 3.1 8B (state only) |
| --- | --- | --- |
| Full fine-tuning, mixed precision + Adam | 2 weights + 2 grads + 4 fp32 master + 4 + 4 Adam = **16** | ~120 GiB: does not fit one 80 GB GPU; shard with FSDP / ZeRO |
| LoRA | 2 for the frozen base + 16 per adapter parameter | ~15 GiB + adapters |
| QLoRA | ~0.5 for the 4-bit base + 16 per adapter parameter | ~4 GiB + adapters: fits a 16 GB T4 |

QLoRA's "4-bit" covers the linear layers only: the embedding and output layer stay unquantized
(fp32 in the usual setup). Plus the **vocabulary logits**: 3 x batch x sequence x vocabulary x 4
bytes, often the biggest activation for short texts. Plus activations, which grow with batch x sequence length. Activation (gradient)
checkpointing keeps only each layer's input and recomputes the rest, trading ~33%
more compute for a large memory cut.

LoRA adapter size on a d_in x d_out matrix is r x (d_in + d_out). For Qwen2.5-1.5B
with r = 16 on all seven linear layers that is **18.46M parameters (1.2%)**.

### Training time

```
FLOPs ~= 6 x parameters x training tokens       (full: 2 forward + 4 backward)
       ~= 4 x parameters x tokens               (LoRA/QLoRA: no weight gradients for the base)
       +  2 x parameters x tokens               (if activation checkpointing reruns the forward)
hours  =  FLOPs / (GPUs x peak FLOP/s x MFU) / 3600
```

MFU (model FLOPs utilisation) is the share of peak the job actually achieves: 30-50%
for well-tuned large runs, far less for small or awkward ones (see the case study).

Example: full fine-tuning Llama 3.1 8B on 100M tokens on 8 x A100 80 GB takes about
**1.8 hours at 40% MFU, 3.6 at 20%**.

### Serving speed

- **Prefill** (reading the prompt) is compute-bound: ~2 x parameters FLOPs per token.
- **Decode** (one new token at a time) is memory-bound: every step reads all the
  weights plus each sequence's KV cache, so
  `tokens/s <= bandwidth / bytes read per step`.
  Llama 3.1 8B in bf16 on an A100 80 GB: ~2 TB/s / 16 GB ~= **80-90 tokens/s** for one user.
- **Batching** shares one weight read across many sequences, so total throughput rises
  almost linearly with batch size until compute or KV memory runs out. That is why
  serving engines like vLLM batch continuously.
- **Quantization** speeds up decode because there are fewer bytes to read: int4 weights
  are ~4x smaller, so single-user decode is up to ~3-4x faster, at some accuracy cost
  that you must measure on your own task.

## Case study: checking the formulas against real runs

[intent-qlora](https://github.com/iamdivyasharma/intent-qlora) fine-tunes Qwen2.5 on 9,772
short banking messages (batch 16, up to 96 tokens) on a Kaggle T4, with adapters (r = 16) on
all seven linear layers. Four configurations, measured:

| Model | Method | Activation checkpointing | Peak GPU memory, measured | Corrected formula | Time per epoch | Test accuracy |
| --- | --- | --- | --- | --- | --- | --- |
| Qwen2.5-1.5B | QLoRA (4-bit base) | on | 5.4 GB | 4.9 GB | 56 min | (adapter lost to a session reset) |
| Qwen2.5-1.5B | QLoRA (4-bit base) | off | **13.7 GB** | 12.5 GB | 43 min | 92.2% |
| Qwen2.5-1.5B | LoRA (16-bit base) | off | **12.1 GB** | 11.4 GB | 41 min | 92.6% |
| Qwen2.5-0.5B | QLoRA (4-bit base) | off | 8.1 GB | 7.4 GB | 15 min | 92.0% |

The trainable-parameter formula, r x (d_in + d_out) per matrix, matched exactly: 18,464,768.

**Finding: QLoRA used more memory than plain LoRA here.** At 1.5B parameters the 16-bit weights
are only 3.1 GB, so 4-bit saves about 2 GB, while the standard QLoRA setup upcasts layer norms and
the embedding to fp32, which costs more than that. QLoRA was also 4% slower and 0.4 points less
accurate. The formula shows where the trade flips:

| Model | LoRA, checkpointing on | QLoRA, checkpointing on | Fits a 16 GB T4 |
| --- | --- | --- | --- |
| Qwen2.5-1.5B | 6.3 GB | 4.9 GB | both |
| Qwen2.5-7B | 19.0 GB | **11.6 GB** | QLoRA only |
| Llama 3.1 8B | 19.5 GB | **11.3 GB** | QLoRA only |

Rule of thumb: QLoRA pays off when the frozen weights dominate memory (7B and up, with
activation checkpointing). For small models, use LoRA in 16-bit.

**What the first formula missed** (it predicted 2.3 GB for the 5.4 GB run):
1. **The vocabulary.** Qwen's 151,936-token vocabulary produces 151,936 output scores per training
   token, kept in fp32 with their softmax and gradient: 1.9-2.8 GB here.
2. **Not everything is 4-bit.** QLoRA quantizes only the linear layers. The embedding (233M
   parameters) stays unquantized, upcast to fp32: 0.9 GB.
3. **Activations of this architecture.** The textbook per-layer formula assumes a GPT block with a
   4x-wide MLP and no adapters. Qwen's SwiGLU MLP is 5.8x wide, and LoRA keeps a dropout copy of the
   input to each adapted matrix plus its mask: about as much again as the base block.
4. **QLoRA activations were ~1.5x LoRA's** in the same job, consistent with the fp32 layer-norm
   upcast. Modelled as a measured factor until profiled.

With these, the formula is within 6-10% of all four runs, always slightly low (allocator
overhead is not modelled). `tests/test_sizing.py` pins it to every measurement.

**Speed:** switching activation checkpointing off cut time per step by ~30% and more than doubled
peak memory (5.4 to 13.7 GB): the compute-for-memory trade, measured. All runs reached only ~2-3%
of the T4's peak FLOPS (MFU): ~60-token sequences are too short to keep the tensor cores busy.
The first attempt was slower still, because Kaggle's T4 x2 made the trainer copy the model to both
GPUs every step (~12 s per step) until it was pinned to one GPU.

## Measuring instead of guessing

`scripts/measure.py` loads a model in 16-, 8- and 4-bit and records weight memory,
KV cache per token, and decode speed at batch 1 and 16, next to the formula's
prediction. On a Kaggle GPU:

```bash
pip install -e ".[measure]"
python scripts/measure.py --model Qwen/Qwen2.5-1.5B-Instruct --preset qwen2.5-1.5b --gpu t4
```

| Weights | Memory measured | predicted | KV KiB/token measured | predicted | Decode tok/s b=1 | upper bound | b=16 | upper bound |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 16-bit | _run me_ | 2.87 GiB | | 28 | | | | |
| 8-bit | | | | | | | | |
| 4-bit | | | | | | | | |

## Interview questions this answers

- *Can we serve Llama 3.1 70B on one A100 80 GB?* Not in bf16 (~141 GB of weights). In
  int4, yes (~35 GiB), with room for ~14 sequences of 8k tokens.
- *Why does our serving cost depend on context length?* KV cache grows linearly with
  tokens per sequence, which cuts how many users share one GPU.
- *Full fine-tune or LoRA for a 7-8B model on one GPU?* Full needs ~16 bytes/param
  (~120 GiB): shard across GPUs. QLoRA needs ~4-6 GiB plus activations: one 16-24 GB GPU.
- *Our job is slower than the estimate. Where do you look?* Compute achieved MFU; then
  check sequence length and batch size, data loading, precision (bf16 support),
  quantization overhead, checkpointing and multi-GPU communication.

## Limits

These are estimates. Activation memory depends on kernels and architecture
(+/- 30%); decode numbers are upper bounds; framework overhead varies by version.
The point is to get within a factor of ~1.5 in a minute, then measure.

## License

MIT
