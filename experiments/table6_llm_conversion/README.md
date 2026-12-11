# Tables 6 and 7: exact TG conversion of pretrained LLMs

Two architectural rewrites, no fine-tuning and no calibration data:

1. every attention softmax becomes σ(z_i − LSE(z_−i)) (Eq. 11, `tg.softmax`), an exact identity;
2. every FFN activation becomes its TG instance: SiLU exactly (`TGK2`), GELU approximately (K=2).

Perplexity is measured for the softmax baseline, each rewrite alone and both together
(Table 7), on the first 200K WikiText-2 test tokens and 32 × 1024 OpenWebText tokens, sequence
length 1024, fp32. A structural audit confirms that no original softmax or activation remains.

## Run

```bash
python reproduce.py table6 --eval
python experiments/table6_llm_conversion/convert_and_eval.py --models smollm_135m tinyllama gpt2 --also_swap_act
```

Models load from the Hugging Face Hub with `attn_implementation="eager"` so attention goes
through `F.softmax`. OPT-125M is also supported (`--models opt_125m`); it is not in the paper.

## Expected numbers

| Model | WikiText-2: softmax / LSE-θ / TG-act / both | OpenWebText: softmax / both |
|---|---|---|
| SmolLM-135M | 20.295 / 20.295 / 20.295 / 20.295 | 21.715 / 21.715 |
| TinyLlama-1.1B | 10.160 / 10.160 / 10.160 / 10.160 | 9.343 / 9.343 |
| GPT-2 124M | 29.249 / 29.249 / 29.314 / 29.314 | 21.037 / 21.215 |

Recorded run: `data/results/table6_llm_conversion.json`. Minutes per model on a GPU; on CPU about
an hour for the two small models and four for TinyLlama.
