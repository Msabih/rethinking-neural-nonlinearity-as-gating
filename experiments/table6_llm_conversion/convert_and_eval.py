"""Exact softmax → sigmoid conversion via the Bridle identity.

Demonstrates that any pretrained Transformer is *already* a threshold-gated
sigmoid Transformer:

    softmax(z)_i = σ(z_i - LSE(z_{-i}))

where LSE(z_{-i}) = log(Σ_{j≠i} exp(z_j)). Numerically stable form:

    LSE(z_{-i}) = LSE(z) + log(1 - softmax(z)_i)

We monkey-patch torch.nn.functional.softmax during the forward pass to use this
identity. We also (optionally) replace every GELU/SiLU activation in the MLPs
with TGK2(init_mode=...) which is constructed to match the original activation
at init.

Result: PPL identical to softmax baseline (within fp tolerance), with NO training.

Models tested (all with attn_implementation='eager' to force F.softmax path):
  - GPT-2 124M           (gpt2)
  - SmolLM-135M          (HuggingFaceTB/SmolLM-135M)
  - OPT-125M             (facebook/opt-125m)
  - TinyLlama 1.1B       (TinyLlama/TinyLlama-1.1B-intermediate-step-1431k-3T)

Eval (Tables 6 and 7): the first 200K WikiText-2 test tokens and 32 x 1024 OpenWebText tokens,
sequence length 1024, fp32. OPT-125M is supported but not reported in the paper.
"""
import os
os.environ['PYTHONUNBUFFERED'] = '1'
import sys, math, time, json, argparse, contextlib
from pathlib import Path
import torch
import torch.nn as nn
import torch.nn.functional as F

SUBMISSION_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(SUBMISSION_ROOT))

# tg.activation:TGLActivation supports mode='hard' for exact ReLU/Hardtanh.
# We use tg.tgk2:TGK2 for soft GELU/SiLU init (already exact for SiLU), and
# TGLActivation in hard mode for ReLU so the substitution is algebraically exact.
from tg.tgk2 import TGK2
from tg.activation import TGLActivation

P = lambda *a, **k: print(*a, **k, flush=True)



# ───────────────────────────────────────────────────────────────────────────────
# LSE-θ sigmoid: exact softmax replacement via Bridle identity
# ───────────────────────────────────────────────────────────────────────────────

from tg.softmax import lse_theta_softmax as lse_theta_softmax_replacement, patch_softmax  # noqa: E402

patch_softmax_with_lse_theta = patch_softmax


# ───────────────────────────────────────────────────────────────────────────────
# TGL activation replacement
# ───────────────────────────────────────────────────────────────────────────────

def _gather_target_types(init_mode):
    """Return tuple of nn.Module subclasses that count as the target activation."""
    # Always include the stdlib types
    targets = {
        'gelu': [nn.GELU],
        'silu': [nn.SiLU],
        'relu': [nn.ReLU],
    }[init_mode]
    # Add HF custom variants
    try:
        import transformers.activations as ha
        if init_mode == 'gelu':
            for n in ('NewGELUActivation', 'GELUActivation', 'FastGELUActivation',
                      'QuickGELUActivation', 'AccurateGELUActivation',
                      'ClippedGELUActivation', 'GELUTanh', 'PytorchGELUTanh'):
                if hasattr(ha, n): targets.append(getattr(ha, n))
        elif init_mode == 'silu':
            for n in ('SiLUActivation',):
                if hasattr(ha, n): targets.append(getattr(ha, n))
        elif init_mode == 'relu':
            # OPT actually uses nn.ReLU, but be defensive
            pass
    except ImportError:
        pass
    return tuple(targets)


def _build_replacement(init_mode, num_features, ref_param):
    """Build the per-feature TG replacement module.

    For GELU/SiLU we use TGK2 (soft, K=2 nested gating) with init_mode-equivalent
    parameterization. For SiLU this is exact; for GELU it's the
    Hendrycks-Gimpel approximation (≤0.3% error per element).

    For ReLU we use TGLActivation(K=2, mode='hard') which gives the strict step
    function: gate = (x >= 0).float(), output = (1-gate)*0 + gate*x = ReLU(x).
    This is algebraically exact.
    """
    if init_mode == 'relu':
        new_act = TGLActivation(K=2, init_activation='relu', mode='hard',
                                theta_trainable=False, tau_trainable=False)
        # TGLActivation has scalar params (no per-feature dim) — that's fine for
        # a strict hard-relu where every channel uses the same threshold = 0.
    else:
        new_act = TGK2(num_features=num_features, init_mode=init_mode)
    if ref_param is not None:
        new_act = new_act.to(dtype=ref_param.dtype, device=ref_param.device)
    return new_act


def replace_activations_with_tgk2(model, init_mode):
    """Walk the model and replace every matching activation module with our TG form.

    init_mode='relu' uses hard-gate TGLActivation (algebraically exact).
    init_mode='silu' uses TGK2(silu) (exact at init).
    init_mode='gelu' uses TGK2(gelu) (Hendrycks-Gimpel approx, ≤0.3% per-element error).

    Returns: (n_replaced, list_of_swapped_modules).
    """
    target_types = _gather_target_types(init_mode)
    swapped = []

    def _walk(module, prefix=''):
        for name, child in list(module.named_children()):
            if isinstance(child, target_types):
                num_features = _infer_num_features(module, name)
                if num_features is None and init_mode != 'relu':
                    # ReLU doesn't need num_features (scalar params); soft modes do
                    P(f'    WARN: could not infer num_features for {prefix}.{name}, skipping')
                    continue
                ref_param = next(module.parameters(), None)
                if ref_param is None:
                    ref_param = next(model.parameters())
                new_act = _build_replacement(init_mode, num_features or 1, ref_param)
                setattr(module, name, new_act)
                swapped.append((prefix + '.' + name if prefix else name,
                                child.__class__.__name__))
            else:
                _walk(child, prefix + '.' + name if prefix else name)
    _walk(model)
    return len(swapped), swapped


def _infer_num_features(parent, act_name):
    """Look at the parent MLP block and figure out the activation's input dim.

    Heuristics for common HF MLP layouts:
      - GPT-2:    c_fc (Conv1D) → act → c_proj. c_fc.nf is the 4d output.
      - OPT:      fc1 → activation_fn → fc2. fc1.out_features is 4d.
      - Llama:    gate_proj/up_proj/down_proj. SiLU is on the gate_proj output → up_proj.
                  silu input is gate_proj(x), so dim = gate_proj.out_features.
      - Generic:  look for a Linear sibling whose out_features matches.
    """
    # GPT-2 path: parent has c_fc with .nf
    if hasattr(parent, 'c_fc') and hasattr(parent.c_fc, 'nf'):
        return parent.c_fc.nf
    # OPT path: parent has fc1 (Linear)
    if hasattr(parent, 'fc1') and isinstance(parent.fc1, nn.Linear):
        return parent.fc1.out_features
    # Llama family: parent has gate_proj
    if hasattr(parent, 'gate_proj') and isinstance(parent.gate_proj, nn.Linear):
        return parent.gate_proj.out_features
    # Generic: look for any nn.Linear sibling
    for sibling_name, sibling in parent.named_children():
        if sibling_name == act_name:
            continue
        if isinstance(sibling, nn.Linear):
            return sibling.out_features
    return None


# ───────────────────────────────────────────────────────────────────────────────
# Eval harness (small, generic)
# ───────────────────────────────────────────────────────────────────────────────

def eval_ppl(model, chunks, device, label='', use_lse_theta=False):
    """Compute PPL over a list of [seq_len] long-tensors. Forward in fp32 (no autocast)
    for the LSE-θ identity to be numerically meaningful at the precision we claim."""
    model.eval()
    nlls = 0.0
    n_tok = 0
    ctx = patch_softmax_with_lse_theta() if use_lse_theta else contextlib.nullcontext()
    t0 = time.time()
    with torch.no_grad(), ctx:
        for chunk in chunks:
            ids = chunk.unsqueeze(0).to(device)
            out = model(ids, labels=ids)
            nlls += out.loss.item() * ids.numel()
            n_tok += ids.numel()
    ppl = math.exp(nlls / n_tok)
    P(f'    {label:>20s}: ppl={ppl:.4f}  ({time.time()-t0:.1f}s, n_tok={n_tok})')
    return ppl


def load_chunks_owt(tokenizer, seq_len, n_chunks, max_docs=4096):
    from datasets import load_dataset
    ds = load_dataset('Skylion007/openwebtext', split='train', streaming=True)
    buf = []
    eos = tokenizer.eos_token_id or 0
    needed = seq_len * n_chunks
    docs = 0
    for item in ds:
        docs += 1
        if docs > max_docs: break
        toks = tokenizer(item['text'], return_attention_mask=False)['input_ids']
        buf.extend(toks); buf.append(eos)
        if len(buf) >= needed: break
    return [torch.tensor(buf[i:i+seq_len], dtype=torch.long)
            for i in range(0, n_chunks*seq_len, seq_len)]


def load_chunks_wikitext(tokenizer, seq_len, max_tokens=200_000):
    from datasets import load_dataset
    ds = load_dataset('Salesforce/wikitext', 'wikitext-2-raw-v1', split='test')
    toks = []
    for item in ds:
        toks.extend(tokenizer(item['text'], return_attention_mask=False)['input_ids'])
        if len(toks) >= max_tokens: break
    toks = toks[:max_tokens]
    return [torch.tensor(toks[i:i+seq_len], dtype=torch.long)
            for i in range(0, len(toks) - seq_len, seq_len)]


# ───────────────────────────────────────────────────────────────────────────────
# Conversion-completeness verifier
# ───────────────────────────────────────────────────────────────────────────────

def verify_no_residual_softmax_or_activation(model, expected_act_kind):
    """Walk the model and confirm:
      1. No vanilla GELU/SiLU/ReLU/SiLUActivation/etc. remain — every activation
         is either TGK2 (our soft TG-K=2) or TGLActivation (our hard TG-K=2).
      2. No nn.Softmax instance remains. (We do NOT detect F.softmax calls
         hidden inside .forward — those go through our monkey-patched torch.softmax
         at runtime; this function is a static structural audit.)

    Returns: (ok: bool, report: dict).
    """
    target_pollutants = {
        'gelu':  ('nn.GELU', nn.GELU),
        'silu':  ('nn.SiLU', nn.SiLU),
        'relu':  ('nn.ReLU', nn.ReLU),
        'softmax': ('nn.Softmax', nn.Softmax),
    }
    # Plus HF custom variants
    try:
        import transformers.activations as ha
        hf_custom = []
        for n in ('NewGELUActivation', 'GELUActivation', 'FastGELUActivation',
                  'QuickGELUActivation', 'AccurateGELUActivation',
                  'ClippedGELUActivation', 'GELUTanh', 'PytorchGELUTanh',
                  'SiLUActivation', 'MishActivation'):
            if hasattr(ha, n): hf_custom.append((f'transformers.activations.{n}', getattr(ha, n)))
    except ImportError:
        hf_custom = []

    residual = []
    tg_count = 0
    for name, mod in model.named_modules():
        cls = mod.__class__
        cname = f'{cls.__module__}.{cls.__name__}'
        # Count our TG modules
        if cls.__name__ in ('TGK2', 'TGLActivation'):
            tg_count += 1
            continue
        # Check pollutants
        for kind, (label, T) in target_pollutants.items():
            if isinstance(mod, T):
                residual.append({'name': name, 'kind': kind, 'class': label})
        for label, T in hf_custom:
            if isinstance(mod, T):
                residual.append({'name': name, 'kind': 'hf_activation', 'class': label})

    report = {
        'tg_modules_found': tg_count,
        'residual_pollutants': residual,
        'expected_activation_kind': expected_act_kind,
    }
    return (len(residual) == 0, report)


# ───────────────────────────────────────────────────────────────────────────────
# Main per-model runner
# ───────────────────────────────────────────────────────────────────────────────

MODEL_CFG = {
    'gpt2':       {'hf': 'gpt2',                                                 'act': 'gelu',  'seq': 1024},
    'smollm_135m':{'hf': 'HuggingFaceTB/SmolLM-135M',                            'act': 'silu',  'seq': 1024},
    'opt_125m':   {'hf': 'facebook/opt-125m',                                    'act': 'relu',  'seq': 1024},
    'tinyllama':  {'hf': 'TinyLlama/TinyLlama-1.1B-intermediate-step-1431k-3T',  'act': 'silu',  'seq': 1024},
}


def run_one(model_key, args, device='cuda'):
    cfg = MODEL_CFG[model_key]
    P(f'\n{"="*70}')
    P(f'  Model: {model_key}  ({cfg["hf"]})')
    P(f'  Activation: {cfg["act"]}, seq_len={cfg["seq"]}')
    P(f'{"="*70}')

    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(cfg['hf'])
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token if tok.eos_token else tok.unk_token
    model = AutoModelForCausalLM.from_pretrained(
        cfg['hf'], torch_dtype=torch.float32, attn_implementation='eager'
    ).to(device)

    seq_len = cfg['seq']
    P('  Loading eval chunks...')
    chunks_wt2 = load_chunks_wikitext(tok, seq_len, max_tokens=args.max_tokens)
    chunks_owt = load_chunks_owt(tok, seq_len, n_chunks=args.owt_chunks, max_docs=4096)
    P(f'  wt2={len(chunks_wt2)} chunks, owt={len(chunks_owt)} chunks')

    res = {'model': model_key, 'hf': cfg['hf'], 'activation': cfg['act'],
           'seq_len': seq_len}

    # 1. Softmax baseline (unmodified model, F.softmax untouched)
    P('\n  [1/4] Softmax baseline (no patches)...')
    res['softmax_wt2'] = eval_ppl(model, chunks_wt2, device, label='softmax/wt2',
                                    use_lse_theta=False)
    res['softmax_owt'] = eval_ppl(model, chunks_owt, device, label='softmax/owt',
                                    use_lse_theta=False)

    # 2. LSE-θ sigmoid (replace softmax via Bridle identity)
    P('\n  [2/4] LSE-θ sigmoid attention (no activation change)...')
    res['lsetheta_wt2'] = eval_ppl(model, chunks_wt2, device, label='lse-theta/wt2',
                                     use_lse_theta=True)
    res['lsetheta_owt'] = eval_ppl(model, chunks_owt, device, label='lse-theta/owt',
                                     use_lse_theta=True)

    # 3. TGL activation replacement (softmax kept)
    if args.also_swap_act:
        P(f'\n  [3/4] TGK2(init=\'{cfg["act"]}\') activation replacement '
          f'(softmax kept)...')
        n_swap, _ = replace_activations_with_tgk2(model, cfg['act'])
        P(f'    swapped {n_swap} activation modules')
        res['n_act_swapped'] = n_swap

        # Structural audit: confirm no vanilla softmax/GELU/SiLU/ReLU remain
        ok, report = verify_no_residual_softmax_or_activation(model, cfg['act'])
        res['post_swap_audit'] = report
        if ok:
            P(f'    ✓ post-swap audit clean: {report["tg_modules_found"]} TG modules, '
              f'0 residual {cfg["act"]}/softmax modules')
        else:
            P(f'    ✗ post-swap audit found {len(report["residual_pollutants"])} residual modules:')
            for r in report['residual_pollutants'][:10]:
                P(f'        - {r["name"]} ({r["class"]})')

        res['tglact_wt2'] = eval_ppl(model, chunks_wt2, device, label='tgl-act/wt2',
                                       use_lse_theta=False)
        res['tglact_owt'] = eval_ppl(model, chunks_owt, device, label='tgl-act/owt',
                                       use_lse_theta=False)

        # 4. Both: LSE-θ sigmoid + TGK2 activations
        P('\n  [4/4] LSE-θ sigmoid + TGK2 activations (full conversion)...')
        res['both_wt2'] = eval_ppl(model, chunks_wt2, device, label='both/wt2',
                                     use_lse_theta=True)
        res['both_owt'] = eval_ppl(model, chunks_owt, device, label='both/owt',
                                     use_lse_theta=True)
    else:
        P('  [3-4/4] Skipped activation swap (--also_swap_act not set)')

    # Summary diff
    P(f'\n  Summary for {model_key}:')
    P(f'    softmax baseline   wt2={res["softmax_wt2"]:.4f}  owt={res["softmax_owt"]:.4f}')
    P(f'    LSE-θ sigmoid      wt2={res["lsetheta_wt2"]:.4f}  owt={res["lsetheta_owt"]:.4f}')
    P(f'    Δ (LSE-θ − soft)   wt2={res["lsetheta_wt2"]-res["softmax_wt2"]:+.6f}  '
      f'owt={res["lsetheta_owt"]-res["softmax_owt"]:+.6f}')
    if args.also_swap_act:
        P(f'    + TGL act          wt2={res["tglact_wt2"]:.4f}  owt={res["tglact_owt"]:.4f}')
        P(f'    Δ (act vs soft)    wt2={res["tglact_wt2"]-res["softmax_wt2"]:+.6f}  '
          f'owt={res["tglact_owt"]-res["softmax_owt"]:+.6f}')
        P(f'    full conversion    wt2={res["both_wt2"]:.4f}  owt={res["both_owt"]:.4f}')
        P(f'    Δ (full vs soft)   wt2={res["both_wt2"]-res["softmax_wt2"]:+.6f}  '
          f'owt={res["both_owt"]-res["softmax_owt"]:+.6f}')

    del model
    torch.cuda.empty_cache()
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--models', nargs='+',
                    default=['gpt2', 'smollm_135m', 'opt_125m', 'tinyllama'],
                    choices=list(MODEL_CFG.keys()))
    ap.add_argument('--max_tokens', type=int, default=200_000,
                    help='Max tokens for WikiText-2 eval slice.')
    ap.add_argument('--owt_chunks', type=int, default=32,
                    help='Number of OWT chunks to eval on.')
    ap.add_argument('--also_swap_act', action='store_true',
                    help='Also replace GELU/SiLU/ReLU activations with TGK2 init-equivalent.')
    ap.add_argument('--device', default=None, help='cuda or cpu (default: auto)')
    ap.add_argument('--out', default=str(SUBMISSION_ROOT / 'repro_outputs' / 'table6_llm_conversion.json'),
                    help='output JSON (the shipped results are data/results/table6_llm_conversion.json)')
    args = ap.parse_args()

    device = args.device or ('cuda' if torch.cuda.is_available() and torch.cuda.mem_get_info()[0] > 2 * 1024**3 else 'cpu')
    P(f'using device: {device}')
    torch.manual_seed(42)

    results = []
    for mk in args.models:
        try:
            r = run_one(mk, args, device=device)
            results.append(r)
        except Exception as e:
            P(f'  ERROR on {mk}: {type(e).__name__}: {e}')
            results.append({'model': mk, 'error': f'{type(e).__name__}: {e}'})

    # Final table
    P('\n' + '═'*70)
    P('  FINAL TABLE')
    P('═'*70)
    P(f'  {"model":<14s} {"softmax wt2":>12s} {"LSE-θ wt2":>12s} {"Δ":>10s} '
      f'{"softmax owt":>12s} {"LSE-θ owt":>12s} {"Δ":>10s}')
    for r in results:
        if 'error' in r:
            P(f'  {r["model"]:<14s}  ERROR: {r["error"]}')
            continue
        d_wt2 = r['lsetheta_wt2'] - r['softmax_wt2']
        d_owt = r['lsetheta_owt'] - r['softmax_owt']
        P(f'  {r["model"]:<14s} {r["softmax_wt2"]:>12.4f} {r["lsetheta_wt2"]:>12.4f} '
          f'{d_wt2:>+10.6f} '
          f'{r["softmax_owt"]:>12.4f} {r["lsetheta_owt"]:>12.4f} {d_owt:>+10.6f}')

    if args.also_swap_act:
        P('')
        P(f'  {"model":<14s} {"both wt2":>12s} {"Δ vs soft":>10s} '
          f'{"both owt":>12s} {"Δ vs soft":>10s}')
        for r in results:
            if 'error' in r or 'both_wt2' not in r: continue
            d_wt2 = r['both_wt2'] - r['softmax_wt2']
            d_owt = r['both_owt'] - r['softmax_owt']
            P(f'  {r["model"]:<14s} {r["both_wt2"]:>12.4f} {d_wt2:>+10.6f} '
              f'{r["both_owt"]:>12.4f} {d_owt:>+10.6f}')

    _save(results, args)


def _save(results, args):
    """Write results plus provenance (arguments, library versions, per-model audits)."""
    import platform, subprocess

    # Best-effort version capture
    def _safe(cmd):
        try: return subprocess.check_output(cmd, shell=True, text=True).strip()
        except Exception: return None
    git_sha = _safe('git -C "{}" rev-parse HEAD'.format(Path(__file__).parent))
    git_dirty = _safe('git -C "{}" status --porcelain'.format(Path(__file__).parent))
    try:
        import torch as _t
        torch_version = _t.__version__
    except Exception: torch_version = None
    try:
        import transformers as _hf
        hf_version = _hf.__version__
    except Exception: hf_version = None

    payload = {
        'metadata': {
            'experiment': 'exact softmax→sigmoid (Bridle identity) + TGL activation '
                          'replacement on pretrained Transformers',
            'script': 'experiments/table6_llm_conversion/convert_and_eval.py',
            'invocation': 'python experiments/table6_llm_conversion/convert_and_eval.py ' + ' '.join(
                f'--{k} {v}' if not isinstance(v, list) else f'--{k} ' + ' '.join(map(str, v))
                for k, v in vars(args).items()
                if v is not None and not (isinstance(v, bool) and not v)
            ),
            'args': {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()},
            'date_iso': time.strftime('%Y-%m-%dT%H:%M:%S'),
            'platform': platform.platform(),
            'torch_version': torch_version,
            'transformers_version': hf_version,
            'git_sha': git_sha,
            'git_clean': (git_dirty == ''),
            'description': (
                'Per-model PPL: softmax baseline vs LSE-θ sigmoid (Bridle identity) '
                'vs TGL activation replacement vs full conversion (LSE-θ + TGL). '
                'No fine-tuning, no calibration, just architectural rewrite. '
                'Δ values demonstrate the algebraic exactness of softmax = '
                'σ(z_i − LSE(z_{−i})) and the init-equivalence of TGK2(silu)/'
                'TGLActivation(relu, mode=hard); GELU uses the Hendrycks-Gimpel '
                'approximation sigma(1.702 x).'),
        },
        'results': results,
        'columns': {
            'softmax_wt2': 'PPL on WikiText-2, original softmax model',
            'softmax_owt': 'PPL on OpenWebText slice, original softmax model',
            'lsetheta_wt2': 'PPL on WT-2, softmax replaced by σ(z_i − LSE(z_{−i}))',
            'lsetheta_owt': 'PPL on OWT, softmax replaced by σ(z_i − LSE(z_{−i}))',
            'tglact_wt2': 'PPL on WT-2, GELU/SiLU/ReLU replaced by TG init-equivalent',
            'tglact_owt': 'PPL on OWT, GELU/SiLU/ReLU replaced by TG init-equivalent',
            'both_wt2': 'PPL on WT-2, full conversion (LSE-θ sigmoid + TG activations)',
            'both_owt': 'PPL on OWT, full conversion (LSE-θ sigmoid + TG activations)',
            'n_act_swapped': 'number of activation modules replaced',
            'post_swap_audit': 'structural audit; tg_modules_found and residual_pollutants list',
        },
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, 'w') as f:
        json.dump(payload, f, indent=2)
    P(f'Saved: {out}')


if __name__ == '__main__':
    main()
