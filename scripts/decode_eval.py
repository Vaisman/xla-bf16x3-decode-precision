"""Greedy decoding + teacher-forced NLL for GPT-2 small and Qwen2.5-0.5B in plain JAX.

Every matmul uses `precision=` from --mode, so on GPU the real XLA:GPU dot paths run:
  ref        Precision.HIGHEST (F32)
  bf16_f32   DotAlgorithmPreset.BF16_BF16_F32
  x3         DotAlgorithmPreset.BF16_BF16_F32_X3
  x6         DotAlgorithmPreset.BF16_BF16_F32_X6
  x9         DotAlgorithmPreset.BF16_BF16_F32_X9
  emu_old_x3 (CPU cross-check only) X3 with the pre-#52822 rewrite emulated on the attention dots
             (needs XLA_FLAGS=--xla_allow_excess_precision=false)

Decoding is one token per step (batch 1, KV cache), so the activations are vectors and the linear-layer
and attention dots are vector-matrix dots, the shape that XLA:GPU DotStrengthReduction rewrites. On GPU, compare a mode with and without
`--xla_disable_hlo_passes=dot-strength-reduction` (see run_gpu.sh).

Output: one JSON per (model, mode) with generated tokens and text, per-token NLL, timings, plus the
logits of every generated step as OUT.logits<prompt>.npy.
"""
import argparse, json, os, sys, time
import numpy as np
import jax, jax.numpy as jnp
from safetensors.numpy import load_file
from tokenizers import Tokenizer

MODELS = {"gpt2": "openai-community--gpt2", "qwen": "Qwen--Qwen2.5-0.5B", "qwen7b": "Qwen--Qwen2.5-7B"}
# Hugging Face revisions used for the published results (setup_gpu.sh downloads exactly these).
REVISIONS = {"gpt2": "607a30d783dfa663caf39e06633721c8d4cfcd7e", "qwen": "060db6499f32faf8b98477b0a26969ef7d8b9987",
             "qwen7b": "d149729398750b98c0af14eb82c78cfe92750796"}
PROMPTS = [
    "The capital of France is",
    "In 1905, Albert Einstein published",
    "def fibonacci(n):",
    "The quick brown fox jumps over the lazy dog. The quick brown fox",
]


def snapshot(model):
    root = os.path.join(os.environ["HF_HOME"], "hub", f"models--{MODELS[model]}", "snapshots")
    path = os.path.join(root, REVISIONS[model])
    if not os.path.isdir(path):
        sys.exit(f"missing {path}: run setup_gpu.sh (pinned revisions)")
    return path


def bf16_round(x):
    return x.astype(jnp.bfloat16).astype(jnp.float32)


def make_dot(mode):
    P = jax.lax.DotAlgorithmPreset
    presets = {"ref": jax.lax.Precision.HIGHEST, "bf16_f32": P.BF16_BF16_F32,
               "x3": P.BF16_BF16_F32_X3, "x6": P.BF16_BF16_F32_X6, "x9": P.BF16_BF16_F32_X9}
    if mode in presets:
        prec = presets[mode]
        return lambda spec, a, b, vec: jnp.einsum(spec, a, b, precision=prec)
    if mode == "emu_old_x3":
        exact = jax.lax.Precision.HIGHEST

        def rounded(spec, a, b):
            ins, out = spec.split("->"); sa, sb = ins.split(",")
            full = "".join(sorted(set(sa + sb)))
            prod = bf16_round(jnp.einsum(f"{sa},{sb}->{full}", a, b, precision=exact))
            return jnp.einsum(f"{full}->{out}", prod)

        def dot(spec, a, b, vec):
            ah = bf16_round(a); al = bf16_round(a - ah); bh = bf16_round(b); bl = bf16_round(b - bh)
            f = rounded if vec else (lambda s, x, y: jnp.einsum(s, x, y, precision=exact))
            return f(spec, ah, bh) + f(spec, ah, bl) + f(spec, al, bh)
        return dot
    raise ValueError(mode)


# ---------------------------------------------------------------- GPT-2
def gpt2_init(snap):
    w = {k: jnp.asarray(v, jnp.float32) for k, v in load_file(os.path.join(snap, "model.safetensors")).items()}
    c = json.load(open(os.path.join(snap, "config.json")))
    return w, dict(L=c["n_layer"], H=c["n_head"], KV=c["n_head"], D=c["n_embd"], Dh=c["n_embd"] // c["n_head"])


def gpt2_step(w, cfg, dot, tok, pos, kc, vc):
    def ln(x, g, b):
        m = x.mean(-1, keepdims=True); v = ((x - m) ** 2).mean(-1, keepdims=True)
        return (x - m) / jnp.sqrt(v + 1e-5) * g + b
    H, Dh, D = cfg["H"], cfg["Dh"], cfg["D"]
    x = (w["wte.weight"][tok] + w["wpe.weight"][pos])[None, :]
    mask = jnp.arange(kc.shape[2]) <= pos
    for l in range(cfg["L"]):
        p = lambda n: w[f"h.{l}.{n}"]
        h = ln(x, p("ln_1.weight"), p("ln_1.bias"))
        q, k, v = jnp.split((dot("bd,de->be", h, p("attn.c_attn.weight"), False) + p("attn.c_attn.bias"))[0], 3)
        q, k, v = q.reshape(H, Dh), k.reshape(H, Dh), v.reshape(H, Dh)
        kc = kc.at[l, :, pos].set(k); vc = vc.at[l, :, pos].set(v)
        s = jnp.where(mask[None], dot("hd,htd->ht", q, kc[l], True) / jnp.sqrt(Dh), -1e30)
        o = dot("ht,htd->hd", jax.nn.softmax(s, -1), vc[l], True).reshape(1, D)
        x = x + dot("bd,de->be", o, p("attn.c_proj.weight"), False) + p("attn.c_proj.bias")
        h = ln(x, p("ln_2.weight"), p("ln_2.bias"))
        g = dot("bd,de->be", h, p("mlp.c_fc.weight"), False) + p("mlp.c_fc.bias")
        g = 0.5 * g * (1 + jnp.tanh(0.7978845608028654 * (g + 0.044715 * g ** 3)))
        x = x + dot("bd,de->be", g, p("mlp.c_proj.weight"), False) + p("mlp.c_proj.bias")
    x = ln(x, w["ln_f.weight"], w["ln_f.bias"])
    return dot("bd,vd->bv", x, w["wte.weight"], False)[0], kc, vc


# ---------------------------------------------------------------- Qwen2
def load_weights(snap):
    """All tensors of a checkpoint, single-file or sharded (model-0000i-of-0000n.safetensors)."""
    files = sorted(f for f in os.listdir(snap) if f.startswith("model") and f.endswith(".safetensors"))
    w = {}
    for f in files:
        w.update({k: jnp.asarray(v, jnp.float32) for k, v in load_file(os.path.join(snap, f)).items()})
    return w


def qwen_init(snap):
    w = load_weights(snap)
    c = json.load(open(os.path.join(snap, "config.json")))
    H, KV, D = c["num_attention_heads"], c["num_key_value_heads"], c["hidden_size"]
    return w, dict(L=c["num_hidden_layers"], H=H, KV=KV, D=D, Dh=D // H, eps=c["rms_norm_eps"], theta=c["rope_theta"])


def qwen_step(w, cfg, dot, tok, pos, kc, vc):
    H, KV, Dh, D = cfg["H"], cfg["KV"], cfg["Dh"], cfg["D"]
    rms = lambda x, g: x / jnp.sqrt((x * x).mean(-1, keepdims=True) + cfg["eps"]) * g
    inv = 1.0 / (cfg["theta"] ** (jnp.arange(0, Dh, 2, dtype=jnp.float32) / Dh))
    ang = pos.astype(jnp.float32) * inv
    cos, sin = jnp.concatenate([jnp.cos(ang)] * 2), jnp.concatenate([jnp.sin(ang)] * 2)
    rope = lambda t: t * cos + jnp.concatenate([-t[..., Dh // 2:], t[..., :Dh // 2]], -1) * sin
    x = w["model.embed_tokens.weight"][tok][None, :]
    mask = jnp.arange(kc.shape[2]) <= pos
    rep = H // KV
    for l in range(cfg["L"]):
        p = lambda n: w[f"model.layers.{l}.{n}"]
        h = rms(x, p("input_layernorm.weight"))
        q = (dot("bd,ed->be", h, p("self_attn.q_proj.weight"), False) + p("self_attn.q_proj.bias"))[0].reshape(H, Dh)
        k = (dot("bd,ed->be", h, p("self_attn.k_proj.weight"), False) + p("self_attn.k_proj.bias"))[0].reshape(KV, Dh)
        v = (dot("bd,ed->be", h, p("self_attn.v_proj.weight"), False) + p("self_attn.v_proj.bias"))[0].reshape(KV, Dh)
        q, k = rope(q), rope(k)
        kc = kc.at[l, :, pos].set(k); vc = vc.at[l, :, pos].set(v)
        kk = jnp.repeat(kc[l], rep, axis=0); vv = jnp.repeat(vc[l], rep, axis=0)   # [H,T,Dh]
        s = jnp.where(mask[None], dot("hd,htd->ht", q, kk, True) / jnp.sqrt(Dh), -1e30)
        o = dot("ht,htd->hd", jax.nn.softmax(s, -1), vv, True).reshape(1, D)
        x = x + dot("bd,ed->be", o, p("self_attn.o_proj.weight"), False)
        h = rms(x, p("post_attention_layernorm.weight"))
        g = dot("bd,ed->be", h, p("mlp.gate_proj.weight"), False)
        u = dot("bd,ed->be", h, p("mlp.up_proj.weight"), False)
        x = x + dot("bd,ed->be", jax.nn.silu(g) * u, p("mlp.down_proj.weight"), False)
    x = rms(x, w["model.norm.weight"])
    # Qwen2.5-0.5B ties lm_head to the embeddings; larger checkpoints have their own lm_head.
    head = w.get("lm_head.weight", w["model.embed_tokens.weight"])
    return dot("bd,vd->bv", x, head, False)[0], kc, vc


ARCH = {"gpt2": (gpt2_init, gpt2_step), "qwen": (qwen_init, qwen_step), "qwen7b": (qwen_init, qwen_step)}
# Large checkpoints pass the weights as jit arguments instead of closure constants (compile time/memory).
WEIGHTS_AS_ARGS = {"qwen7b"}


def make_runner(model, mode, T):
    init, stepf = ARCH[model]
    w, cfg = init(snapshot(model))
    dot = make_dot(mode)
    if model in WEIGHTS_AS_ARGS:
        jfn = jax.jit(lambda w_, tok, pos, kc, vc: stepf(w_, cfg, dot, tok, pos, kc, vc))
        jstep = lambda tok, pos, kc, vc: jfn(w, tok, pos, kc, vc)
    else:
        jstep = jax.jit(lambda tok, pos, kc, vc: stepf(w, cfg, dot, tok, pos, kc, vc))
    shape = (cfg["L"], cfg["KV"], T, cfg["Dh"])
    return jstep, shape


def greedy(jstep, shape, ids, n_new):
    kc = jnp.zeros(shape, jnp.float32); vc = jnp.zeros_like(kc)
    out, logits, times = list(ids), [], []
    for pos in range(len(ids) + n_new - 1):
        t0 = time.perf_counter()
        lg, kc, vc = jstep(jnp.int32(out[pos]), jnp.int32(pos), kc, vc)
        lg = np.asarray(lg); times.append(time.perf_counter() - t0)
        if pos >= len(ids) - 1:
            logits.append(lg)
            if pos + 1 >= len(out):
                out.append(int(lg.argmax()))
    return out[len(ids):], np.stack(logits), times


def teacher_nll(jstep, shape, ids):
    kc = jnp.zeros(shape, jnp.float32); vc = jnp.zeros_like(kc)
    nll = []
    for pos in range(len(ids) - 1):
        lg, kc, vc = jstep(jnp.int32(ids[pos]), jnp.int32(pos), kc, vc)
        lg = np.asarray(lg, np.float64); m = lg.max()
        nll.append(float(m + np.log(np.exp(lg - m).sum()) - lg[ids[pos + 1]]))
    return nll


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=MODELS, required=True)
    ap.add_argument("--mode", required=True)
    ap.add_argument("--n-new", type=int, default=128)
    ap.add_argument("--nll-text", default=os.path.join(os.path.dirname(__file__), "nll_text.txt"))
    ap.add_argument("--nll-tokens", type=int, default=512)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    tok = Tokenizer.from_file(os.path.join(snapshot(a.model), "tokenizer.json"))
    nll_ids = tok.encode(open(a.nll_text).read()).ids[: a.nll_tokens]
    T = max(len(nll_ids), max(len(tok.encode(p).ids) for p in PROMPTS) + a.n_new) + 1
    jstep, shape = make_runner(a.model, a.mode, T)
    res = {"model": a.model, "mode": a.mode, "jax": jax.__version__, "device": str(jax.devices()[0]),
           "xla_flags": os.environ.get("XLA_FLAGS", ""), "n_new": a.n_new, "prompts": []}
    for p in PROMPTS:
        gen, lg, times = greedy(jstep, shape, tok.encode(p).ids, a.n_new)
        np.save(a.out.removesuffix(".json") + f".logits{len(res['prompts'])}.npy", lg.astype(np.float32))
        res["prompts"].append({"prompt": p, "tokens": gen, "text": tok.decode(gen),
                               "ms_per_token_median": 1e3 * float(np.median(times[5:]))})
        print(f"[{a.model}/{a.mode}] {p[:28]!r} -> {tok.decode(gen)[:60]!r}", flush=True)
    nll = teacher_nll(jstep, shape, nll_ids)
    res["nll_tokens"] = len(nll); res["nll_mean"] = float(np.mean(nll)); res["ppl"] = float(np.exp(np.mean(nll)))
    res["nll"] = nll
    json.dump(res, open(a.out, "w"), indent=1)
    print(f"[{a.model}/{a.mode}] ppl={res['ppl']:.4f} over {len(nll)} tokens -> {a.out}", flush=True)


if __name__ == "__main__":
    main()
