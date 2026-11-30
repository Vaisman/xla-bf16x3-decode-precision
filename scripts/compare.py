"""Compare result JSONs (from decode_eval.py) against a reference run.

usage: compare.py REF.json RUN.json [RUN.json ...]
Prints, per run: first greedy divergence step per prompt, max/mean |logit diff| up to the divergence,
perplexity and its delta vs the reference, mean |NLL - NLL_ref| over the scored tokens, median ms/token.
"""
import json, sys
import numpy as np


def load(p):
    r = json.load(open(p))
    r["_logits"] = [np.load(p.removesuffix(".json") + f".logits{i}.npy") for i in range(len(r["prompts"]))]
    return r


def main():
    ref = load(sys.argv[1])
    print(f"reference: {sys.argv[1]}  ppl={ref['ppl']:.5f}")
    print(f"{'run':55s} {'div steps':18s} {'max|dlogit|':>11s} {'mean|dlogit|':>12s} {'ppl':>9s} {'dppl':>9s} {'mean|dNLL|':>10s} {'ms/tok':>7s}")
    for p in sys.argv[2:]:
        r = load(p)
        divs, mx, mn = [], [], []
        for a, b, la, lb in zip(ref["prompts"], r["prompts"], ref["_logits"], r["_logits"]):
            d = next((i for i, (x, y) in enumerate(zip(a["tokens"], b["tokens"])) if x != y), None)
            divs.append("-" if d is None else str(d))
            n = (d + 1) if d is not None else len(la)
            diff = np.abs(la[:n] - lb[:n]); mx.append(diff.max()); mn.append(diff.mean())
        ms = np.median([q["ms_per_token_median"] for q in r["prompts"]])
        dnll = np.abs(np.array(r["nll"]) - np.array(ref["nll"])).mean()
        print(f"{p[-55:]:55s} {','.join(divs):18s} {max(mx):11.4g} {np.mean(mn):12.4g} "
              f"{r['ppl']:9.5f} {r['ppl'] - ref['ppl']:+9.5f} {dnll:10.4g} {ms:7.2f}")


if __name__ == "__main__":
    main()
