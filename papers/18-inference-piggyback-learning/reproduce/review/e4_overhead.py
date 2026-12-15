"""E4. Where does 'a few percent extra arithmetic' hold?  FLOP accounting of one
prefill request against a serving pass (head at the last position only), from the
public configs of on-device-sized LMs.  Same model as Section 2.5 of the paper:

  serving        = T * body_per_token + attention + 2 d V
  all-token head = 2 (T-1) d V                       (charged to learning: serving skips it)
  FD ghost (paper, two-point, rank-1, k probes)
                 = 4 k d V + 8 k T V   FLOPs,  2 k T V exponentials
  JVP ghost (this review)
                 = 4 k d V + 4 k T V   FLOPs (two GEMMs: W-tile -> sigma/nu, exp-tile x [sigma;nu]^T),
                   0 extra exponentials (shares the main row's T V)
  fused exact    = 2 T d V (+ 2 T d r)  FLOPs, 0 extra exponentials
Late tap (socket on the head input).  k = 32.
"""
import glob
import json
import os
import sys


def spec(cfg):
    a = cfg.get("text_config", cfg)
    if a.get("model_type") == "gpt2":
        d, L, V = a["n_embd"], a["n_layer"], a["vocab_size"]
        return dict(d=d, L=L, V=V, attn=4 * d * d, mlp=2 * d * 4 * d, hd_all=d)
    d, L, V = a["hidden_size"], a["num_hidden_layers"], a["vocab_size"]
    nh = a["num_attention_heads"]
    nkv = a.get("num_key_value_heads", nh)
    hd = a.get("head_dim") or d // nh
    ffn = a["intermediate_size"]
    attn = d * nh * hd + 2 * d * nkv * hd + nh * hd * d
    return dict(d=d, L=L, V=V, attn=attn, mlp=3 * d * ffn, hd_all=nh * hd)


def account(s, T, k=32, r=8):
    d, L, V = s["d"], s["L"], s["V"]
    body_tok = 2 * L * (s["attn"] + s["mlp"])
    attn_scores = 2 * L * T * T * s["hd_all"]          # QK^T and PV, causal (half of 4 L T^2 hd)
    head1 = 2 * d * V
    serving = T * body_tok + attn_scores + head1
    head_rest = 2 * (T - 1) * d * V
    fd = 4 * k * d * V + 8 * k * T * V + 2 * k * T * (d + r)
    jvp = 4 * k * d * V + 4 * k * T * V + 2 * k * T * (d + r)
    exact = 2 * T * d * V + 2 * T * d * r
    return dict(T=T, serving_GF=serving / 1e9, head_share=head1 / (body_tok + head1),
                fd_pct=100 * (head_rest + fd) / serving, jvp_pct=100 * (head_rest + jvp) / serving,
                exact_pct=100 * (head_rest + exact) / serving,
                fd_all_token_pct=100 * fd / (serving + head_rest),
                exps_fd=2 * k * T * V, exps_main=T * V)


def main():
    rows = []
    for f in sorted(glob.glob(os.path.join(sys.argv[1], "*.json"))):
        try:
            cfg = json.load(open(f))
        except Exception:
            continue
        if "architectures" not in cfg and "text_config" not in cfg:
            continue
        name = os.path.basename(f)[:-5].split("_", 1)[1]
        s = spec(cfg)
        for T in (128, 512):
            a = account(s, T)
            a.update(model=name, d=s["d"], V=s["V"], L=s["L"])
            rows.append(a)
    rows.sort(key=lambda r: (r["T"], r["serving_GF"]))
    # the paper's assumed shape (d=896, 24 layers, V=32000, body 465M parameters)
    for T in (128, 256, 512):
        d, V, k = 896, 32000, 32
        body = 2 * (494e6 - d * V) * T
        serving = body + 2 * d * V
        hr = 2 * (T - 1) * d * V
        rows.append(dict(model="paper Table 4 shape", T=T, d=d, V=V, L=24, serving_GF=serving / 1e9,
                         head_share=2 * d * V / (2 * (494e6 - d * V) + 2 * d * V),
                         fd_pct=100 * (hr + 4 * k * d * V + 8 * k * T * V) / serving,
                         jvp_pct=100 * (hr + 4 * k * d * V + 4 * k * T * V) / serving,
                         exact_pct=100 * (hr + 2 * T * d * V) / serving,
                         fd_all_token_pct=100 * (4 * k * d * V + 8 * k * T * V) / (serving + hr),
                         exps_fd=2 * k * T * V, exps_main=T * V))
    print("%-34s %4s %5s %7s %6s %8s %8s %8s %8s" % ("model", "T", "d", "V", "head%", "FD%", "JVP%", "exact%", "FDall%"))
    for r in rows:
        print("%-34s %4d %5d %7d %5.1f%% %7.1f%% %7.1f%% %7.1f%% %7.1f%%" % (
            r["model"], r["T"], r["d"], r["V"], 100 * r["head_share"], r["fd_pct"], r["jvp_pct"],
            r["exact_pct"], r["fd_all_token_pct"]))
    json.dump(rows, open(sys.argv[2], "w"), indent=1)


if __name__ == "__main__":
    main()
