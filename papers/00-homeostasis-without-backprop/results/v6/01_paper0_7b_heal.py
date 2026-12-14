"""01_paper0_7b_heal.py -- paper 0 (bio self-healing) at 7B: Qwen2.5-7B, 2 x T4 split, fp16.

WHAT IS BEING TESTED (paper 0's stage-3 claims, ported from pilot03's distilgpt2 run)
-------------------------------------------------------------------------------
  E15  three tiers of healing of a *deployment* wound, with no fp reference and no labels:
         (a) LN homeostasis   -- re-read the certified RMSNorm gains (a few floats)
         (b) free patch       -- readout socket z = hW + (hA)C, gradient from delta alone,
                                 zero backward passes (paper 19's vocabulary side)
         (c) both
  E17  gate x domain: with the patch trained on the in-domain stream, does a gate keep it
       silent on another domain (Alice) while it still heals the damaged one?
  E20  online: one continuous stream (32-token windows), the patch updates per window and
       the decision for window t is made from windows < t only.  Gates: none / pain /
       benefit / pain+benefit / cusum+benefit.  `cusum+benefit` is the one paper 0 reports
       as the replacement for the rejected `ortho` gate.

WOUNDS (identical construction to bio_lib3.damage_*)
  w4a4   groupwise INT4 (g=128) on every attention/MLP matrix AND INT4 activations at the
         input of every one of those linears (per token, per 128-channel group).  Head and
         embedding stay fp16, so the wound is upstream of the readout only.
  ln4    the RMSNorm gains are quantised too (a pipeline that does not exempt the norms).
         The certified setpoint is 28*2*3584 floats = 0.4 MB -- the size paper 0 compares
         against the patch's bytes.

WHY 7B ADDS SOMETHING
  V/d = 42 instead of 65, d = 3584, a real head, and a 28-layer stack.  The two numbers the
  paper cannot claim without this run are (i) whether the ledger quantity (in_topk) still
  predicts anything at a real head width and (ii) whether the causal gate still keeps a 7B
  model silent on Alice.

RESUME / BUDGET
  Every unit is written to the JSON atomically and skipped on a re-run.  Whole plan: ~20 min
  on 2 x T4 once the weights are cached.

USAGE
  python 01_paper0_7b_heal.py --dest results/01_paper0_heal.json
  python 01_paper0_7b_heal.py --dry          # tiny random model, tiny text, 8-step units
"""

import argparse
import math
import os
import time

import torch

import q7b_common as Q

T = 128                 # eval window
T_CH = 32               # online chunk (paper 0's E20)
R_PATCH = 8
LR_PATCH = 3e-3
N_TRAIN = 8             # training windows for the patch
N_EVAL = 8              # held-out windows per domain
EVAL_BS = 2
PATCH_STEPS = 8         # Adam steps per training window (cached h, so steps are head-only)
LEDGER_LAYERS = (0, 9, 18, 27)
GATES = ("none", "pain", "benefit", "pain+benefit", "cusum+benefit")


# ------------------------------------------------------------------ helpers
def eval_ce(lm, ids_set, halo=None, bs=EVAL_BS, chunk=32):
    """Mean CE (nats/token) of fixed windows under the model (and the socket, if given)."""
    tot, n = 0.0, 0
    for i in range(0, ids_set.shape[0], bs):
        ids = ids_set[i:i + bs]
        inp, tgt = ids[:, :-1], ids[:, 1:]
        if halo is None:
            logits, _ = lm.forward(inp)
            hh = None
        else:
            logits, box = lm.forward(inp, grab_head=True)
            hh = box["h"].reshape(-1, lm.d)
        tot += float(Q.chunked_ce(logits.reshape(-1, lm.V), tgt.reshape(-1).to(logits.device),
                                  halo=halo, h_head=hh, chunk=chunk))
        n += tgt.numel()
    return tot / max(1, n)


def patch_init(lm, r=R_PATCH, seed=0, rms=None):
    g = torch.Generator(device="cpu").manual_seed(1000 + seed)
    rms = rms or 1.0
    sc = 1.0 / (max(rms, 1e-3) * math.sqrt(lm.d))
    A = (torch.randn(lm.d, r, generator=g) * sc).to(lm.out_dev)
    C = torch.zeros(r, lm.V, device=lm.out_dev)
    return A, C


def patch_train(lm, ids_set, A, C, lr=LR_PATCH, steps=PATCH_STEPS):
    """Free-gradient training of the readout socket on cached (h, z0, y) per window.

    One real forward per window; the `steps` Adam steps on that window are head-only
    matmuls against a cached z0, so no T x V fp32 copy of the whole training set exists.
    """
    opt = Q.AdamL([A, C], lr)
    for w in range(ids_set.shape[0]):
        ids = ids_set[w:w + 1]
        inp, tgt = ids[:, :-1], ids[:, 1:]
        logits, box = lm.forward(inp, grab_head=True)
        z0 = logits.reshape(-1, lm.V).detach()
        y = tgt.reshape(-1).to(lm.out_dev)
        hh = box["h"].reshape(-1, lm.d)
        for _ in range(steps):
            gA = torch.zeros_like(A)
            gC = torch.zeros_like(C)
            Q.chunked_ce(z0, y, halo=(A, C), h_head=hh, gA=gA, gC=gC, chunk=32)
            opt.step([gA, gC])
        del z0, logits, box
    return A, C


# ------------------------------------------------------------------ W4A4 / LN wounds
def damage_weights(lm, bits=4, g=128):
    """Groupwise INT{bits} on every attention/MLP matrix (embedding and head untouched)."""
    t0 = time.time()
    n = 0
    for layer in lm.layers:
        for mod in layer.modules():
            if Q.linear_like(mod):
                w = mod.weight.data
                mod.weight.data = Q.quant_group(w, bits, g)
                n += w.numel()
    return dict(elements=int(n), secs=round(time.time() - t0, 1))


def snap_norms(lm):
    """Certified setpoint: every norm gain (llama input/post norms or gpt2 ln_1/ln_2)."""
    return {tag: m.weight.detach().clone().cpu() for tag, m in Q.norm_modules(lm)}


def restore_norms(lm, snap):
    with torch.no_grad():
        for tag, m in Q.norm_modules(lm):
            if tag in snap:
                m.weight.copy_(snap[tag].to(m.weight.device))


def quant_norms(lm, bits=4):
    mods = Q.norm_modules(lm)
    with torch.no_grad():
        for _, m in mods:
            m.weight.copy_(Q.quant_group(m.weight.data, bits, lm.d))
    n_bytes = sum(m.weight.numel() for _, m in mods) * 2
    return dict(bytes_clean=int(n_bytes), layers=len(lm.layers), d=lm.d,
                n_tensors=len(mods))


def ledger_in_topk(W, Wd, k=256):
    """paper 0's accounting: in_topk(k) = ||(U_k^T Wd V_k)[:k,:k]||^2 / ||U_k^T Wd V||^2.

    U_k/V_k are W's own top-k singular directions (computed through the smaller Gram, so a
    3584 x 3584 eigh instead of an SVD of W).
    """
    Wf = W.detach().float()
    E = Wd.detach().float() - Wf
    G = Wf.T @ Wf
    ev, V = torch.linalg.eigh(G.double())
    o = torch.argsort(-ev)
    V = V[:, o][:, :k].float()
    U = Wf @ V
    U = U / U.norm(dim=0).clamp_min(1e-30)
    M = U.T @ E @ V
    tot = float((U.T @ E).norm() ** 2) + 1e-30
    return float((M ** 2).sum()) / tot


# ------------------------------------------------------------------ online gate (causal)
def stream_gate(lm, chunks, gate, A, C, thr=None, mu=0.0, sigma=1.0, margin=0.0,
                cusum_k=0.5, cusum_h=3.0, need=1, lr=LR_PATCH, update=True,
                update_when_on=False):
    """One continuous stream, one causal gate, patch updates only on windows the gate allows.

    The decision for chunk t uses chunks < t only (bio_lib3.stream_run), exactly as in
    pilot03: the gate decides whether the *output* is patched, while the patch keeps learning
    every window from that window's own delta (learning is free and invisible).  Gating the
    update as well would deadlock -- the first `benefit` decision needs a trained patch, and
    a never-on gate never trains it -- so `update_when_on` is available but off by default.
    """
    opt = Q.AdamL([A, C], lr) if update else None
    on, good, S, rows = False, 0, 0.0, []
    for w in chunks:
        ids = w.unsqueeze(0)
        inp, tgt = ids[:, :-1], ids[:, 1:]
        logits, box = lm.forward(inp, grab_head=True)
        z0 = logits.reshape(-1, lm.V).detach()
        y = tgt.reshape(-1).to(lm.out_dev)
        hh = box["h"].reshape(-1, lm.d)
        n = y.numel()
        ce_m = float(Q.chunked_ce(z0, y, chunk=32)) / n
        gA = torch.zeros_like(A)
        gC = torch.zeros_like(C)
        ce_p = float(Q.chunked_ce(z0, y, halo=(A, C), h_head=hh, gA=gA, gC=gC, chunk=32)) / n
        rows.append(dict(ce_m=ce_m, ce_p=ce_p, on=bool(on),
                         ce=ce_p if (on and ce_p is not None) else ce_m))
        if opt is not None and (update_when_on is False or on):
            opt.step([gA, gC])
        # ---- update the gate state from the window just read
        pain = False
        if gate == "pain":
            pain = thr is not None and ce_m > thr
        elif gate in ("cusum", "cusum+benefit"):
            S = max(0.0, S + (ce_m - mu - cusum_k * sigma))
            pain = S > cusum_h * sigma
        elif gate == "pain+benefit":
            pain = thr is not None and ce_m > thr
        ben = ce_p is not None and ce_p < ce_m - margin
        good = good + 1 if ben else 0
        has_ben = good >= need
        if gate == "none":
            on = True
        elif gate == "benefit":
            on = has_ben
        elif gate in ("pain", "cusum"):
            on = bool(pain)
        else:
            on = bool(pain and has_ben)
        del z0, logits, box
    n_r = max(1, len(rows))
    return dict(rows=rows, ce=sum(r["ce"] for r in rows) / n_r,
                ce_m=sum(r["ce_m"] for r in rows) / n_r,
                on_frac=sum(1 for r in rows if r["on"]) / n_r)


# ------------------------------------------------------------------ setup
def prep(lm, dest, dry):
    if dry:
        txt, other = Q.dry_text(), Q.dry_text()
    else:
        txt, other = Q.gb_text("smith", dest), Q.gb_text("alice", dest)
    ids, oids = lm.encode(txt), lm.encode(other)
    cut = int(0.8 * ids.numel())
    tr = Q.windows(ids[:cut], N_TRAIN, T, 11)
    ev = Q.windows(ids[cut:], N_EVAL, T, 12)
    oe = Q.windows(oids[int(0.8 * oids.numel()):], N_EVAL, T, 13)
    meta = dict(model=lm.note, family=lm.family, L=lm.L, d=lm.d, V=lm.V,
                params=int(lm.params), dtype=str(lm.dtype),
                train_tokens=int(ids.numel()), other_tokens=int(oids.numel()),
                T=T, T_chunk=T_CH, n_train=int(tr.shape[0]), n_eval=int(ev.shape[0]),
                r_patch=R_PATCH, lr_patch=LR_PATCH, patch_steps=PATCH_STEPS)
    return dict(tr=tr, ev=ev, oe=oe, meta=meta, rms=lm.rms_where(ev[:1], "head"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-7B")
    ap.add_argument("--mode", default="auto", choices=["auto", "split", "single", "cpu"])
    ap.add_argument("--dest", default="results/01_paper0_heal.json")
    ap.add_argument("--data", default="data")
    ap.add_argument("--dry", action="store_true")
    args = ap.parse_args()

    os.makedirs(args.data, exist_ok=True)
    res = Q.Res(args.dest, meta=dict(script="01_paper0_7b_heal", env=Q.env_report(),
                                     started=time.strftime("%Y-%m-%d %H:%M:%S")))
    lm = Q.load_lm(args.model, mode=args.mode, dry=args.dry)
    d = prep(lm, args.data, args.dry)
    tr, ev, oe = d["tr"], d["ev"], d["oe"]
    if not res.get("setup"):
        res.put_raw(["setup"], dict(**d["meta"], rms_head=d["rms"], note=lm.note))
    Q.log("setup: L=%d d=%d V=%d params=%.2fB train_tok=%d rms_head=%.3f" %
          (lm.L, lm.d, lm.V, lm.params / 1e9, d["meta"]["train_tokens"], d["rms"]))
    if res.get("setup", "identity") is None:
        try:
            res.put_raw(["setup"], dict(identity=lm.check_identity(ev[:1]),
                                        identity_note="loop vs model(...) on one device"))
        except Exception as e:
            res.put_raw(["setup"], dict(identity=None,
                                        identity_note="skipped(split): %r" % (e,)))

    # ---------------- clean reference (also the healthy chunk reference for the gate)
    if not res.done("clean"):
        t0 = time.time()
        ce_s, ce_a = eval_ce(lm, ev), eval_ce(lm, oe)
        ref_chunks = Q.windows(torch.cat([tr.flatten(), ev.flatten()]), 8, T_CH, 21)
        ces = []
        for i in range(ref_chunks.shape[0]):
            ids = ref_chunks[i:i + 1]
            lg, _ = lm.forward(ids[:, :-1])
            ces.append(float(Q.chunked_ce(lg.reshape(-1, lm.V),
                                          ids[:, 1:].reshape(-1).to(lg.device),
                                          chunk=32)) / (T_CH - 1))
        mu = sum(ces) / max(1, len(ces))
        sd = (sum((x - mu) ** 2 for x in ces) / max(1, len(ces) - 1)) ** 0.5
        res.put(["clean"], dict(ce_smith=ce_s, ce_alice=ce_a, chunk_mu=mu, chunk_sigma=sd,
                                secs=round(time.time() - t0, 1)))
        Q.log("clean: smith %.4f alice %.4f | healthy chunk ref mu %.4f sigma %.4f" %
              (ce_s, ce_a, mu, sd))
    clean_s = res.get("clean", "ce_smith")
    mu, sd = res.get("clean", "chunk_mu"), res.get("clean", "chunk_sigma")

    snap_path = os.path.join(os.path.dirname(args.dest) or ".", "norms_snapshot.pt")
    if not os.path.exists(snap_path):
        torch.save(snap_norms(lm), snap_path)
        Q.log("saved certified norm setpoint -> %s" % snap_path)

    # ---------------- reconstruct the wound state on a resume
    # The damage is deterministic, so a resumed process re-applies exactly the state the
    # recorded units were measured in instead of silently measuring a clean model.
    act = None
    if res.done("w4a4"):
        Q.log("resume: re-applying w4a4 wound (weights + activation hooks)")
        damage_weights(lm, 4, 128)
        act = Q.QuantAct(4, 128).arm(lm.m)
        if res.done("ln4"):
            Q.log("resume: re-quantising the RMSNorm gains (ln4)")
            quant_norms(lm, 4)
            if res.done("ln4", "heal"):
                Q.log("resume: restoring the certified norm setpoint")
                restore_norms(lm, torch.load(snap_path, map_location="cpu"))

    # ---------------- wound 1: W4A4 (+ free patch + online gate)
    if not res.done("w4a4"):
        w = damage_weights(lm, 4, 128)
        act = Q.QuantAct(4, 128).arm(lm.m)
        ce_s, ce_a = eval_ce(lm, ev), eval_ce(lm, oe)
        lg = {}
        for li in LEDGER_LAYERS:
            try:
                q = lm.layers[li].self_attn.q_proj
                lg["q_proj.%d" % li] = dict(shape=list(q.weight.shape),
                                            in_topk256=ledger_in_topk(
                                                q.weight.data, Q.quant_group(q.weight.data, 4, 128)))
            except Exception as e:
                lg["q_proj.%d" % li] = dict(err=repr(e))
        res.put(["w4a4"], dict(ce_smith=ce_s, ce_alice=ce_a, quant=w, ledger=lg,
                               act_calls=int(act.calls), dce_smith=ce_s - clean_s))
        Q.log("w4a4: smith %.4f (dCE %+.3f) alice %.4f  quant %s" %
              (ce_s, ce_s - clean_s, ce_a, w))

        if not res.done("w4a4", "patch"):
            t0 = time.time()
            A, C = patch_init(lm, rms=d["rms"], seed=0)
            patch_train(lm, tr, A, C)
            ps, pa = eval_ce(lm, ev, halo=(A, C)), eval_ce(lm, oe, halo=(A, C))
            res.put(["w4a4", "patch"], dict(ce_smith=ps, ce_alice=pa,
                                            recovery=(ce_s - ps) / max(1e-9, ce_s - clean_s),
                                            secs=round(time.time() - t0, 1),
                                            adapter_bytes=int(A.numel() * 4 + C.numel() * 4)))
            Q.log("w4a4+patch: smith %.4f (recovery %.3f) alice %.4f" %
                  (ps, (ce_s - ps) / max(1e-9, ce_s - clean_s), pa))

        if not res.done("w4a4", "gate"):
            t0 = time.time()
            smith_ids = lm.encode(Q.dry_text() if args.dry else Q.gb_text("smith", args.data))
            alice_ids = lm.encode(Q.dry_text() if args.dry else Q.gb_text("alice", args.data))
            n_ch, n_al = (24, 12) if args.dry else (64, 32)
            ch_s = [smith_ids[i * T_CH:(i + 1) * T_CH] for i in range(n_ch)]
            ch_a = [alice_ids[i * T_CH:(i + 1) * T_CH] for i in range(n_al)]
            ch = [c for c in ch_s if c.numel() == T_CH] + [c for c in ch_a if c.numel() == T_CH]
            n_ch = len(ch) - sum(1 for c in ch_a if c.numel() == T_CH)
            out = {}
            for gate in GATES:
                thr = mu + 3.0 * sd if gate in ("pain", "pain+benefit") else None
                A2, C2 = patch_init(lm, rms=d["rms"], seed=1)
                g = stream_gate(lm, ch, gate, A2, C2, thr=thr, mu=mu, sigma=sd,
                                update=True)
                g["ce_smith"] = sum(r["ce"] for r in g["rows"][:n_ch]) / max(1, n_ch)
                g["ce_alice"] = (sum(r["ce"] for r in g["rows"][n_ch:])
                                 / max(1, len(g["rows"]) - n_ch))
                g["ce_m_smith"] = sum(r["ce_m"] for r in g["rows"][:n_ch]) / max(1, n_ch)
                g["ce_m_alice"] = (sum(r["ce_m"] for r in g["rows"][n_ch:])
                                   / max(1, len(g["rows"]) - n_ch))
                g["on_alice"] = (sum(1 for r in g["rows"][n_ch:] if r["on"])
                                 / max(1, len(g["rows"]) - n_ch))
                g["first6"] = [dict(on=r["on"], ce=round(r["ce"], 4)) for r in g["rows"][:6]]
                g.pop("rows")
                out[gate] = g
            res.put(["w4a4", "gate"], dict(gates=out, ref=dict(mu=mu, sigma=sd),
                                           chunks=dict(smith=int(n_ch), alice=len(ch) - n_ch),
                                           secs=round(time.time() - t0, 1),
                                           note="one real pass per gate; the patch updates only "
                                                "on windows the gate leaves on"))
            for k, v in out.items():
                Q.log("gate %-14s smith %.4f (model %.4f) alice %.4f (model %.4f) "
                      "on_alice %.2f on %.2f" %
                      (k, v["ce_smith"], v["ce_m_smith"], v["ce_alice"], v["ce_m_alice"],
                       v["on_alice"], v["on_frac"]))
        act.disarm()
        act = None

    # ---------------- wound 2: + LN4, then LN homeostasis (+ patch)
    if not res.done("ln4"):
        ln = quant_norms(lm, 4)
        if act is None:
            act = Q.QuantAct(4, 128).arm(lm.m)
        ce_s, ce_a = eval_ce(lm, ev), eval_ce(lm, oe)
        res.put(["ln4"], dict(ce_smith=ce_s, ce_alice=ce_a, ln=ln, dce_smith=ce_s - clean_s,
                              ref_w4a4=res.get("w4a4", "ce_smith")))
        Q.log("w4a4+ln4: smith %.4f (dCE %+.3f) alice %.4f  setpoint %d B" %
              (ce_s, ce_s - clean_s, ce_a, ln["bytes_clean"]))
        if not res.done("ln4", "heal"):
            restore_norms(lm, torch.load(snap_path, map_location="cpu"))
            ce_h, ce_ha = eval_ce(lm, ev), eval_ce(lm, oe)
            dmg = res.get("w4a4", "ce_smith")
            ln_wound = ce_s - dmg                    # what the LN quantisation cost
            frac = (ce_s - ce_h) / max(1e-9, ln_wound)
            res.put(["ln4", "heal"], dict(ce_smith=ce_h, ce_alice=ce_ha,
                                          ln_wound=ln_wound, recovered_frac=frac,
                                          dce_vs_ln4=ce_h - ce_s,
                                          note="LN gains restored from the certified setpoint "
                                               "(%.1f KB); recovered_frac = the share of the "
                                               "LN-only wound this undoes"
                                               % (res.get("ln4", "ln", "bytes_clean", default=0) / 1024.0)))
            Q.log("w4a4+ln4+LN restore: smith %.4f (LN wound %.3f, recovered %.3f) alice %.4f" %
                  (ce_h, ln_wound, frac, ce_ha))
            if not res.done("ln4", "patch"):
                t0 = time.time()
                A, C = patch_init(lm, rms=d["rms"], seed=2)
                patch_train(lm, tr, A, C)
                ps, pa = eval_ce(lm, ev, halo=(A, C)), eval_ce(lm, oe, halo=(A, C))
                res.put(["ln4", "patch"], dict(
                    ce_smith=ps, ce_alice=pa,
                    recovery_vs_clean=(ce_h - ps) / max(1e-9, ce_h - clean_s),
                    secs=round(time.time() - t0, 1)))
                Q.log("w4a4+ln4+restore+patch: smith %.4f (vs w4a4 %.3f) alice %.4f" %
                      (ps, (dmg - ps) / max(1e-9, dmg - clean_s), pa))
        act.disarm()

    # ---------------- summary
    rows = [dict(stage="clean", ce_smith=clean_s, dCE_smith=0.0,
                 ce_alice=res.get("clean", "ce_alice")),
            dict(stage="w4a4", ce_smith=res.get("w4a4", "ce_smith"),
                 dCE_smith=res.get("w4a4", "dce_smith"),
                 ce_alice=res.get("w4a4", "ce_alice"))]
    for key in (("w4a4", "patch"), ("ln4",), ("ln4", "heal"), ("ln4", "patch")):
        v = res.get(*key)
        if v:
            ce = v.get("ce_smith")
            rows.append(dict(stage=".".join(key), ce_smith=ce,
                             dCE_smith=(ce - clean_s) if ce is not None else None,
                             ce_alice=v.get("ce_alice"),
                             recovery=v.get("recovery", v.get("recovered_frac"))))
    res.put_raw(["summary"], dict(clean=clean_s, clean_alice=res.get("clean", "ce_alice"),
                                  rows=rows,
                                  gates=res.get("w4a4", "gate", "gates"),
                                  ln_bytes=res.get("ln4", "ln", "bytes_clean")))
    Q.table(rows, ["stage", "ce_smith", "dCE_smith", "ce_alice", "recovery"])
    if res.get("w4a4", "gate", "gates"):
        Q.log("gates: %s" % "  ".join(
            "%s smith %.3f/%.3f alice %.3f on_alice %.2f" %
            (k, v["ce_smith"], v["ce_m_smith"], v["ce_alice"], v["on_alice"])
            for k, v in res.get("w4a4", "gate", "gates").items()))
    res.save("final")
    Q.log("done in %s -> %s" % (Q.hms(), args.dest))


if __name__ == "__main__":
    main()
