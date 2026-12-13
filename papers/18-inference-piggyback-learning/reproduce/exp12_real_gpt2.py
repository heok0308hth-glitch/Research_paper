"""A real small pretrained model (distilgpt2) as the backbone of IP-ZOA.

The paper's four domains are procedurally generated toys. This script puts the
same estimator on a real, open-weight transformer: frozen distilgpt2 (82M
parameters, d = 768, V = 50257) run through onnxruntime, whose last hidden state
h_t (the input of the LM head) is the tap. The learning signal is the ordinary
self-supervised next token of the user's own stream.

Tap. A full late socket on d = 768 with r = 8 has P = 12,288 dimensions, which by
Proposition 2 puts the k = 32 cosine at 0.05. We therefore use the bottleneck of
Section 8.1(ii): a fixed orthonormal projection P (768 x 64) onto the leading 64
principal directions of the base-domain hidden states, with the socket acting
inside that subspace and writing back through P^T,

    h_eff = h + (h P) A B P^T,  A in R^{64x8}, B in R^{8x64},  P = 2*64*8 = 1024.

At B = 0 the served answer is exactly the pretrained model's. The head W is the
real 50257-way one; only the socket is low-dimensional.

Streams. Base domain: Pride and Prejudice (Project Gutenberg 1342). Target
domain: five CPython standard-library modules (argparse, difflib, json/encoder,
random, textwrap), i.e. a large distribution shift into source code. A request
is a 32-token window with 24 predictions (positions 8..30 predict 9..31).

usage
    python exp12_real_gpt2.py prep
    python exp12_real_gpt2.py lrgrid <bp|zoa> <lr> [nreq] [seed]
    python exp12_real_gpt2.py run    <bp|zoa> <lr> <seed> [nreq]
    python exp12_real_gpt2.py cos    [nreq] [k]
    python exp12_real_gpt2.py cost

Every result is written into results_real.json as it arrives, so runs can be
split across sessions.
"""
import glob
import json
import os
import sys
import time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data_real")
CACHE = os.path.join(HERE, "cache_real")
MODEL = os.environ.get("DISTILGPT2_DIR", os.path.join(HERE, "..", "..", "..", "..", "..", "work", "models", "distilgpt2"))
RES = os.path.join(HERE, "results_real.json")

BASE_URLS = ["https://www.gutenberg.org/files/1342/1342-0.txt"]
CODE_URLS = [
    "https://raw.githubusercontent.com/python/cpython/main/Lib/argparse.py",
    "https://raw.githubusercontent.com/python/cpython/main/Lib/difflib.py",
    "https://raw.githubusercontent.com/python/cpython/main/Lib/json/encoder.py",
    "https://raw.githubusercontent.com/python/cpython/main/Lib/random.py",
    "https://raw.githubusercontent.com/python/cpython/main/Lib/textwrap.py",
]
T, P0, STRIDE = 32, 8, 24
N_TRAIN = 300
N_DEV = 30
N_BASE_DEV = 24
D_TAP, RANK_SOCKET = 64, 8


# --------------------------------------------------------------------- tokenizer
def bytes_to_unicode():
    bs = (list(range(ord("!"), ord("~") + 1)) + list(range(ord("\xa1"), ord("\xac") + 1))
          + list(range(ord("\xae"), ord("\xff") + 1)))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, [chr(c) for c in cs]))


class Tokenizer:
    """GPT-2 byte-level BPE, from vocab.json and merges.txt (no packages)."""

    def __init__(self, vocab_path, merges_path):
        self.enc = json.load(open(vocab_path))
        self.b2u = bytes_to_unicode()
        merges, self.ranks = [], {}
        with open(merges_path, encoding="utf-8") as f:
            for i, line in enumerate(f):
                if i == 0 and line.startswith("#version"):
                    continue
                parts = line.rstrip("\n").split(" ")
                if len(parts) == 2:
                    merges.append(tuple(parts))
        self.ranks = {m: i for i, m in enumerate(merges)}
        import re
        self.pattern = re.compile(r"'s|'t|'re|'ve|'m|'ll|'d| ?[^\W\d_]+| ?\d+| ?[^\s\w]+|\s+(?!\S)|\s+")

    def _bpe(self, token):
        word = list(token)
        while len(word) > 1:
            best = None
            for i in range(len(word) - 1):
                r = self.ranks.get((word[i], word[i + 1]))
                if r is not None and (best is None or r < best[0]):
                    best = (r, (word[i], word[i + 1]))
            if best is None:
                break
            a, b = best[1]
            out, i = [], 0
            while i < len(word):
                if i < len(word) - 1 and word[i] == a and word[i + 1] == b:
                    out.append(a + b)
                    i += 2
                else:
                    out.append(word[i])
                    i += 1
            word = out
        return word

    def encode(self, text):
        ids = []
        for chunk in self.pattern.findall(text):
            ids.extend(self.enc[t] for t in self._bpe("".join(self.b2u[b] for b in chunk.encode("utf-8"))))
        return ids


# --------------------------------------------------------------------- backbone
def open_backbone():
    """Frozen distilgpt2 in onnxruntime, with the LM-head input exposed."""
    import onnxruntime as ort
    from onnx import load, numpy_helper
    from onnx import helper, TensorProto

    hidden_path = os.path.join(MODEL, "model_hidden.onnx")
    if not os.path.exists(hidden_path):
        m = load(os.path.join(MODEL, "model.onnx"), load_external_data=False)
        m.graph.output.append(helper.make_tensor_value_info(
            "/transformer/Reshape_5_output_0", TensorProto.FLOAT, ["batch_size", "sequence_length", 768]))
        from onnx import save
        save(m, hidden_path)
    so = ort.SessionOptions()
    so.intra_op_num_threads = 2
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    sess = ort.InferenceSession(hidden_path, so, providers=["CPUExecutionProvider"])
    W = np.load(os.path.join(MODEL, "wte.npy")).astype(np.float32)  # (50257, 768)
    return sess, W


def hidden_of(sess, ids):
    ids = np.asarray(ids, dtype=np.int64)[None, :]
    n = ids.shape[1]
    feed = {"input_ids": ids, "attention_mask": np.ones((1, n), dtype=np.int64),
            "position_ids": np.arange(n, dtype=np.int64)[None, :]}
    for i in range(6):
        feed["past_key_values.%d.key" % i] = np.zeros((1, 12, 0, 64), dtype=np.float32)
        feed["past_key_values.%d.value" % i] = np.zeros((1, 12, 0, 64), dtype=np.float32)
    return sess.run(["/transformer/Reshape_5_output_0"], feed)[0][0].astype(np.float32)


# --------------------------------------------------------------------- corpus
def fetch(url, path):
    """Download once, then pin against data_real/checksums.json."""
    if not (os.path.exists(path) and os.path.getsize(path) > 1000):
        import urllib.request
        with urllib.request.urlopen(url, timeout=120) as r, open(path, "wb") as f:
            f.write(r.read())
    import hashlib
    sha = hashlib.sha256(open(path, "rb").read()).hexdigest()
    chk_path = os.path.join(DATA, "checksums.json")
    if os.path.exists(chk_path):
        pin = json.load(open(chk_path)).get(os.path.basename(path))
        if pin and pin["sha256"] != sha:
            print("warning: %s does not match the pinned sha256 (%s)" % (path, sha))


def prep():
    os.makedirs(DATA, exist_ok=True)
    os.makedirs(CACHE, exist_ok=True)
    fetch(BASE_URLS[0], os.path.join(DATA, "base_pride_and_prejudice.txt"))
    for u in CODE_URLS:
        fetch(u, os.path.join(DATA, "code_" + os.path.basename(u)))
    tok = Tokenizer(os.path.join(MODEL, "vocab.json"), os.path.join(MODEL, "merges.txt"))
    base = open(os.path.join(DATA, "base_pride_and_prejudice.txt"), encoding="utf-8").read()[:400000]
    code = "".join(open(p, encoding="utf-8").read()
                   for p in sorted(glob.glob(os.path.join(DATA, "code_*.py"))))[:400000]
    bid, cid = tok.encode(base), tok.encode(code)
    sess, _ = open_backbone()
    np.save(os.path.join(CACHE, "base_ids.npy"), np.array(bid, dtype=np.int32))
    np.save(os.path.join(CACHE, "code_ids.npy"), np.array(cid, dtype=np.int32))

    # hidden states of the whole streams, one forward per 32-token window
    def windows(ids, n, off):
        return [ids[off + i * STRIDE: off + i * STRIDE + T] for i in range(n)]

    t0 = time.time()
    tr = windows(cid, N_TRAIN, 0)
    Htr = np.stack([hidden_of(sess, b)[P0:T - 1] for b in tr])        # (300, 23, 768)
    dv = windows(cid, N_DEV, N_TRAIN * STRIDE)
    Hdv = np.stack([hidden_of(sess, b)[P0:T - 1] for b in dv])
    bd = windows(bid, N_BASE_DEV, 60000)
    Hbd = np.stack([hidden_of(sess, b)[P0:T - 1] for b in bd])
    ytr = np.stack([np.asarray(b[P0 + 1:]) for b in tr])
    ydv = np.stack([np.asarray(b[P0 + 1:]) for b in dv])
    ybd = np.stack([np.asarray(b[P0 + 1:]) for b in bd])
    for name, arr in [("Htr", Htr), ("Hdv", Hdv), ("Hbd", Hbd), ("ytr", ytr), ("ydv", ydv), ("ybd", ybd)]:
        np.save(os.path.join(CACHE, name + ".npy"), arr)
    # bottleneck: leading 64 principal directions of the base-domain hidden states
    Hb = np.concatenate([Hbd.reshape(-1, 768), np.stack([hidden_of(sess, b)[P0:T - 1] for b in windows(bid, 12, 0)]).reshape(-1, 768)])
    Hb = Hb - Hb.mean(0, keepdims=True)
    C = Hb.T @ Hb / len(Hb)
    ev, evec = np.linalg.eigh(C.astype(np.float64))
    Pm = evec[:, np.argsort(-ev)[:D_TAP]].astype(np.float32)
    np.save(os.path.join(CACHE, "P64.npy"), Pm)
    frac = np.cumsum(np.sort(ev)[::-1]) / np.sum(ev)
    print("prep done in %.1fs: %d train / %d dev / %d base windows, %d/%d tokens"
          % (time.time() - t0, len(tr), len(dv), len(bd), len(bid), len(cid)))
    print("  variance captured by 64 directions: %.3f" % frac[D_TAP - 1])
    with open(RES, "w") as f:
        json.dump({"meta": {"model": "distilgpt2 (Xenova ONNX, fp32)", "d": 768, "V": 50257,
                            "d_tap": D_TAP, "r": RANK_SOCKET, "P": 2 * D_TAP * RANK_SOCKET,
                            "T": T, "predictions_per_request": T - 1 - P0,
                            "n_train": N_TRAIN, "n_dev": N_DEV, "n_base_dev": N_BASE_DEV,
                            "base": "Pride and Prejudice (Gutenberg 1342), first 400k chars",
                            "target": "CPython Lib: argparse, difflib, json/encoder, random, textwrap (first 400k chars)",
                            "pca_var_64": float(frac[D_TAP - 1])}, "runs": []}, f, indent=1)


def load_W():
    return np.load(os.path.join(MODEL, "wte.npy")).astype(np.float32)


def load_cache():
    g = lambda n: np.load(os.path.join(CACHE, n + ".npy"))
    return g("Htr"), g("ytr"), g("Hdv"), g("ydv"), g("Hbd"), g("ybd"), g("P64")


def head_M(W, Pm):
    return (W @ Pm).T.astype(np.float32)   # (64, V); logit shift = ((hP) A B) M


def eval_ce(Hs, ys, A, B, M, W):
    tot, n, correct = 0.0, 0, 0
    for h, tg in zip(Hs, ys):
        y = h @ W.T + (((h @ P64_) @ A) @ B) @ M
        m = y.max(1)
        lse = m + np.log(np.exp(y - m[:, None]).sum(1))
        tot += np.sum(lse - y[np.arange(len(tg)), tg])
        correct += int((y.argmax(1) == tg).sum())
        n += len(tg)
    return float(tot / n), float(correct / n)


class Adam:
    def __init__(self, shape, lr, b1=0.9, b2=0.999):
        self.m = np.zeros(shape, np.float32)
        self.v = np.zeros(shape, np.float32)
        self.lr, self.b1, self.b2, self.t = lr, b1, b2, 0

    def step(self, x, g):
        self.t += 1
        self.m = self.b1 * self.m + (1 - self.b1) * g
        self.v = self.b2 * self.v + (1 - self.b2) * g * g
        return x - self.lr * (self.m / (1 - self.b1 ** self.t)) / (np.sqrt(self.v / (1 - self.b2 ** self.t)) + 1e-8)


def socket_bp(h, tg, A, B, W, M):
    """Exact gradient of the socket through the real head (ceiling, diagnosis only)."""
    hp = h @ P64_
    u = hp @ A
    y = h @ W.T + u @ (B @ M)
    n = len(tg)
    m = y.max(1)
    loss = float(np.mean(m + np.log(np.exp(y - m[:, None]).sum(1)) - y[np.arange(n), tg]))
    p = np.exp(y - m[:, None])
    p /= p.sum(1, keepdims=True)
    p[np.arange(n), tg] -= 1.0
    gh = (p / n) @ W         # dL/dh_eff   (23, 768)
    ghP = gh @ P64_            # (23, 64)
    dA = hp.T @ (ghP @ B.T)
    dB = u.T @ ghP
    return loss, dA.astype(np.float32), dB.astype(np.float32)


def zoa_step(h, tg, A, B, eps, k, rng, M):
    """Two-point rank-1 structured estimate, evaluated as a fused head pass."""
    hp = h @ P64_
    u = hp @ A
    y0 = h @ W_.T + u @ (B @ M)
    n = len(tg)
    ar = np.arange(n)
    gA = np.zeros_like(A)
    gB = np.zeros_like(B)
    for _ in range(k):
        w = rng.randint(0, 2, D_TAP).astype(np.float32) * 2 - 1
        s = rng.randint(0, 2, A.shape[1]).astype(np.float32) * 2 - 1
        s2 = rng.randint(0, 2, A.shape[1]).astype(np.float32) * 2 - 1
        v = rng.randint(0, 2, D_TAP).astype(np.float32) * 2 - 1
        a = (hp @ w)[:, None]
        bq = (u @ s2)[:, None]
        p1 = ((s @ B) @ M)[None, :]
        p2 = (v @ M)[None, :]
        delta = eps * (a * p1 + bq * p2)
        yp, ym = y0 + delta, y0 - delta
        m1, m2 = yp.max(1), ym.max(1)
        lp = m1 + np.log(np.exp(yp - m1[:, None]).sum(1)) - yp[ar, tg]
        lm = m2 + np.log(np.exp(ym - m2[:, None]).sum(1)) - ym[ar, tg]
        D = float(np.mean(lp - lm) / (2 * eps))
        gA += D * np.outer(w, s)
        gB += D * np.outer(s2, v)
    return gA / k, gB / k


def append_result(entry):
    try:
        d = json.load(open(RES))
    except Exception:
        d = {"meta": {}, "runs": []}
    d["runs"].append(entry)
    with open(RES, "w") as f:
        json.dump(d, f, indent=1)


def run(method, lr, seed, nreq, tag="main", eps=1e-2, k=32):
    global W_, P64_
    Htr, ytr, Hdv, ydv, Hbd, ybd, P64_ = load_cache()
    W_ = load_W()
    M = head_M(W_, P64_)
    rng = np.random.RandomState(seed)
    A = (rng.randn(D_TAP, RANK_SOCKET) / np.sqrt(D_TAP)).astype(np.float32)
    B = np.zeros((RANK_SOCKET, D_TAP), np.float32)
    oA, oB = Adam(A.shape, lr), Adam(B.shape, lr)
    ce0, ac0 = eval_ce(Hdv, ydv, A, B, M, W_)
    bce0, bac0 = eval_ce(Hbd, ybd, A, B, M, W_)
    t0 = time.time()
    trace = []
    for i in range(nreq):
        h, tg = Htr[i], ytr[i]
        if method == "bp":
            gA, gB = socket_bp(h, tg, A, B, W_, M)[1:]
        elif method == "noadapt":
            break
        else:
            gA, gB = zoa_step(h, tg, A, B, eps, k, rng, M)
        A = oA.step(A, gA)
        B = oB.step(B, gB)
        if (i + 1) % 50 == 0:
            ce, ac = eval_ce(Hdv, ydv, A, B, M, W_)
            trace.append([i + 1, float(ce), float(ac)])
    ce1, ac1 = eval_ce(Hdv, ydv, A, B, M, W_)
    bce1, bac1 = eval_ce(Hbd, ybd, A, B, M, W_)
    entry = {"method": method, "lr": lr, "seed": seed, "nreq": nreq, "k": k, "eps": eps, "tag": tag,
             "target_ce": [float(ce0), float(ce1)], "target_acc": [float(ac0), float(ac1)],
             "base_ce": [float(bce0), float(bce1)], "base_acc": [float(bac0), float(bac1)],
             "m_fro": float(np.linalg.norm(A @ B)), "trace": trace,
             "seconds": round(time.time() - t0, 1)}
    append_result(entry)
    print(json.dumps({kk: entry[kk] for kk in ["method", "lr", "seed", "nreq", "target_ce",
                                               "target_acc", "base_ce", "m_fro", "seconds"]}), flush=True)
    return entry


def cos_test(nreq=12, k=32, eps=1e-2):
    global W_, P64_
    Htr, ytr, Hdv, ydv, Hbd, ybd, P64_ = load_cache()
    W_ = load_W()
    M = head_M(W_, P64_)
    rng = np.random.RandomState(7)
    A = (rng.randn(D_TAP, RANK_SOCKET) / np.sqrt(D_TAP)).astype(np.float32)
    B = np.zeros((RANK_SOCKET, D_TAP), np.float32)
    oA, oB = Adam(A.shape, 3e-3), Adam(B.shape, 3e-3)
    cosines, theory = [], 1.0 / np.sqrt(1 + (2 * D_TAP * RANK_SOCKET - 1) / k)
    for i in range(nreq):
        h, tg = Htr[i], ytr[i]
        _, gA, gB = socket_bp(h, tg, A, B, W_, M)
        zA, zB = zoa_step(h, tg, A, B, eps, k, rng, M)
        num = float(np.sum(gA * zA) + np.sum(gB * zB))
        den = float(np.linalg.norm(np.concatenate([gA.ravel(), gB.ravel()])) *
                    np.linalg.norm(np.concatenate([zA.ravel(), zB.ravel()])) + 1e-30)
        cosines.append(num / den)
        A = oA.step(A, gA)
        B = oB.step(B, gB)
    out = {"cos_mean": float(np.mean(cosines)), "cos_std": float(np.std(cosines)),
           "prediction": float(theory), "k_kprobes": k, "eps": eps, "nreq": nreq,
           "per_request": [round(c, 4) for c in cosines]}
    append_result({"method": "cosine", "tag": "cos", **out})
    print(json.dumps(out), flush=True)


def cost():
    """Arithmetic of the fused ghost pass at the real shape, per token."""
    d_tap, d_model, V, k, Tt = D_TAP, 768, 50257, 32, T
    head_per_tok = 2 * d_model * V
    ghost_per_tok = k * (4 * d_tap * V / (Tt - P0 - 1) + 8 * V)
    inf_per_tok = 2 * 82e6
    out = {"head_share_of_inference": head_per_tok / inf_per_tok,
           "ghost_over_inference": ghost_per_tok / inf_per_tok,
           "ghost_over_head": ghost_per_tok / head_per_tok,
           "head_share_at_T256": head_per_tok / inf_per_tok,
           "note": "k=32 probes, 23 predictions per 32-token window; ghost = 4kd_tapV + 8kTV per request, i.e. 4kdV/23 + 8kV per scored token"}
    append_result({"method": "cost", "tag": "cost", **out})
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "prep"
    if cmd == "prep":
        prep()
    elif cmd == "lrgrid":
        m, lr = sys.argv[2], float(sys.argv[3])
        nreq = int(sys.argv[4]) if len(sys.argv) > 4 else 180
        seed = int(sys.argv[5]) if len(sys.argv) > 5 else 99
        run(m, lr, seed, nreq, tag="lrgrid")
    elif cmd == "run":
        run(sys.argv[2], float(sys.argv[3]), int(sys.argv[4]),
            int(sys.argv[5]) if len(sys.argv) > 5 else N_TRAIN,
            k=int(sys.argv[6]) if len(sys.argv) > 6 else 32)
    elif cmd == "cos":
        cos_test(int(sys.argv[2]) if len(sys.argv) > 2 else 12,
                 int(sys.argv[3]) if len(sys.argv) > 3 else 32)
    elif cmd == "cost":
        cost()
    else:
        raise SystemExit("unknown command")
