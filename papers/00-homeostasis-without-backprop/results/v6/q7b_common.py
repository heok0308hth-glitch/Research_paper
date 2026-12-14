"""q7b_common.py -- shared runtime for the 7B Kaggle queue (Qwen2.5-7B on 2 x T4).

Why this file exists
--------------------
Four papers (0, 19, 18, 17) have their claims measured only up to 1.5B / 135M / 82M.
The queue runs each one once at 7B on the same free Kaggle box, so the four scripts
must share exactly one way of loading the model, one way of measuring CE and one way
of writing results.  Nothing here is experiment-specific.

The two things that were not obvious and are settled here
---------------------------------------------------------
1. **Loading 7B in fp16 on 2 x T4 without accelerate.**  15.2 GB of weights do not fit
   on one 14.56 GiB T4.  Because `transformers` puts *no* device movement between
   decoder layers unless a dispatched device map adds it, the model is placed by hand
   (embed -> gpu0, 14 layers per GPU, norm+head -> last GPU) and `LM.forward` runs the
   decoder loop itself, moving the residual stream to each layer's device.  On a
   single device this loop is bit-identical to `model(input_ids=...)`; `check_identity`
   measures that (it is skipped only in the real split run, where the reference forward
   cannot exist on one device -- same convention as paper 20's kaggle_v7 verify).
2. **One socket convention for every script.**  A socket is a rank-r correction
   applied either at a block input ("write") or to the logits ("readout":
   z = hW + (hA)C).  Both are expressed as forward-pre-hooks with the branch kept out
   of the autograd graph, so a write arm's backward sees only the identity path -- the
   exp9 failure mode (socket Jacobian leaking into the credit) cannot happen here.

Conventions
-----------
* CE is nats/token, fp32, summed in chunks of `chunk` rows so a T x V fp32 copy of the
  logits (128 x 152064 x 4 B = 78 MB per row block) never exists.
* Every result file is written atomically after each completed unit, and a re-run
  resumes: a unit whose key is already in the JSON is skipped.
"""

import gc
import json
import os
import sys
import time
import urllib.request

import torch

# ------------------------------------------------------------------ logging
T_START = time.time()


def log(msg, tag=""):
    el = time.time() - T_START
    print("[%6.1f s]%s %s" % (el, (" " + tag) if tag else "", msg), flush=True)


def hms(s=None):
    s = time.time() - T_START if s is None else s
    return "%d:%02d:%02d" % (int(s) // 3600, (int(s) % 3600) // 60, int(s) % 60)


# ------------------------------------------------------------------ results IO
def _jsonable(o):
    if isinstance(o, (torch.Tensor,)):
        return o.detach().float().cpu().tolist()
    if hasattr(o, "item"):
        try:
            return o.item()
        except Exception:
            pass
    if isinstance(o, (set, tuple)):
        return list(o)
    return str(o)


class Res:
    """One JSON document per script, written atomically after every completed unit."""

    def __init__(self, path, meta=None):
        self.path = path
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        self.d = {}
        if os.path.exists(path):
            try:
                with open(path) as f:
                    self.d = json.load(f)
                log("resume: %s (%d keys)" % (path, len(self.d)))
            except Exception as e:
                log("resume failed (%r), starting empty" % (e,))
                self.d = {}
        if meta:
            self.d.setdefault("meta", {}).update(meta)
        self.save()

    def node(self, *keys):
        d = self.d
        for k in keys:
            d = d.setdefault(k, {})
        return d

    def get(self, *keys, default=None):
        d = self.d
        for k in keys:
            if not isinstance(d, dict) or k not in d:
                return default
            d = d[k]
        return d

    def done(self, *keys):
        v = self.get(*keys)
        return isinstance(v, dict) and v.get("_done") is True

    def put(self, keys, obj, note=""):
        d = self.node(*keys)
        d.update(obj)
        d["_done"] = True
        self.save(note or ".".join(keys))

    def put_raw(self, keys, obj, note=""):
        self.node(*keys).update(obj)
        self.save(note or ".".join(keys))

    def save(self, note=""):
        tmp = self.path + ".tmp"
        with open(tmp, "w") as f:
            json.dump(self.d, f, indent=1, default=_jsonable, sort_keys=False)
        os.replace(tmp, self.path)
        if note:
            log("saved %s (%s)" % (os.path.basename(self.path), note))


# ------------------------------------------------------------------ environment
def env_report():
    import transformers
    try:
        import accelerate
        acc = accelerate.__version__
    except Exception:
        acc = "MISSING"
    gpus = []
    if torch.cuda.is_available():
        for g in range(torch.cuda.device_count()):
            p = torch.cuda.get_device_properties(g)
            gpus.append(dict(i=g, name=p.name, gib=round(p.total_memory / 2 ** 30, 2)))
    return dict(torch=torch.__version__, transformers=transformers.__version__,
                accelerate=acc, cuda=torch.cuda.is_available(), gpus=gpus,
                python=sys.version.split()[0], cwd=os.getcwd())


def peak_vram_gb():
    if not torch.cuda.is_available():
        return None
    vals = []
    for g in range(torch.cuda.device_count()):
        vals.append(torch.cuda.max_memory_allocated(g) / 2 ** 30)
    return dict(max=round(max(vals), 3), per_gpu=[round(v, 3) for v in vals])


def reset_peak():
    if torch.cuda.is_available():
        for g in range(torch.cuda.device_count()):
            torch.cuda.reset_peak_memory_stats(g)


# ------------------------------------------------------------------ tiny dry-run model
class ByteTok:
    """Byte tokenizer: dry mode needs a vocabulary but no download."""

    vocab_size = 256

    def __call__(self, text, add_special_tokens=False, return_tensors=None, **kw):
        ids = list(text.encode("utf-8", "ignore")) or [32]
        return {"input_ids": ids}

    def decode(self, ids):
        try:
            return bytes(int(i) % 256 for i in ids).decode("utf-8", "ignore")
        except Exception:
            return ""


def make_tiny(vocab=256, d=64, layers=3, heads=4, kv=2, inter=128, dtype=torch.float32):
    """A random Qwen2 with the 7B's code path and none of its size."""
    from transformers import Qwen2Config, Qwen2ForCausalLM
    cfg = Qwen2Config(vocab_size=vocab, hidden_size=d, intermediate_size=inter,
                      num_hidden_layers=layers, num_attention_heads=heads,
                      num_key_value_heads=kv, max_position_embeddings=4096,
                      tie_word_embeddings=False)
    torch.manual_seed(7)
    m = Qwen2ForCausalLM(cfg)
    m.eval()
    for p in m.parameters():
        p.requires_grad_(False)
    return m.to(dtype)


# ------------------------------------------------------------------ model loading
class LM:
    """The model plus the taps every arm needs (see the module docstring)."""

    def __init__(self, model, tok, note="", placement=None, params=None):
        self.m = model
        self.tok = tok
        self.note = note
        self.placement = placement or {}
        inner = getattr(model, "model", None)
        if inner is not None and hasattr(inner, "layers"):
            self.family = "llama"
            self.layers = inner.layers
            self.embed = inner.embed_tokens
            self.norm = inner.norm
            self.rot = getattr(inner, "rotary_emb", None)
            self.head = model.lm_head
        elif hasattr(model, "transformer") and hasattr(model.transformer, "h"):
            self.family = "gpt2"
            self.layers = model.transformer.h
            self.embed = model.transformer.wte
            self.norm = model.transformer.ln_f
            self.rot = None
            self.head = model.lm_head
        else:
            raise AttributeError("LM: no decoder stack on %s" % type(model).__name__)
        cfg = model.config
        self.L = len(self.layers)
        self.d = int(cfg.hidden_size)
        self.V = int(cfg.vocab_size)
        self.dtype = next(model.parameters()).dtype
        self.in_dev = self.embed.weight.device
        self.out_dev = self.head.weight.device
        self.params = params or sum(p.numel() for p in model.parameters())
        # trunk_leaf: make the embed output a leaf that requires grad, so a backward runs
        # through every decoder layer (activation grads only -- weights stay frozen).  This
        # is how a *trunk* backward is priced without storing 7B of weight gradients.
        self.trunk_leaf = False
        for p in model.parameters():
            p.requires_grad_(False)

    # ---------------- plumbing
    def layer_dev(self, i):
        try:
            return next(self.layers[i].parameters()).device
        except StopIteration:
            return self.in_dev

    def dev(self):
        return self.out_dev

    def encode(self, text):
        out = self.tok(text, add_special_tokens=False)
        # transformers 5 returns a BatchEncoding that is no longer a dict: read the field
        ids = getattr(out, "input_ids", None)
        if ids is None and isinstance(out, dict):
            ids = out["input_ids"]
        if ids is None:
            ids = out
        if isinstance(ids, list) and ids and isinstance(ids[0], list):
            ids = ids[0]
        return torch.tensor([int(x) for x in ids], dtype=torch.long)

    def ntok(self, text):
        return int(self.encode(text).numel())

    # ---------------- sockets
    @staticmethod
    def _write_hook(A, B, qf, box, is_leaf, li):
        """h <- h + (h A) B at this block's input.

        `h` is read detached for the socket's own gradient (box["h<li>"]), and the
        correction is added outside the graph, so a later backward sees the identity
        path only -- this is what makes "one block of backward" a real cost number.
        """
        def hook(module, args):
            h = args[0]
            hd = h.detach()
            u = hd.float() @ A.float()
            Bq = B if qf is None else qf(B)
            corr = u @ Bq.float()
            if is_leaf:
                leaf = hd.clone().requires_grad_(True)
                new = (leaf.float() + corr).to(h.dtype)
                box["leaf%d" % li] = leaf
            else:
                new = (h.float() + corr).to(h.dtype)
            box["h%d" % li] = hd
            box["Bq%d" % li] = Bq
            if new.requires_grad:
                new.register_hook(lambda g, li=li: box.__setitem__("e%d" % li, g))
            return (new,) + tuple(args[1:])
        return hook

    @staticmethod
    def _head_hook(A, B, qf, box, is_leaf):
        """Same correction as _write_hook, but applied to the head input (paper 18's socket).

        z = (h + (h A) B) W.  The socket branch stays out of the graph, so the credit that
        reaches it is the identity path only and the head re-read (delta W^T) is the only
        cost of the exact gradient.
        """
        def hook(module, args):
            h = args[0]
            hd = h.detach()
            u = hd.float() @ A.float()
            Bq = B if qf is None else qf(B)
            corr = u @ Bq.float()
            if is_leaf:
                leaf = hd.clone().requires_grad_(True)
                new = (leaf.float() + corr).to(h.dtype)
                box["leafH"] = leaf
            else:
                new = (h.float() + corr).to(h.dtype)
            box["hH"] = hd
            box["BqH"] = Bq
            if new.requires_grad:
                new.register_hook(lambda g: box.__setitem__("eH", g))
            return (new,) + tuple(args[1:])
        return hook

    # ---------------- forward
    def forward(self, ids, sockets=(), grab_head=False, grad=False, want_layer_inputs=(),
                head_socket=None):
        """sockets: [(layer_index, A, B, quantiser or None, is_leaf)].

        head_socket: (A, B, quantiser or None, is_leaf) applied at the head input.
        Returns (logits, box).  box carries h<li>/e<li>/Bq<li> per layer socket, hH/eH/BqH
        for the head socket, and "h" (the head input) when grab_head.
        """
        handles, box = [], {}
        for li, A, B, qf, is_leaf in sockets:
            handles.append(self.layers[li].register_forward_pre_hook(
                self._write_hook(A, B, qf, box, is_leaf, li)))
        if head_socket is not None:
            A, B, qf, is_leaf = head_socket
            handles.append(self.head.register_forward_pre_hook(
                self._head_hook(A, B, qf, box, is_leaf)))
        for li in want_layer_inputs:
            li = int(li)

            def grab(module, args, li=li):
                box["in%d" % li] = args[0].detach()
            handles.append(self.layers[li].register_forward_pre_hook(grab))
        if grab_head:
            handles.append(self.head.register_forward_pre_hook(
                lambda module, args: box.__setitem__("h", args[0])))
        try:
            if grad:
                out = self._run(ids)
            else:
                with torch.no_grad():
                    out = self._run(ids)
        finally:
            for hd in handles:
                hd.remove()
        return out, box
    def _layer_kwargs(self, layer):
        """Which keyword arguments this transformers version's decoder layer accepts.

        v5 passes position embeddings in (the layer no longer computes them) and v4 does
        not, so the call is built from the signature instead of pinning one API.
        """
        import inspect
        if not hasattr(self, "_sig"):
            self._sig = {}
        key = type(layer).__name__
        if key not in self._sig:
            self._sig[key] = set(inspect.signature(layer.forward).parameters)
        return self._sig[key]

    def _run(self, ids):
        if self.family == "llama":
            ids = ids.to(self.in_dev)
            h = self.embed(ids)
            if getattr(self, "trunk_leaf", False):
                h = h.detach().requires_grad_(True)
            pos = torch.arange(ids.shape[-1], device=self.in_dev).unsqueeze(0)
            pe = None if self.rot is None else self.rot(h, pos)
            for i, layer in enumerate(self.layers):
                dev = self.layer_dev(i)
                if h.device != dev:
                    h = h.to(dev)
                if h.dtype != self.dtype:
                    h = h.to(self.dtype)
                pp = pos.to(dev)
                sig = self._layer_kwargs(layer)
                kw = {}
                if "attention_mask" in sig:
                    kw["attention_mask"] = None
                if "position_ids" in sig:
                    kw["position_ids"] = pp
                if "position_embeddings" in sig and pe is not None:
                    kw["position_embeddings"] = (pe[0].to(dev), pe[1].to(dev))
                if "use_cache" in sig:
                    kw["use_cache"] = False
                out = layer(h, **kw)
                h = out[0] if isinstance(out, tuple) else out
            if h.device != self.out_dev:
                h = h.to(self.out_dev)
            h = self.norm(h)
            return self.head(h)
        return self.m(input_ids=ids.to(self.in_dev), use_cache=False).logits

    @torch.no_grad()
    def logits(self, ids):
        return self.forward(ids)[0]

    def check_identity(self, ids):
        """Manual loop vs transformers' own forward on the same device (dry mode)."""
        with torch.no_grad():
            ref = self.m(input_ids=ids.to(self.in_dev), use_cache=False).logits
            mine = self._run(ids)
        d = (mine.float() - ref.float()).abs()
        return dict(maxdiff=float(d.max()), scale=float(ref.float().abs().max()),
                    bitwise=bool((mine == ref).all()))

    def rms_where(self, ids, where="head"):
        """RMS of the residual stream entering the head or a given layer (socket init)."""
        if where == "head":
            with torch.no_grad():
                _, box = self.forward(ids, grab_head=True)
            return float(box["h"].float().pow(2).mean().sqrt())
        with torch.no_grad():
            _, box = self.forward(ids, want_layer_inputs=(where,))
        return float(box["in%d" % where].float().pow(2).mean().sqrt())

    def free(self):
        self.m = None
        self.layers = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


_MEMO = {}


def load_lm(name="Qwen/Qwen2.5-7B", mode="auto", dtype=torch.float16, dry=False,
            tiny_cfg=None):
    """Load a model into a hand-made device placement.  Returns an LM."""
    if dry:
        cfg = tiny_cfg or {}
        m = make_tiny(**cfg)
        lm = LM(m, ByteTok(), note="tiny random Qwen2 (dry mode)",
                placement={i: "cpu" for i in range(len(m.model.layers))})
        return lm
    from transformers import AutoModelForCausalLM, AutoTokenizer
    n_gpu = torch.cuda.device_count() if torch.cuda.is_available() else 0
    if mode == "auto":
        mode = "split" if n_gpu >= 2 else ("single" if n_gpu == 1 else "cpu")
    if mode == "cpu":
        dtype = torch.float32
    if mode in ("split", "single") and n_gpu == 0:
        raise RuntimeError("mode %s needs a GPU" % mode)
    kw = dict(attn_implementation="sdpa")
    try:
        model = AutoModelForCausalLM.from_pretrained(name, dtype=dtype,
                                                    low_cpu_mem_usage=True, **kw)
    except TypeError:
        model = AutoModelForCausalLM.from_pretrained(name, torch_dtype=dtype,
                                                    low_cpu_mem_usage=True, **kw)
    except Exception as e:
        log("load with dtype= failed (%r); retrying with torch_dtype" % (e,))
        model = AutoModelForCausalLM.from_pretrained(name, torch_dtype=dtype,
                                                    low_cpu_mem_usage=True, **kw)
    tok = AutoTokenizer.from_pretrained(name)
    log("loaded %s (%s, %.2f B params)" % (name, dtype,
                                           sum(p.numel() for p in model.parameters()) / 1e9))

    inner = model.model if hasattr(model, "model") and hasattr(model.model, "layers") else None
    placement = {}
    if inner is not None:
        NTOT = int(model.config.num_hidden_layers)
        n_use = 1 if mode == "single" else n_gpu
        elem = 2 if dtype in (torch.float16, torch.bfloat16) else 4
        layer_bytes = sum(p.numel() for p in inner.layers[0].parameters()) * elem
        extra = (sum(p.numel() for p in inner.embed_tokens.parameters())
                 + sum(p.numel() for p in inner.norm.parameters())
                 + sum(p.numel() for p in model.lm_head.parameters())) * elem
        remaining = [int(0.72 * torch.cuda.get_device_properties(g).total_memory)
                     for g in range(n_use)]
        remaining[0] -= extra                      # embed lives on gpu0
        assign = {}
        for l in range(NTOT):
            g = max(range(n_use), key=lambda i: remaining[i])
            if remaining[g] < layer_bytes:
                raise RuntimeError("placement: layer %d (%.0f MiB) does not fit; "
                                   "single-GPU fp16 7B needs offload, which this harness "
                                   "does not support -- use a 2 x T4 session"
                                   % (l, layer_bytes / 2 ** 20))
            assign[l] = g
            remaining[g] -= layer_bytes
        inner.embed_tokens.to(0)
        for l, g in assign.items():
            inner.layers[l].to(g)
        last = assign[NTOT - 1]
        inner.norm.to(last)
        model.lm_head.to(last)
        if getattr(inner, "rotary_emb", None) is not None:
            inner.rotary_emb.to(0)
        placement = {l: int(g) for l, g in assign.items()}
        per = {g: sum(1 for v in assign.values() if v == g) for g in range(n_use)}
        note = "fp16 fp16 x %d GPU: %s" % (n_use, " ".join("gpu%d=%dL" % (g, n) for g, n in per.items()))
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        log("placement %s (free per gpu %.1f GiB)" %
            (per, min(remaining) / 2 ** 30))
    else:
        if torch.cuda.is_available():
            model.to(0)
        note = "single device, %s family" % ("gpt2" if hasattr(model, "transformer") else "?")

    model.eval()
    lm = LM(model, tok, note=note, placement=placement)
    return lm


# ------------------------------------------------------------------ loss
def chunked_ce(logits, targets, halo=None, h_head=None, gA=None, gC=None, chunk=64):
    """Sum of cross entropy (nats) over the rows of `logits`, fp32, chunked.

    If gA/gC are given, the exact readout-socket gradient is accumulated from delta
    alone (u = h A, z = logits + u C, delta = (softmax(z) - onehot) / N):
        gC += u^T delta,   gA += h^T (delta C^T)
    No autograd anywhere: that is the arm's whole claim.
    """
    N = logits.shape[0]
    # targets are index tensors built on the CPU (window slicing); gather needs them on the
    # logits' device.  Done here once so no call site can get it wrong (paper 0's 7B run died
    # twice on exactly this).
    targets = targets.to(logits.device)
    parts = []
    for f0 in range(0, N, chunk):
        f1 = min(N, f0 + chunk)
        z = logits[f0:f1].float()
        u = None
        if halo is not None:
            A, C = halo
            u = h_head[f0:f1].detach().float() @ A.float()
            z = z + u @ C.float()
        lsm = torch.log_softmax(z, -1)
        y = targets[f0:f1]
        parts.append(-lsm.gather(1, y[:, None]).sum())
        if gA is not None:
            p = lsm.detach().exp()
            p.scatter_add_(1, y[:, None], torch.full_like(p[:, :1], -1.0))
            p = p / N
            if gC is not None:
                gC += u.detach().T @ p
            gA += h_head[f0:f1].detach().float().T @ (p @ C.float().T)
    return torch.stack(parts).sum()


def delta_wt(p, W, n_chunk=8):
    """e = p @ W in fp32, blocked over the vocabulary so W's fp32 copy never exists whole.

    W is the head (V, d); a single W.float() is 2.2 GB at V=152064, d=3584, so the head
    re-read is done in n_chunk row blocks of W.
    """
    rows, V = p.shape[0], W.shape[0]
    out = torch.zeros(rows, W.shape[1], device=p.device, dtype=torch.float32)
    step = (V + n_chunk - 1) // n_chunk
    for v0 in range(0, V, step):
        v1 = min(V, v0 + step)
        out.add_(p[:, v0:v1] @ W[v0:v1].float())
    return out


def socket_grads(h_in, Bq, A, e):
    """Exact (A, B) gradient of a write socket from the error at its output."""
    d = h_in.shape[-1]
    hN = h_in.reshape(-1, d).float()
    eN = e.reshape(-1, e.shape[-1]).float()
    u = hN @ A.float()
    gA = hN.T @ (eN @ Bq.float().T)
    gB = u.T @ eN
    return gA, gB


# ------------------------------------------------------------------ optimizer
class AdamL:
    """Adam (0.9, 0.999) over an explicit list of tensors (fp32 params)."""

    def __init__(self, params, lr, b1=0.9, b2=0.999, eps=1e-8):
        self.ps = list(params)
        self.ms = [torch.zeros_like(p) for p in self.ps]
        self.vs = [torch.zeros_like(p) for p in self.ps]
        self.lr, self.b1, self.b2, self.eps, self.t = lr, b1, b2, eps, 0

    @torch.no_grad()
    def step(self, grads):
        self.t += 1
        c1 = 1 - self.b1 ** self.t
        c2 = 1 - self.b2 ** self.t
        for p, g, m, v in zip(self.ps, grads, self.ms, self.vs):
            if g is None:
                continue
            m.mul_(self.b1).add_(g, alpha=1 - self.b1)
            v.mul_(self.b2).addcmul_(g, g, value=1 - self.b2)
            p.addcdiv_(m / c1, (v / c2).sqrt().add_(self.eps), value=-self.lr)


# ------------------------------------------------------------------ quantization (W4A4, KV4, LN4)
def linear_like(m):
    """Linear, or gpt2's fused Conv1D (same x W + b math, different class)."""
    return type(m).__name__ in ("Linear", "Conv1D")


def quant_group(t, bits=4, g=128):
    """Groupwise symmetric quantisation along the last axis, groups of `g`.

    Exact shape-preserving round trip: t -> same dtype tensor with one scale per
    (row, group).  Done on the tensor's own device; callers pass whole layers, never
    the full 7B at once.
    """
    orig_dtype = t.dtype
    x = t.float()
    sh = x.shape
    n = sh[-1]
    x2 = x.reshape(-1, n)
    g = max(1, min(int(g), n))
    pad = (-n) % g
    if pad:
        x2 = torch.cat([x2, torch.zeros(x2.shape[0], pad, device=x.device)], dim=1)
    Xg = x2.reshape(x2.shape[0], -1, g)
    qmax = float(2 ** (bits - 1) - 1)
    step = Xg.abs().amax(dim=2, keepdim=True) / qmax
    step = step.clamp_min(1e-12)
    Q = (Xg / step).round() * step
    out = Q.reshape(x2.shape[0], -1)[:, :n]
    return out.reshape(sh).to(orig_dtype)


class QuantAct:
    """Per-token, per-group INT{bits} activation quantisation inside every Linear."""

    def __init__(self, bits=4, g=128, skip_prefix=("lm_head",)):
        self.bits, self.g = bits, g
        self.skip = skip_prefix
        self.handles = []
        self.calls = 0

    def arm(self, model, skip_names=()):
        def hook(module, args):
            if not args:
                return None
            x = args[0]
            self.calls += 1
            return (quant_group(x, self.bits, self.g),) + tuple(args[1:])

        for name, mod in model.named_modules():
            if not linear_like(mod):
                continue
            if any(s in name for s in self.skip) or any(s == name for s in skip_names):
                continue
            self.handles.append(mod.register_forward_pre_hook(hook))
        return self

    def disarm(self):
        for h in self.handles:
            h.remove()
        self.handles = []


E2M1 = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
TOP = 6.0


class E2M1Write:
    """4-bit E2M1 write with paper 17's window clamp (per-row scale, no fp32 shadow)."""

    def __init__(self, shape, clamp=True, device="cpu", dtype=torch.float32):
        self.clamp = clamp
        self.levels = torch.tensor(E2M1, device=device, dtype=dtype)
        self.scale = torch.full((shape[0], 1), 1e-6, device=device, dtype=dtype)
        self.calls = 0
        self.cnt_n = torch.zeros((), device=device, dtype=torch.long)
        self.cnt_risk = torch.zeros((), device=device, dtype=torch.long)
        self.cnt_sat = torch.zeros((), device=device, dtype=torch.long)
        self.cnt_clamp = torch.zeros((), device=device, dtype=torch.long)

    @torch.no_grad()
    def q(self, X):
        lag = self.scale
        rowmax = X.abs().amax(1, keepdim=True)
        over = X.abs() > TOP * lag
        self.calls += 1
        self.cnt_n += X.numel()
        self.cnt_risk += over.sum()
        if self.clamp:
            self.cnt_clamp += (rowmax > TOP * lag).any().long()
            s = torch.maximum(lag, rowmax / TOP).clamp_min(1e-30)
        else:
            s = lag.clamp_min(1e-30)
        self.scale = s
        idx = ((X / s).abs().unsqueeze(-1) - self.levels).abs().argmin(-1)
        self.cnt_sat += (idx == len(E2M1) - 1).sum()
        return (self.levels[idx] * s).to(X.dtype)

    def sat_frac(self):
        return float(self.cnt_sat) / max(1, int(self.cnt_n))

    def risk_frac(self):
        return float(self.cnt_risk) / max(1, int(self.cnt_n))

    def clamp_writes(self):
        return float(self.cnt_clamp) / max(1, self.calls)


# ------------------------------------------------------------------ tensors / metrics
def cos(a, b):
    a = a.float().reshape(-1)
    b = b.float().reshape(-1)
    na, nb = a.norm(), b.norm()
    if float(na) == 0.0 or float(nb) == 0.0:
        return 0.0
    return float((a @ b) / (na * nb))


def spec_norm(X, iters=24, v=None):
    """Largest singular value by power iteration (no SVD of a 18944 x 3584 matrix)."""
    m, n = X.shape
    if v is None:
        v = torch.ones(n, device=X.device, dtype=torch.float32)
    v = v / v.norm()
    for _ in range(iters):
        w = X @ v
        w = w / w.norm().clamp_min(1e-300)
        v = X.T @ w
        v = v / v.norm().clamp_min(1e-300)
    return float((X @ v).norm()), v


def sample_batch(tokens, B, T, g):
    n = tokens.numel()
    ix = torch.randint(0, n - T - 1, (B,), generator=g)
    return torch.stack([tokens[i:i + T + 1] for i in ix])


def windows(ids, n, T, seed):
    g = torch.Generator().manual_seed(seed)
    ix = torch.randint(0, ids.numel() - T - 1, (n,), generator=g)
    return torch.stack([ids[i:i + T + 1] for i in ix])


def _sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


class Timer:
    def __init__(self):
        self.t0 = time.perf_counter()

    def __enter__(self):
        self.t0 = time.perf_counter()
        _sync()
        return self

    def __exit__(self, *a):
        _sync()
        self.dt = time.perf_counter() - self.t0

    def s(self):
        _sync()
        return time.perf_counter() - self.t0


# ------------------------------------------------------------------ data
def fetch(url, path, timeout=180):
    if os.path.exists(path) and os.path.getsize(path) > 0:
        return path
    t = time.time()
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with urllib.request.urlopen(url, timeout=timeout) as r, open(path, "wb") as f:
        f.write(r.read())
    log("fetched %.1f MB in %.0fs  %s" % (os.path.getsize(path) / 2 ** 20,
                                          time.time() - t, os.path.basename(path)))
    return path


GUTENBERG = {
    "smith": ["https://www.gutenberg.org/files/3300/3300-0.txt",
              "https://www.gutenberg.org/cache/epub/3300/pg3300.txt"],
    "alice": ["https://www.gutenberg.org/files/11/11-0.txt",
              "https://www.gutenberg.org/cache/epub/11/pg11.txt"],
    "pride": ["https://www.gutenberg.org/files/1342/1342-0.txt",
              "https://www.gutenberg.org/cache/epub/1342/pg1342.txt"],
}


def gb_text(which, dest, chars=2_000_000):
    """A Gutenberg book as plain text (fails over between mirrors)."""
    path = os.path.join(dest, which + ".txt")
    if os.path.exists(path):
        return open(path, encoding="utf-8", errors="ignore").read()[:chars]
    for url in GUTENBERG[which]:
        try:
            fetch(url, path)
            break
        except Exception as e:
            log("gutenberg %s mirror failed: %r" % (which, e))
    if not os.path.exists(path):
        raise RuntimeError("could not fetch %s from gutenberg" % which)
    return open(path, encoding="utf-8", errors="ignore").read()[:chars]


WIKI = {"train": "https://huggingface.co/datasets/Salesforce/wikitext/resolve/main/"
                 "wikitext-103-raw-v1/train-00000-of-00002.parquet"}

CODE_FILES = ["_pydecimal.py", "argparse.py", "typing.py", "dataclasses.py", "enum.py",
              "pathlib.py", "struct.py", "unittest/case.py"]
CODE_BASE = "https://raw.githubusercontent.com/python/cpython/v3.12.0/Lib/"


def wiki_text(dest, limit=4_000_000, prefer_gutenberg=False):
    """wikitext-103 raw train shard as one string (parquet, else Gutenberg prose)."""
    if prefer_gutenberg:
        return gb_text("pride", dest, chars=limit)
    try:
        import pyarrow.parquet as pq
        p = fetch(WIKI["train"], os.path.join(dest, "wt_train.parquet"), timeout=300)
        tb = pq.read_table(p)
        col = "text" if "text" in tb.column_names else tb.column_names[0]
        return "\n".join(tb.column(col).to_pylist())[:limit]
    except Exception as e:
        log("wikitext parquet unavailable (%r); falling back to Pride and Prejudice" % (e,))
        return gb_text("pride", dest, chars=limit)


def code_text(dest, limit=1_500_000):
    out = []
    for f in CODE_FILES:
        try:
            p = fetch(CODE_BASE + f, os.path.join(dest, "code_" + f.replace("/", "_")))
            out.append("\n\n# ---- %s ----\n\n" % f + open(p, encoding="utf-8",
                                                       errors="ignore").read())
        except Exception as e:
            log("code file %s failed: %r" % (f, e))
    txt = "".join(out)
    if not txt:
        raise RuntimeError("no code corpus")
    return txt[:limit]


def norm_modules(lm):
    """Every normalisation layer with a weight: llama input/post norms or gpt2 ln_1/ln_2.

    Returned as (tag, module) so the certified setpoint and its byte count do not depend on
    the architecture family (or on transformers renaming an attribute between versions).
    """
    out = [("nf", lm.norm)]
    for li, layer in enumerate(lm.layers):
        for nm in ("input_layernorm", "post_attention_layernorm", "ln_1", "ln_2", "ln_f"):
            m = getattr(layer, nm, None)
            if m is not None and getattr(m, "weight", None) is not None:
                out.append(("l%d.%s" % (li, nm), m))
    return out


def dry_text(dest=None, chars=40_000):
    base = ("The quick brown fox jumps over the lazy dog. " * 40 + "\n") * 40
    return base[:chars]


# ------------------------------------------------------------------ table printing
def table(rows, cols, widths=None):
    if not rows:
        log("(no rows)")
        return
    w = widths or {c: max(len(str(c)), max(len("%.4g" % r.get(c, 0)) if isinstance(r.get(c), float)
                                            else len(str(r.get(c, ""))) for r in rows))
                   for c in cols}
    print("  " + "  ".join(str(c).ljust(w[c]) for c in cols), flush=True)
    for r in rows:
        cells = []
        for c in cols:
            v = r.get(c, "")
            cells.append(("%.4g" % v if isinstance(v, float) else str(v)).ljust(w[c]))
        print("  " + "  ".join(cells), flush=True)
