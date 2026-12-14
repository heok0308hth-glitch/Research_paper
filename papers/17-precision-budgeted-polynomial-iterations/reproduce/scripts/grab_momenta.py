"""Collect momentum-like matrices from a pretrained LLM: EMA (beta=0.95) of per-batch gradients
with the weights frozen, for q_proj / up_proj / down_proj of selected layers. Saves float64 .npy."""
import sys, numpy as np, torch
from transformers import AutoModelForCausalLM, AutoTokenizer
name, text, outdir = sys.argv[1], sys.argv[2], sys.argv[3]
torch.manual_seed(0); torch.set_num_threads(2)
tok = AutoTokenizer.from_pretrained(name); model = AutoModelForCausalLM.from_pretrained(name, torch_dtype=torch.float32)
model.train(False)
ids = tok(open(text, encoding='utf-8', errors='ignore').read()[20000:400000], return_tensors='pt').input_ids[0]
L = model.config.num_hidden_layers; layers = sorted(set([0, L//4, L//2, 3*L//4, L-1]))
targets = {f'model.layers.{i}.{m}.weight' for i in layers for m in ('self_attn.q_proj', 'mlp.up_proj', 'mlp.down_proj')}
params = {n: p for n, p in model.named_parameters() if n in targets}
for n, p in model.named_parameters(): p.requires_grad_(n in targets)
mom = {n: torch.zeros_like(p) for n, p in params.items()}
B, T, steps, beta = 4, 128, 12, 0.95
for s in range(steps):
    off = s * B * T
    x = ids[off: off + B*T].view(B, T)
    out = model(input_ids=x, labels=x); model.zero_grad(); out.loss.backward()
    for n, p in params.items(): mom[n].mul_(beta).add_(p.grad)
    print(f'step {s} loss {out.loss.item():.3f}', flush=True)
for n, m in mom.items(): np.save(f'{outdir}/{n}.npy', m.double().numpy())
print('saved', len(mom))
