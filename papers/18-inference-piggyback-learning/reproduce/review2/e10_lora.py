"""E10. LoRA reference for E7: rank 8 on q_proj and v_proj of all 24 layers, full backward, same windows, order, seeds, Adam."""
import os as _os
_HERE = _os.path.dirname(_os.path.abspath(__file__))
REPRO = _os.environ.get("PAPER18_REPRODUCE", _os.path.abspath(_os.path.join(_HERE, ".."))) + "/"
PAPERS = _os.environ.get("PAPERS", _os.path.abspath(_os.path.join(REPRO, "..", ".."))) + "/"
RES = _HERE + "/results/"
CACHE = _HERE + "/cache/"
_os.makedirs(CACHE, exist_ok=True)
import os,sys,json,math,time,numpy as np,torch
NT=int(os.environ.get("NT","2")); torch.set_num_threads(NT); torch.manual_seed(0)
C=CACHE+""; OUT=RES+"e10_lora.json"; T=128
from transformers import AutoModelForCausalLM
m=AutoModelForCausalLM.from_pretrained("Qwen/Qwen2.5-0.5B",dtype=torch.float32).eval(); m.requires_grad_(False)
D={k:torch.load(C+k+".pt")["ids"] for k in("train","dev","eval","wiki")}
class L(torch.nn.Module):
    def __init__(s,b): super().__init__(); s.b=b; s.A=s.B=None
    def forward(s,x): return s.b(x)+(x@s.A)@s.B
mods=[]
for l in m.model.layers:
    for n in("q_proj","v_proj"): w=L(getattr(l.self_attn,n)); setattr(l.self_attn,n,w); mods.append(w)
def reset(seed):
    g=torch.Generator().manual_seed(seed); P=[]
    for w in mods: w.A=(torch.randn(w.b.in_features,8,generator=g)/math.sqrt(w.b.in_features)).requires_grad_(); w.B=torch.zeros(8,w.b.out_features).requires_grad_(); P+=[w.A,w.B]
    return P
def loss(ids): return torch.nn.functional.cross_entropy(m(input_ids=ids[None,:T]).logits[0],ids[1:T+1])
def ce(S):
    with torch.no_grad(): return [loss(x).item() for x in D[S]]
def run(lr,seed,steps,evs):
    P=reset(seed); opt=torch.optim.Adam(P,lr=lr); o=np.random.default_rng(1000+seed).permutation(len(D["train"])); t0=time.time(); tr=[]
    for t in range(steps):
        if t==120: tr.append({k:float(np.mean(ce(k))) for k in evs})
        opt.zero_grad(); loss(D["train"][o[t]]).backward(); opt.step()
    return dict(lr=lr,seed=seed,step_s=(time.time()-t0)/steps,mid=tr,final={k:ce(k) for k in evs},params=sum(p.numel() for p in P))
R=json.load(open(OUT)) if os.path.exists(OUT) else dict(pilot={},runs={})
sv=lambda:json.dump(R,open(OUT,"w"),indent=1)
if "time" in sys.argv: reset(0); t=time.time(); [loss(D["train"][i]).backward() for i in range(3)]; print("s/step",(time.time()-t)/3); sys.exit()
for lr in(1e-4,3e-4,1e-3):
    if str(lr) not in R["pilot"]: R["pilot"][str(lr)]=float(np.mean(run(lr,100,120,("dev",))["final"]["dev"])); sv(); print("pilot",lr,R["pilot"][str(lr)],flush=True)
lr=float(min(R["pilot"],key=R["pilot"].get))
for s in range(3):
    if str(s) not in R["runs"]: R["runs"][str(s)]=run(lr,s,240,("eval","wiki")); sv(); q=R["runs"][str(s)]; print("lora",lr,s,{k:round(np.mean(v),4) for k,v in q["final"].items()},"%.2fs/step"%q["step_s"],flush=True)
