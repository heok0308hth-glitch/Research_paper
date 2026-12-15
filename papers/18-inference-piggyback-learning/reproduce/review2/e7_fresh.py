"""E7. A stream the model cannot have seen: the author's own 2026 manuscripts (LaTeX), Qwen2.5-0.5B
(released September 2024), split by paper.  train: papers 00, 17, 20; dev: paper 18 (2026-12 markdown);
eval: paper 19; control: WikiText-2 test.  240 distinct windows, one pass, T=128.
Arms (late tap, full-width socket unless noted), all at the head stage:
  exact    autograd-equal gradient, needs W^T                              rank 8
  readout  Prop. 5, 2k=64 serving-direction rows (8 exact + 56 sketch)     rank 8
  jvp      scalar forward-mode ghost, same 64 rows (k=32)                  rank 8
  halfB    B frozen to 64 leading principal directions, A trained; exact from the same 64 rows
stages: extract | pilot | run | lora"""
import os as _os
_HERE = _os.path.dirname(_os.path.abspath(__file__))
REPRO = _os.environ.get("PAPER18_REPRODUCE", _os.path.abspath(_os.path.join(_HERE, ".."))) + "/"
PAPERS = _os.environ.get("PAPERS", _os.path.abspath(_os.path.join(REPRO, "..", ".."))) + "/"
RES = _HERE + "/results/"
CACHE = _HERE + "/cache/"
_os.makedirs(CACHE, exist_ok=True)
import os, sys, json, math, time, glob, numpy as np, torch
torch.set_num_threads(int(os.environ.get("NT","2")))
ROOT=PAPERS; C=CACHE+""; OUT=RES+""
T=128; NTR,NDV,NEV,NWK=240,24,48,24; MODEL="Qwen/Qwen2.5-0.5B"
def save(p,o): json.dump(o,open(p+".t","w"),indent=1); os.replace(p+".t",p)
def corpora():
    rd=lambda f: open(ROOT+f,encoding="utf8").read()
    sec=sorted(glob.glob(ROOT+"17-precision-budgeted-polynomial-iterations/paper/sections/*.tex"))
    return dict(train=[ "00-homeostasis-without-backprop/paper/paper.tex"]+[s[len(ROOT):] for s in sec]+["20-kv-budget-dual-diagnosis/paper.tex"],
                dev=["18-inference-piggyback-learning/paper.md"], eval=["19-halo-softmax-gradient/paper.tex"]),rd
def windows(ids,n,seed):
    m=(len(ids)-1)//(T+1); assert m>=n,(m,n); pk=np.sort(np.random.default_rng(seed).choice(m,n,replace=False))
    return np.stack([ids[i*(T+1):(i+1)*(T+1)] for i in pk])
def extract():
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from huggingface_hub import hf_hub_download
    import pyarrow.parquet as pq
    tok=AutoTokenizer.from_pretrained(MODEL); model=AutoModelForCausalLM.from_pretrained(MODEL,dtype=torch.float32).eval()
    fs,rd=corpora(); enc=lambda t: np.array(tok(t)["input_ids"],dtype=np.int64)
    wk=lambda sp:"".join(pq.read_table(hf_hub_download("Salesforce/wikitext","wikitext-2-raw-v1/%s-00000-of-00001.parquet"%sp,repo_type="dataset")).column("text").to_pylist())
    sets={k:windows(enc("\n".join(rd(f) for f in v)),n,s) for (k,v),n,s in zip(fs.items(),(NTR,NDV,NEV),(808,809,810))}
    sets["wiki"]=windows(enc(wk("test")),NWK,811); sets["pca"]=windows(enc(wk("validation")),24,812)
    W=model.lm_head.weight.detach().float().contiguous(); torch.save(W,C+"W.pt")
    for k,ids in sets.items():
        H=[]
        with torch.no_grad():
            for i in range(0,len(ids),4): H.append(model.model(input_ids=torch.from_numpy(ids[i:i+4,:T])).last_hidden_state)
        torch.save(dict(h=torch.cat(H).float(),y=torch.from_numpy(ids[:,1:].copy()),ids=torch.from_numpy(ids)),C+k+".pt"); print(k,ids.shape,flush=True)
    save(OUT+"e7_meta.json",dict(files=fs,T=T,n=[NTR,NDV,NEV,NWK],V=W.shape[0],d=W.shape[1],model=MODEL,torch=torch.__version__))
class Adam:
    def __init__(s,p,lr): s.p,s.lr,s.t=p,lr,0; s.m=[torch.zeros_like(x) for x in p]; s.v=[torch.zeros_like(x) for x in p]
    def step(s,g):
        s.t+=1
        for p,m,v,x in zip(s.p,s.m,s.v,g):
            if x is None: continue
            m.mul_(.9).add_(x,alpha=.1); v.mul_(.999).addcmul_(x,x,value=.001)
            p.sub_(s.lr*(m/(1-.9**s.t))/((v/(1-.999**s.t)).sqrt()+1e-8))
def load():
    W=torch.load(C+"W.pt"); D={k:torch.load(C+k+".pt") for k in("train","dev","eval","wiki","pca")}
    X=D["pca"]["h"].reshape(-1,W.shape[1]).double(); X=X-X.mean(0); ev,U=torch.linalg.eigh(X.T@X/len(X))
    return W,D,U[:,torch.argsort(ev,descending=True)[:64]].float().contiguous()
def ce(S,W,A,B): # per-window CE
    out=[]
    for h,y in zip(S["h"],S["y"]): out.append(torch.nn.functional.cross_entropy((h+(h@A)@B)@W.T,y).item())
    return out
def rows(gen,d,m): Q,_=torch.linalg.qr(torch.randn(d,m,generator=gen)); return Q.T*math.sqrt(d/m)
def grad(arm,h,y,W,A,B,gen,k=32):
    d,r=A.shape; u=h@A; z=(h+u@B)@W.T; G=torch.softmax(z,1); G[torch.arange(len(y)),y]-=1; G/=len(y)
    if arm=="exact": E=G@W; return h.T@(E@B.T),u.T@E
    if arm=="halfB": return h.T@(G@(B@W.T).T),None
    if arm=="readout":
        S=rows(gen,d,2*k-r); Cc=G@(torch.cat([B,S])@W.T).T; return h.T@Cc[:,:r],(u.T@Cc[:,r:])@S
    rad=lambda *s: torch.randint(0,2,s,generator=gen).float()*2-1
    w,s,s2,v=rad(k,d),rad(k,r),rad(k,r),rad(k,d); Cc=G@(torch.cat([s@B,v])@W.T).T
    D=((h@w.T)*Cc[:,:k]).sum(0)+((u@s2.T)*Cc[:,k:]).sum(0)
    return (w.T*D)@s/k,(s2.T*D)@v/k
def run(arm,lr,seed,W,D,Q,steps=NTR,evs=("eval","wiki"),every=240,cosn=12):
    d=W.shape[1]; gen=torch.Generator().manual_seed(seed); r=8
    if arm=="halfB": A=torch.zeros(d,64); B=Q.T.clone(); P=[A]
    else: A=torch.randn(d,r,generator=gen)/math.sqrt(d); B=torch.zeros(r,d); P=[A,B]
    opt=Adam(P,lr); order=np.random.default_rng(1000+seed).permutation(NTR); tr,cs,online,tg=[],[],[],0.
    for t in range(steps):
        h,y=D["train"]["h"][order[t]],D["train"]["y"][order[t]]; t0=time.time(); g=grad(arm,h,y,W,A,B,gen); tg+=time.time()-t0
        if arm in("readout","jvp") and t%(steps//cosn)==5:
            e=grad("exact",h,y,W,A,B,gen); f=lambda x:torch.cat([x[0].flatten(),x[1].flatten()]); a,b=f(g),f(e)
            cs.append([float(a@b/(a.norm()*b.norm())),float((g[1]*e[1]).sum()/(g[1].norm()*e[1].norm()+1e-30)),float(e[1].norm()**2/b.norm()**2)])
        opt.step(g if g[1] is not None else [g[0]])
        if (t+1)%every==0 or t+1==steps: tr.append(dict(step=t+1,**{k:float(np.mean(ce(D[k],W,A,B))) for k in evs}))
    return dict(arm=arm,lr=lr,seed=seed,trace=tr,cos=cs,grad_s=tg/steps,final={k:ce(D[k],W,A,B) for k in evs})
if __name__=="__main__":
    st=sys.argv[1]
    if st=="extract": extract(); sys.exit()
    torch.set_grad_enabled(False); W,D,Q=load(); f=OUT+"e7_fresh.json"; R=json.load(open(f)) if os.path.exists(f) else {}
    if "frozen" not in R:
        Z=torch.zeros(W.shape[1],1); R["frozen"]={k:ce(D[k],W,Z,Z.T) for k in("dev","eval","wiki")}; save(f,R)
    print({k:np.mean(v) for k,v in R["frozen"].items()},flush=True)
    ARMS=("exact","readout","jvp","halfB")
    R.setdefault("pilot",{})
    for a in ARMS:
        for lr in(1e-4,3e-4,1e-3,3e-3):
            key="%s_%g"%(a,lr)
            if key in R["pilot"]: continue
            R["pilot"][key]=run(a,lr,100,W,D,Q,steps=120,evs=("dev",),every=120)["trace"][-1]["dev"]; save(f,R); print(key,R["pilot"][key],flush=True)
    LR={a:float(min((k for k in R["pilot"] if k.startswith(a+"_")),key=lambda k:R["pilot"][k]).split("_")[1]) for a in ARMS}; R["lr"]=LR; print(LR,flush=True)
    R.setdefault("runs",{})
    for s in range(5):
        for a in ("exact","readout","jvp"):   # halfB was piloted on the development set only
            key="%s_s%d"%(a,s)
            if key in R["runs"]: continue
            o=run(a,LR[a],s,W,D,Q); R["runs"][key]=o; save(f,R); print(key,o["trace"][-1],"cos",np.mean([c[0] for c in o["cos"]]) if o["cos"] else "", "%.2fs/grad"%o["grad_s"],flush=True)
