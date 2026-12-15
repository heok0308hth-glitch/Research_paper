"""E8. distilgpt2 (Section 5.9) with the held-out set taken from files the stream does not contain.
The published run (exp12_real_gpt2.py) takes 300 train + 30 held-out windows from the START of a concatenation
whose first file, argparse.py, is 52,259 GPT-2 tokens long; both sets end at token 7,952, so it is one file.
protocols  within : the published one (argparse only, held-out = the next 30 windows)
           files  : 60 consecutive windows from each of the five modules, shuffled per seed;
                    held-out = 60 windows from zipfile, logging, pickle (disjoint files)
Tap, socket, Adam, window and scoring as in exp12 (Q: 64 principal directions of the base domain, r=8, P=1024)."""
import os as _os
_HERE = _os.path.dirname(_os.path.abspath(__file__))
REPRO = _os.environ.get("PAPER18_REPRODUCE", _os.path.abspath(_os.path.join(_HERE, ".."))) + "/"
PAPERS = _os.environ.get("PAPERS", _os.path.abspath(_os.path.join(REPRO, "..", ".."))) + "/"
RES = _HERE + "/results/"
CACHE = _HERE + "/cache/"
_os.makedirs(CACHE, exist_ok=True)
import os,sys,json,math,numpy as np,torch,sysconfig,urllib.request
torch.set_num_threads(1); torch.set_grad_enabled(False)
from transformers import AutoTokenizer, AutoModelForCausalLM
OUT=RES+"e8_gpt2.json"; T,P0,ST=32,8,24; C=CACHE+"gpt2.pt"
CP="https://raw.githubusercontent.com/python/cpython/main/Lib/"
def get(u):
    p=CACHE+""+u.replace("/","_").replace(":","")
    if not os.path.exists(p): open(p,"wb").write(urllib.request.urlopen(u).read())
    return open(p,encoding="utf8").read()
def prep():
    tok=AutoTokenizer.from_pretrained("distilbert/distilgpt2"); m=AutoModelForCausalLM.from_pretrained("distilbert/distilgpt2",dtype=torch.float32).eval()
    enc=lambda s:tok(s)["input_ids"]; W=m.lm_head.weight.detach().clone()
    win=lambda ids,n,off=0:[ids[off+i*ST:off+i*ST+T] for i in range(n)]
    mods={f:enc(get(CP+f)) for f in("argparse.py","difflib.py","json/encoder.py","random.py","textwrap.py")}
    ev={f:enc(get(CP+f)) for f in("zipfile/__init__.py","logging/__init__.py","pickle.py")}
    b=enc(get("https://www.gutenberg.org/files/1342/1342-0.txt")[:400000]); a=mods["argparse.py"]
    S=dict(within_tr=win(a,300),within_ev=win(a,30,7200),files_tr=sum([win(v,60) for v in mods.values()],[]),
           files_ev=sum([win(v,20,2400) for v in ev.values()],[]),base=win(b,24,60000),pca=win(b,12,0))
    D={"W":W,"tokens":{k:len(v) for k,v in {**mods,**ev}.items()}}
    for k,w in S.items():
        x=torch.tensor(w); h=torch.cat([m.transformer(input_ids=x[i:i+32]).last_hidden_state for i in range(0,len(x),32)])
        D[k]=(h[:,P0:T-1].clone(),x[:,P0+1:].clone())
    X=torch.cat([D["base"][0],D["pca"][0]]).reshape(-1,768).double(); X=X-X.mean(0); ev_,U=torch.linalg.eigh(X.T@X/len(X))
    D["Q"]=U[:,torch.argsort(ev_,descending=True)[:64]].float().contiguous(); torch.save(D,C)
if not os.path.exists(C): prep()
D=torch.load(C); W,Q=D["W"],D["Q"]; M=Q.T@W.T
def ev(S,A,B):
    h,y=D[S]; h=h.reshape(-1,768); y=y.reshape(-1); h=h+((h@Q)@A@B)@Q.T; c=a=0.
    for i in range(0,len(y),128):
        z=h[i:i+128]@W.T; c+=float(torch.nn.functional.cross_entropy(z,y[i:i+128],reduction='sum')); a+=float((z.argmax(1)==y[i:i+128]).sum())
    return c/len(y),a/len(y)
def run(proto,arm,lr,seed,k=32,n=300,dev=None):
    g=torch.Generator().manual_seed(seed); A=torch.randn(64,8,generator=g)/8; B=torch.zeros(8,64); ms=[torch.zeros_like(A),torch.zeros_like(B)]; vs=[torch.zeros_like(A),torch.zeros_like(B)]
    H,Y=D[proto+"_tr"]; o=np.arange(300) if proto=="within" else np.random.default_rng(1000+seed).permutation(300); cs=[]
    for t in range(n):
        h,y=H[o[t]],Y[o[t]]; p=h@Q; u=p@A; G=torch.softmax(h@W.T+(u@B)@M,1); G[torch.arange(len(y)),y]-=1; G/=len(y)
        F=G@M.T; eA,eB=p.T@(F@B.T),u.T@F                      # exact; uses only the 64 serving-direction rows M
        if arm=="exact": gs=[eA,eB]
        elif arm=="readout":                                  # explicit Prop. 5 path: rows [B;S]M, m=64-8=56
            q,_=torch.linalg.qr(torch.randn(64,2*k-8 if 2*k-8<64 else 64,generator=g)); S=q.T*math.sqrt(64/q.shape[1]); Cc=G@(torch.cat([B,S])@M).T; gs=[p.T@Cc[:,:8],(u.T@Cc[:,8:])@S]
        else:
            rad=lambda *s:torch.randint(0,2,s,generator=g).float()*2-1
            w,s,s2,v=rad(k,64),rad(k,8),rad(k,8),rad(k,64); Cc=G@(torch.cat([s@B,v])@M).T; d=((p@w.T)*Cc[:,:k]).sum(0)+((u@s2.T)*Cc[:,k:]).sum(0); gs=[(w.T*d)@s/k,(s2.T*d)@v/k]
        if t%10==5 and arm!="exact": a=torch.cat([x.flatten() for x in gs]); b=torch.cat([eA.flatten(),eB.flatten()]); cs.append(float(a@b/(a.norm()*b.norm())))
        for i,(P,x) in enumerate(zip((A,B),gs)):
            ms[i].mul_(.9).add_(x,alpha=.1); vs[i].mul_(.999).addcmul_(x,x,value=.001); P.sub_(lr*(ms[i]/(1-.9**(t+1)))/((vs[i]/(1-.999**(t+1))).sqrt()+1e-8))
    r=dict(proto=proto,arm=arm,k=k,lr=lr,seed=seed,cos=float(np.mean(cs)) if cs else 1.0)
    for S in([proto+"_ev","base"]+(["files_ev"] if proto=="within" else [])): r[S]=ev(S,A,B)
    return r
Z=(torch.zeros(64,8),torch.zeros(8,64)); R=dict(tokens=D["tokens"],frozen={S:ev(S,*Z) for S in("within_ev","files_ev","base")},runs=[]); print(R["frozen"],flush=True)
for proto in("within","files"):
    for arm,k in(("exact",32),("readout",32),("jvp",32),("jvp",64)):
        for s in range(7):
            R["runs"].append(run(proto,arm,3e-3,s,k))
        q=R["runs"][-7:]; f=lambda S,i:(round(np.mean([x[S][i] for x in q]),4),round(np.std([x[S][i] for x in q],ddof=1),4))
        print(proto,arm,k,"ev",f(proto+"_ev",0),f(proto+"_ev",1),"base",f("base",0),"files_ev",f("files_ev",0),"cos",round(np.mean([x["cos"] for x in q]),3),flush=True)
        json.dump(R,open(OUT,"w"),indent=1)
