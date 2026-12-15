import os as _os
_HERE = _os.path.dirname(_os.path.abspath(__file__))
REPRO = _os.environ.get("PAPER18_REPRODUCE", _os.path.abspath(_os.path.join(_HERE, ".."))) + "/"
PAPERS = _os.environ.get("PAPERS", _os.path.abspath(_os.path.join(REPRO, "..", ".."))) + "/"
RES = _HERE + "/results/"
CACHE = _HERE + "/cache/"
_os.makedirs(CACHE, exist_ok=True)
import sys; sys.path[:0]=[REPRO,REPRO+'review',_HERE]
import numpy as np, pb_core as P, piggyback as PG, jvp_ghost as JG, sketch_ghost as SG
from prep_models import build_cached
def cos(a,b): return float(a@b/np.linalg.norm(a)/np.linalg.norm(b))
for dm,task in [("llm","L5"),("speech","S4"),("diffusion","tight")]:
    pb=build_cached(dm); rng=np.random.default_rng(0)
    A,B=P.init_socket(rng,pb.d,8); B=rng.normal(0,.05,B.shape)
    out={k:[] for k in ["jvp","jvpB","rad","orth","eA","full","bias"]}
    for i in range(60):
        x,y,_=next(P.stream(dm,task,9000+i)); gA,gB,_=P.exact_grad(pb,x,y,A,B); g=np.r_[gA.ravel(),gB.ravel()]
        a,b,_=JG.ghost_step_jvp(pb,x,y,A,B,0,rng,k=32); out["jvp"].append(cos(np.r_[a.ravel(),b.ravel()],g))
        for kd in ["rad","orth"]:
            a,b,_=SG.ghost_step_readout(pb,x,y,A,B,rng,32,kd); out[kd].append(cos(np.r_[a.ravel(),b.ravel()],g))
        out["eA"].append(np.abs(a-gA).max()/np.abs(gA).max())
        a,b,_=SG.ghost_step_readout(pb,x,y,A,B,rng,(pb.d+8)//2,"orth"); out["full"].append(np.abs(b-gB).max()/np.abs(gB).max())
    print(dm,pb.d,{k:round(np.mean(v),4) if k in("jvp","rad","orth") else (np.max(v) if v else None) for k,v in out.items()})
