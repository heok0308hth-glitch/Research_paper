"""Table 4/5 protocol (2,000 requests, seeds 0-6, same learning rates and streams) for the matrix read-out."""
import os as _os
_HERE = _os.path.dirname(_os.path.abspath(__file__))
REPRO = _os.environ.get("PAPER18_REPRODUCE", _os.path.abspath(_os.path.join(_HERE, ".."))) + "/"
PAPERS = _os.environ.get("PAPERS", _os.path.abspath(_os.path.join(REPRO, "..", ".."))) + "/"
RES = _HERE + "/results/"
CACHE = _HERE + "/cache/"
_os.makedirs(CACHE, exist_ok=True)
import sys,json,time,os
sys.path[:0]=[REPRO,REPRO+'review',_HERE]
import numpy as np, pb_core as P, piggyback as PG, sketch_ghost as SG
from prep_models import build_cached
DOM={"llm":("L5","L6",.01),"diffusion":("tight","tworing",.003),"speech":("S4","S7",.003)}
KIND={"readout_orth":"orth","readout_rad":"rad"}
cur={}
PG.ghost_step_struct=lambda pb,x,y,A,B,eps,rng,mode="two",k=1,geom="rad": SG.ghost_step_readout(pb,x,y,A,B,rng,k,cur["kind"])
for dm,(tg,ood,lr) in DOM.items():
    pb=build_cached(dm,tap="late")
    for name,kd in KIND.items():
        cur["kind"]=kd; runs=[]
        for s in range(7):
            t=time.time(); o=PG.run_stream(pb,tg,2000,"pig2",r=8,eps=1e-2,lr=lr,seed=s,eval_every=200,n_eval=192,final_n=512,task_ood=ood,k=32,gh="struct")
            runs.append(dict(seed=s,score=o["final_score"],ood=o.get("final_ood"),curve=[(e["step"],e["score"]) for e in o["hist"]],wall=time.time()-t))
        json.dump(dict(runs=runs,meta=dict(domain=dm,method=name,lr=lr,steps=2000,k=32)),open(RES+"toys_%s_%s_lr%g.json"%(dm,name,lr),"w"),indent=1)
        print(dm,name,np.mean([r["score"] for r in runs]).round(4),np.std([r["score"] for r in runs],ddof=1).round(4),"ood",np.mean([r["ood"] for r in runs]).round(4),flush=True)
