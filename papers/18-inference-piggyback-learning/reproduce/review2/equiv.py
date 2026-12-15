"""Equivalence (TOST) and paired tests over the seven seeds."""
import os as _os
_HERE = _os.path.dirname(_os.path.abspath(__file__))
REPRO = _os.environ.get("PAPER18_REPRODUCE", _os.path.abspath(_os.path.join(_HERE, ".."))) + "/"
PAPERS = _os.environ.get("PAPERS", _os.path.abspath(_os.path.join(REPRO, "..", ".."))) + "/"
RES = _HERE + "/results/"
CACHE = _HERE + "/cache/"
_os.makedirs(CACHE, exist_ok=True)
import json,glob,numpy as np
from scipy import stats
R=REPRO+'review/results/'
L={'llm':.01,'speech':.003,'diffusion':.003}; out={}
g=lambda p,k='score':np.array([r[k] for r in json.load(open(p))["runs"]])
for dm,lr in L.items():
    S={m:g(R+"toys_%s_%s_lr%g.json"%(dm,m,lr)) for m in("jvp","jvp64","pig2s","pig2d","pig1s","sbp") if __import__('os').path.exists(R+"toys_%s_%s_lr%g.json"%(dm,m,lr))}
    if dm=="llm":
        d=json.load(open(R+'../../results_summary.json')); 
    for m in("readout_orth","readout_rad"): S[m]=g(RES+"toys_%s_%s_lr%g.json"%(dm,m,lr)); 
    out[dm]={m:dict(mean=v.mean(),sd=v.std(ddof=1),seeds=v.tolist()) for m,v in S.items()}
    for a,b in(("jvp","pig2s"),("readout_orth","jvp"),("readout_orth","sbp"),("readout_orth","readout_rad")):
        if a in S and b in S:
            x=S[a]-S[b]; se=x.std(ddof=1)/7**.5; h=stats.t.ppf(.95,6)*se
            out[dm][a+"-"+b]=dict(diff=x.mean(),ci90=[x.mean()-h,x.mean()+h],p=stats.ttest_1samp(x,0).pvalue)
    for m in("readout_orth","jvp"): 
        p=RES+"toys_%s_%s_lr%g.json"%(dm,m,lr) if "read" in m else R+"toys_%s_%s_lr%g.json"%(dm,m,lr); o=g(p,"ood"); out[dm][m]["ood"]=[o.mean(),o.std(ddof=1)]
    print(dm); [print("  ",k,v if "-" in k else (round(v["mean"],4),round(v["sd"],4),v.get("ood"))) for k,v in out[dm].items()]
json.dump(out,open(RES+"equiv.json","w"),indent=1)
