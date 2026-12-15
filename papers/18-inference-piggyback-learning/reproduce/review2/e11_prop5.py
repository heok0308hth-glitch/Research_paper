"""Monte Carlo check of Proposition 5: second moments, cosine, and the conditional-expectation ordering."""
import os as _os
_HERE = _os.path.dirname(_os.path.abspath(__file__))
REPRO = _os.environ.get("PAPER18_REPRODUCE", _os.path.abspath(_os.path.join(_HERE, ".."))) + "/"
PAPERS = _os.environ.get("PAPERS", _os.path.abspath(_os.path.join(REPRO, "..", ".."))) + "/"
RES = _HERE + "/results/"
CACHE = _HERE + "/cache/"
_os.makedirs(CACHE, exist_ok=True)
import numpy as np, json, math
rng=np.random.default_rng(0); out=[]
for d,r,k,rank in((64,8,32,8),(64,8,32,1),(896,8,32,8),(896,8,32,1)):
    f=lambda a,b: rng.normal(size=(a,rank))@rng.normal(size=(rank,b)); GA,GB=f(d,r),f(r,d); GA*=.6/np.linalg.norm(GA); GB*=.8/np.linalg.norm(GB)
    m=2*k-r; N=400 if d>100 else 3000; g=np.r_[GA.ravel(),GB.ravel()]; S={n:[[],[]] for n in("jvp","same_products","readout")}
    rad=lambda *s: rng.choice([-1.,1.],s)
    for _ in range(N):
        w,s,s2,v=rad(k,d),rad(k,r),rad(k,r),rad(k,d); D=np.einsum('jd,dr,jr->j',w,GA,s)+np.einsum('jr,rd,jd->j',s2,GB,v)
        e={"jvp":((w.T*D)@s/k,(s2.T*D)@v/k),"same_products":(GA@s.T@s/k,GB@v.T@v/k)}
        Q,_=np.linalg.qr(rng.normal(size=(d,m))); e["readout"]=(GA,d/m*(GB@Q)@Q.T)
        for n,(a,b) in e.items(): x=np.r_[a.ravel(),b.ravel()]; S[n][0].append(((x-g)**2).sum()); S[n][1].append(x@g/np.linalg.norm(x))
    P=2*d*r; row=dict(d=d,r=r,k=k,rank=rank,N=N,**{n:dict(mse=float(np.mean(a)),cos=float(np.mean(b))) for n,(a,b) in S.items()},pred=dict(jvp_mse=(P-1)/k,jvp_cos=1/math.sqrt(1+(P-1)/k),readout_mse=(d/m-1)*.64,readout_cos=1/math.sqrt(1+.64*(d/m-1)),lower=math.sqrt(m/d),same_mse=(.36*(r-1)+.64*(d-1))/k))
    out.append(row); print(json.dumps(row))
json.dump(out,open(RES+"e11_prop5.json","w"),indent=1)
