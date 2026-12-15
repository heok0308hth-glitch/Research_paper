"""Head-stage estimators on a vendor BLAS: tile-blocked GEMM and vectorised exp (torch/MKL,
one thread).  Same single stream over W, tile of 1,024 columns, fp32.  Answers the objection that the
scalar libm expf of fused_bench.c, not the estimator, sets the cost of the two-point ghost."""
import torch, time, json, sys, math, numpy as np
torch.set_num_threads(1); torch.manual_seed(0); torch.set_grad_enabled(False)
NB=1024
def lse_state(T): return torch.full((T,1),-math.inf), torch.zeros(T,1)
def upd(m,s,z):
    nm=torch.maximum(m,z.amax(1,keepdim=True)); c=torch.exp(m-nm); e=torch.exp_(z-nm); s.mul_(c).add_(e.sum(1,keepdim=True)); return nm,c,e
def inference(H,W,y,**k):
    m,s=lse_state(len(H))
    for c in range(0,W.shape[0],NB): m,_,_=upd(m,s,H@W[c:c+NB].T)
    return m+s.log()
def fd(H,W,y,sigv,a,b,eps=1e-2,**_):
    T,k=a.shape; m,s=lse_state(T); mp=torch.full((2,k,T,1),-math.inf); sp=torch.zeros(2,k,T,1)
    for c in range(0,W.shape[0],NB):
        Wc=W[c:c+NB].T; z=H@Wc; R=sigv@Wc; m,_,_=upd(m,s,z)
        for j in range(k):
            D=eps*(a[:,j:j+1]*R[j]+b[:,j:j+1]*R[k+j])
            for i,sg in enumerate((1.,-1.)): mp[i,j],_,_=upd(mp[i,j],sp[i,j],z+sg*D)
    return m+s.log()
def jvp(H,W,y,sigv,**_):                       # scalar and matrix read-out share this pass
    T=len(H); m,s=lse_state(T); C=torch.zeros(T,len(sigv))
    for c in range(0,W.shape[0],NB):
        Wc=W[c:c+NB].T; z=H@Wc; R=sigv@Wc; m,r,e=upd(m,s,z); C.mul_(r).addmm_(e,R.T)
    return m+s.log()
def exact(H,W,y,**_):
    T,d=H.shape; m,s=lse_state(T); G=torch.zeros(T,d)
    for c in range(0,W.shape[0],NB):
        w=W[c:c+NB]; z=H@w.T; m,r,e=upd(m,s,z); G.mul_(r).addmm_(e,w)
    return m+s.log()
out=[]
for V,T,k in [(32000,64,32),(32000,128,32),(32000,256,32),(151936,64,32),(151936,128,32),(151936,256,32)]:
    d=896; W=.02*torch.randn(V,d); H=torch.randn(T,d); y=torch.randint(0,V,(T,)); kw=dict(sigv=.05*torch.randn(2*k,d),a=torch.randn(T,k),b=torch.randn(T,k))
    tm={f.__name__:[] for f in (inference,fd,jvp,exact)}
    for rep in range(6):
        for f in (inference,fd,jvp,exact):
            t=time.perf_counter(); f(H,W,y,**kw); dt=1e3*(time.perf_counter()-t)
            if rep: tm[f.__name__].append(dt)
    med={n:float(np.median(v)) for n,v in tm.items()}; r={n:med[n]/med["inference"] for n in med}
    pred=dict(jvp=1+2*k*(1/T+1/d),exact=2.0)
    out.append(dict(d=d,V=V,T=T,k=k,med_ms=med,ratio=r,flop_ratio=pred)); print(V,T,{n:round(v,1) for n,v in med.items()},{n:round(v,2) for n,v in r.items()},pred,flush=True)
json.dump(dict(torch=torch.__version__,threads=1,tile=NB,rows=out),open(sys.argv[1],"w"),indent=1)
