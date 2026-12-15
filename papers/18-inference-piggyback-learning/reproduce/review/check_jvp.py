import sys, os, time
REPRO = os.path.abspath(sys.argv[1]); sys.path.insert(0, REPRO); sys.path.insert(0, os.getcwd())
import numpy as np, pb_core as P, piggyback as PG, jvp_ghost as JG
from prep_models import build_cached
for dm, task in [("llm","L5"), ("speech","S4"), ("diffusion","tight")]:
    pb = build_cached(dm)
    rng = np.random.default_rng(0)
    A, B = P.init_socket(rng, pb.d, 8); B = rng.normal(0, 0.05, B.shape)  # nonzero socket
    W = pb.head_matrix(); errs=[]; errs2=[]
    for i in range(20):
        x, y, _ = next(P.stream(dm, task, 9000+i))
        dA, dB, _ = P.exact_grad(pb, x, y, A, B)
        h = pb.prefix(x); u = h@A; G = JG.dloss_dlogits(pb, pb.tail(h+u@B), y)
        for (w,s,s2,v) in PG.probe_set(rng, pb.d, 8, 4):
            ZA=np.outer(w,s); ZB=np.outer(s2,v)
            Dt=float(np.sum(dA*ZA)+np.sum(dB*ZB))
            Dj=float(np.sum((h@w)*(G@(s@(B@W))))+np.sum((u@s2)*(G@(v@W))))
            e=1e-2
            Lp=P.loss_of(pb,pb.tail(P.adapt(h,A+e*ZA,B+e*ZB)),y); Lm=P.loss_of(pb,pb.tail(P.adapt(h,A-e*ZA,B-e*ZB)),y)
            errs.append(abs(Dj-Dt)/(abs(Dt)+1e-12)); errs2.append(abs((Lp-Lm)/(2*e)-Dt)/(abs(Dt)+1e-12))
    print(dm, "JVP vs exact: median rel err %.2e max %.2e | FD2 eps=1e-2 median %.2e" % (np.median(errs), np.max(errs), np.median(errs2)))
