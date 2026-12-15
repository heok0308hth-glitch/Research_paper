"""Cross-check of the cost model against the phone record (review/s26_real_device_3runs.json), and Table 6 units."""
import os as _os
_HERE = _os.path.dirname(_os.path.abspath(__file__))
REPRO = _os.environ.get("PAPER18_REPRODUCE", _os.path.abspath(_os.path.join(_HERE, ".."))) + "/"
PAPERS = _os.environ.get("PAPERS", _os.path.abspath(_os.path.join(REPRO, "..", ".."))) + "/"
RES = _HERE + "/results/"
CACHE = _HERE + "/cache/"
_os.makedirs(CACHE, exist_ok=True)
import json,numpy as np
from scipy.special import lambertw
R=REPRO+''
S=json.load(open(R+'review/s26_real_device_3runs.json')); C=json.load(open(R+'results_cost2.json'))
TH=dict(T=25.,R=6.,Pi=.35,PL=.18,b=np.log(3)/55)
def tss(P):
    A=TH["R"]*(P+TH["Pi"]); B=TH["R"]*TH["PL"]; return 25+A-lambertw(-B*TH["b"]*np.exp(TH["b"]*A),0).real/TH["b"]
d,V,T,k=896,32000,64,32; inf=2*T*d*V; fl=dict(inf=inf,fd=inf+4*k*d*V+8*k*T*V,jvp=inf+4*k*d*V+4*k*T*V); o={}
for K in("inf","fd","jvp"):
    n=np.array([r["j_per_step_net"][K] for r in S["runs"]]); t=np.array([r["power"][K]["loop_ms"]/r["power"][K]["steps"] for r in S["runs"]]); p=np.array([next(x for x in r["power"]["net"] if x["k"]==K)["net_mw"] for r in S["runs"]])/1e3
    o[K]=dict(net_J=n.tolist(),t_ms=t.tolist(),net_W=p.tolist(),pJ_per_flop=(1e12*n/fl[K]).tolist())
o["jvp_over_fd"]=dict(energy_gross=[r["j_per_step"]["jvp"]/r["j_per_step"]["fd"] for r in S["runs"]],energy_net=[a/b for a,b in zip(o["jvp"]["net_J"],o["fd"]["net_J"])],time=[a/b for a,b in zip(o["jvp"]["t_ms"],o["fd"]["t_ms"])],power=[a/b for a,b in zip(o["jvp"]["net_W"],o["fd"]["net_W"])])
# heat of one learning step every 30 s: (i) whole head stage (serving basis: the all-token head is extra), (ii) ghost on top of an all-token pass
o["dT_mK"]={}
for K in("fd","jvp"):
    for nm,E in(("serving",np.array(o[K]["net_J"])),("all_token",np.array(o[K]["net_J"])-np.array(o["inf"]["net_J"]))):
        for dt in(30.,120.): o["dT_mK"]["%s_%s_%ds"%(K,nm,dt)]=[1e3*(tss(e/dt)-tss(0)) for e in E]
o["W_MB"]={str(v):896*v*4/1e6 for v in(32000,151936)}; o["W_MiB"]={str(v):896*v*4/2**20 for v in(32000,151936)}
o["dram_read_mJ_at_5pJ"]=896*32000*4*8*5e-12*1e3; o["dram_read_mJ_at_20pJ"]=896*32000*4*8*20e-12*1e3
r1=S["runs"][0]["shapes"][0]["raw_ms"]; o["run1_raw"]=r1; o["freq_equiv_GHz"]=2.688*134.16/111.2
g=C["rows"]["llm"]["struct_fused_k32"]; o["model_pJ_per_flop_peak"]=(0.42*2.9**3+.35)/8e12*1e12; o["model_pJ_eff"]=g["E_piggy_mJ"]*1e-3/(g["piggy_flops_GF"]*1e9/2)*1e12
# working set, MiB, two-sided state 6kT + tile + probe vectors + head tile + probe rows + h + socket+Adam
def ws(T,d,V,k=32,r=8,nb=1024): return dict(state=24*k*T,logit_tile=4*T*nb,probe_vecs=4*k*(d+r),head_tile=2*d*nb,probe_rows=8*k*nb,h=2*T*d,socket_adam=4*3*2*d*r)
w=ws(256,896,32000); o["ws_MiB"]={a:b/2**20 for a,b in w.items()}; o["ws_total_MiB"]=sum(w.values())/2**20
per=(24*32+4*1024+2*896); fixed=sum(v for a,v in w.items() if a not in("state","logit_tile","h")); o["Tmax_LLM_8MiB"]=(8*2**20-fixed)/per
nb=256; w7=ws(128,3584,152064,nb=nb); o["ws7B_nb256_MiB"]=sum(w7.values())/2**20; per7=24*32+4*nb+2*3584; f7=sum(v for a,v in w7.items() if a not in("state","logit_tile","h")); o["Tmax_7B_nb256"]=(8*2**20-f7)/per7
o["persist_rw_bytes"]={"llm":2*4*3*2*896*8,"7b_r16":2*4*3*2*3584*16}; o["persist_pct_llm"]=100*o["persist_rw_bytes"]["llm"]/(g["infer_bytes_MB"]*1e6)
o["table6_MiB"]={}
for dm,key,cls in(("llm","struct_fused_k32",0),("diffusion","struct_fused_k32",0),("speech","struct_fused_k32",0),("vision","flat_head_k32",0),("vision","struct_cls_k32",1)):
    a=C["arch"][dm]; o["table6_MiB"][dm+"_"+key]=(C["rows"][dm][key]["sram_ws_kb"]*1e3+12*32*a["B"]*(1 if cls else a["T"]))/2**20
json.dump(o,open(RES+'energy.json','w'),indent=1); print(json.dumps(o,indent=1))
