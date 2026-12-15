"""Location-tied checks for what v8 adds or changes.  Every expected string is recomputed here from the raw
JSON (or from a formula) and searched for next to an anchor phrase of the PDF text.  There is no 'value space':
a number that is not listed here is reported as NOT CHECKED, not as verified.
usage: python verify_v8.py <pdf> [results dir] [repro dir]"""
import sys,json,re,math,os,numpy as np
pdf=sys.argv[1]; O=sys.argv[2] if len(sys.argv)>2 else os.path.join(os.path.dirname(os.path.abspath(__file__)),"results"); RP=sys.argv[3] if len(sys.argv)>3 else os.path.join(os.path.dirname(os.path.abspath(__file__)),"..")
import pymupdf
raw=" ".join(p.get_text() for p in pymupdf.open(pdf)); raw=re.sub(r"(?m)^\d{1,4}$","",raw)
N=lambda s: re.sub(r"[\s  ]+","",s.replace("−","-").replace("–","-").replace("×","x").replace("ﬁ","fi").replace("ﬀ","ff").replace("ﬂ","fl"))
T=N(raw); J=lambda f: json.load(open(os.path.join(O,f))); ok=bad=0
def chk(name,anchor,vals,win=700):
    global ok,bad
    a=N(anchor); ps=[m.start() for m in re.finditer(re.escape(a),T)]; best=None
    for p in ps:
        miss=[v for v in vals if N(v) not in T[p:p+len(a)+win]]
        if best is None or len(miss)<len(best): best=miss
    if best==[]: ok+=1
    else: bad+=1; print("FAIL",name,"anchor missing" if best is None else best)
f=lambda x,n=3:("%."+str(n)+"f")%x; m=np.mean; s=lambda v: np.std(v,ddof=1); pm=lambda v,n=3: f(m(v),n)+"±"+f(s(v),n)
toy={d:J("toys_%s_readout_orth_lr%s.json"%(d,l))["runs"] for d,l in(("llm","0.01"),("diffusion","0.003"),("speech","0.003"))}
chk("T4 read-out","Read-out, 2𝑘 = 64 rows",[pm([r["score"] for r in toy[d]]) for d in toy],200); chk("T5 read-out","Read-out, 2𝑘 = 64 rows",[pm([r["ood"] for r in toy[d]]) for d in toy],200)
q=J("equiv.json"); chk("read-out vs jvp","above the scalar forward-mode ghost",["+"+f(q["llm"]["readout_orth-jvp"]["ci90"][0],4),"+"+f(q["llm"]["readout_orth-jvp"]["ci90"][1],4)])
chk("toy means rademacher","A Rademacher sketch in place",[f(q[d]["readout_rad"]["mean"]) for d in("llm","diffusion","speech")])
e=J("energy.json"); w=e["table6_MiB"]
for a,k in(("LLM (494M)","llm_struct_fused_k32"),("Diffusion (300M)","diffusion_struct_fused_k32"),("Speech (8M)","speech_struct_fused_k32")): chk("T ws "+a,a,[f(w[k],2)+"MiB"],260)
chk("ws total","the pass holds",[f(e["ws_total_MiB"],1)+"MiB"],60); chk("state bytes","24𝑃 bytes: ",[f(e["persist_rw_bytes"]["llm"]/1e6,2)+"MB",f(e["persist_rw_bytes"]["7b_r16"]/1e6,2)+"MB"],200)
for V in("32000","151936"): chk("head MB "+V,"(64, "+("32,000" if V=="32000" else "151,936")+")",[f(e["W_MB"][V],1)],60)
K=lambda k: [x/1e3 for x in e["dT_mK"][k]]
chk("dT measured","is 0.30",[f(min(K("jvp_serving_30s")),2)+"-"+f(max(K("jvp_serving_30s")),2)+"K",f(min(K("fd_serving_30s")),2)+"-"+f(max(K("fd_serving_30s")),2)+"K"],80)
r=e["jvp_over_fd"]; chk("time/energy ratio","A forward-mode step takes",["%d-%d%%"%(math.floor(100*min(r["time"])),math.ceil(100*max(r["time"]))),"%d-%d%%"%(math.floor(100*min(r["energy_gross"])),round(100*max(r["energy_net"])))],160)
pj=e["inf"]["pJ_per_flop"]+e["jvp"]["pJ_per_flop"]; chk("pJ/FLOP","The phone CPU of Section 5.7 spends",["%.0f-%.0f"%(min(pj),max(pj))],40)
chk("energy factor","The measured energy is",["%.0f-%.0f"%(min(pj)/e["model_pJ_eff"],max(pj)/e["model_pJ_eff"])],20); print("   energy factor recomputed: %.0f-%.0f"%(min(pj)/e["model_pJ_eff"],max(pj)/e["model_pJ_eff"]))
B=J("est_libm.json")["rows"]; C=J("tiled.json")["rows"]; lab=lambda T_,V:"(%d, %s)"%(T_,"{:,}".format(V))
for b in B:
    c=[x for x in C if x["T"]==b["T"] and x["V"]==b["V"]]; chk("T kernels "+lab(b["T"],b["V"]),lab(b["T"],b["V"]),[f(x/b["med_ms"][0],2) for x in b["med_ms"][1:]]+[f(c[0]["ratio"][n],2) for n in("fd","jvp","exact")],90)
for c in C: chk("T tiled "+lab(c["T"],c["V"]),lab(c["T"],c["V"]),[f(c["ratio"][n],2) for n in("fd","jvp","exact")]+[f(c["flop_ratio"]["jvp"],2)],110)
p=J("e11_prop5.json"); chk("MC cosine","𝛽 = 0.64 the cosine is",[f(p[2]["readout"]["cos"],2),f(p[2]["jvp"]["cos"],3)],60)
chk("T*","which is",["69 tokens"],20) if round(2*32*896/(896-64))==69 else chk("T*","impossible",["x"])
g=J("e8_gpt2.json"); F=g["frozen"]; S=lambda a,k: [x for x in g["runs"] if x["proto"]=="files" and x["arm"]==a and x["k"]==k]
for a,k,l in(("jvp",32,"𝑘 = 32 (64 rows)"),("jvp",64,"𝑘 = 64 (128 rows)"),("readout",32,"random frame (8 + 56 rows)"),("exact",32,"(64 rows) = exact")):
    x=S(a,k); chk("T gpt2 "+a+str(k),l,[pm([y["files_ev"][0] for y in x]),pm([y["files_ev"][1] for y in x]),pm([y["base"][0] for y in x])],120)
chk("gpt2 frozen","No-Adapt (frozen model)",[f(F["files_ev"][0]),f(F["files_ev"][1]),f(F["base"][0])],60)
o=J("e9_ort.json")["rows"]; chk("ORT","With fp32 activations the read-out returns",[f(o[0]["cosB"]),f(100*o[1]["relA"],1)+"%",f(o[0]["cos_fp32W"],4)]+(["%.0fms"%o[0]["ms"][k] for k in o[0]["ms"]] if "ms" in o[0] else []),1300)
if os.path.exists(os.path.join(O,"e10_lora.json")):
    h=J("e7_fresh.json"); L=J("e10_lora.json"); Fz=h["frozen"]
    for a,l in(("exact","Exact gradient (needs"),("readout","Read-out, 8 + 56 rows"),("jvp","Scalar forward mode, 64 rows")):
        x=[v for k,v in h["runs"].items() if k.startswith(a+"_s")]; chk("T fresh "+a,l,[pm([m(v["final"]["eval"]) for v in x]),pm([m(v["final"]["wiki"]) for v in x])],140)
    chk("T fresh lora","LoRA",[pm([m(v["final"]["eval"]) for v in L["runs"].values()]),pm([m(v["final"]["wiki"]) for v in L["runs"].values()])],200); chk("T fresh frozen","Frozen model",[f(m(Fz["eval"])),f(m(Fz["wiki"]))],60)
print("v8 location-tied checks: %d passed, %d failed"%(ok,bad)); sys.exit(bad>0)
