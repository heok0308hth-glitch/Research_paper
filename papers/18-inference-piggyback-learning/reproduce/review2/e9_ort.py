"""E9. Prop. 5 through an unmodified inference runtime: the 4-bit packed head of Qwen2.5-0.5B in onnxruntime
(MatMulNBits, block 32).  The engine exposes X -> X W_q and nothing else.  One call with T + 2k rows returns the
served logits and the 2k rows R W_q; the socket gradient of the DEPLOYED (quantised) head is read out of them."""
import os as _os
_HERE = _os.path.dirname(_os.path.abspath(__file__))
REPRO = _os.environ.get("PAPER18_REPRODUCE", _os.path.abspath(_os.path.join(_HERE, ".."))) + "/"
PAPERS = _os.environ.get("PAPERS", _os.path.abspath(_os.path.join(REPRO, "..", ".."))) + "/"
RES = _HERE + "/results/"
CACHE = _HERE + "/cache/"
_os.makedirs(CACHE, exist_ok=True)
import os,sys,json,time,math,numpy as np,torch,onnx,onnxruntime as ort
from onnx import helper,TensorProto,numpy_helper
torch.set_grad_enabled(False); NT=int(os.environ.get("NT","1")); torch.set_num_threads(NT); C=CACHE+""
W=torch.load(C+"W.pt"); V,d=W.shape; H=torch.load(C+"eval.pt"); T,k,r=128,32,8
def build(bits,acc):
    p=C+"head_q%d_%d.onnx"%(bits,acc)
    if not os.path.exists(p):
        g=helper.make_graph([helper.make_node("MatMul",["x","W"],["z"],name="head")],"g",[helper.make_tensor_value_info("x",TensorProto.FLOAT,["n",d])],[helper.make_tensor_value_info("z",TensorProto.FLOAT,["n",V])],[numpy_helper.from_array(W.T.contiguous().numpy(),"W")])
        m=helper.make_model(g,opset_imports=[helper.make_opsetid("",17)]); m.ir_version=9
        if bits<32:
            from onnxruntime.quantization.matmul_nbits_quantizer import MatMulNBitsQuantizer
            q=MatMulNBitsQuantizer(m,bits=bits,block_size=32,is_symmetric=True,accuracy_level=acc); q.process(); m=q.model.model
        onnx.save(m,p)
    so=ort.SessionOptions(); so.intra_op_num_threads=NT; so.add_session_config_entry("session.intra_op.allow_spinning","0")
    return ort.InferenceSession(p,so,providers=["CPUExecutionProvider"]),os.path.getsize(p)
def call(s,x): return torch.from_numpy(s.run(None,{"x":x.numpy()})[0])
def cos(a,b): return float((a*b).sum()/(a.norm()*b.norm()))
out=[]
for bits,acc in((4,0),(4,4),(8,4)):
    try: s,sz=build(bits,acc)
    except Exception as e: print(bits,acc,"unavailable",str(e)[:200]); continue
    Wq=call(s,torch.eye(d)).T                                  # V x d, the deployed weights, read through the same interface
    rows=[]
    for i in range(6):
        g=torch.Generator().manual_seed(i); h,y=H["h"][i],H["y"][i]; A=torch.randn(d,r,generator=g)/math.sqrt(d); B=torch.randn(r,d,generator=g)*.02
        u=h@A; q,_=torch.linalg.qr(torch.randn(d,2*k-r,generator=g)); S=q.T*math.sqrt(d/(2*k-r))
        Z=call(s,torch.cat([h+u@B,B,S])); z,RW=Z[:T],Z[T:]
        G=torch.softmax(z,1); G[torch.arange(T),y]-=1; G/=T; Cc=G@RW.T; gA=h.T@Cc[:,:r]; gB=(u.T@Cc[:,r:])@S
        E=G@Wq; eA,eB=h.T@(E@B.T),u.T@E; Ef=G@W
        rows.append(dict(cosA=cos(gA,eA),relA=float((gA-eA).norm()/eA.norm()),cosB=cos(gB,eB),cosB_pred=math.sqrt((2*k-r)/d),cos_fp32W=cos(torch.cat([(h.T@(Ef@B.T)).flatten(),(u.T@Ef).flatten()]),torch.cat([eA.flatten(),eB.flatten()]))))
    res=dict(bits=bits,accuracy_level=acc,file_MB=sz/1e6,weight_rel_err=float((Wq-W).norm()/W.norm()),**{q:float(np.mean([x[q] for x in rows])) for q in rows[0]})
    if "time" in sys.argv:
        x1,x2=torch.randn(T,d),torch.randn(T+2*k,d); t=[[],[],[],[]]
        for rep in range(8):
            a=time.perf_counter(); z=call(s,x1); b=time.perf_counter(); Z=call(s,x2); c=time.perf_counter(); G=torch.softmax(Z[:T],1); Cc=G@Z[T:].T; e=time.perf_counter(); _=call(s,x2[T:]); f=time.perf_counter()
            if rep: [l.append(1e3*v) for l,v in zip(t,(b-a,c-b,e-c,f-e))]
        res["ms"]={n:float(np.median(v)) for n,v in zip(("head_T","head_T_plus_2k","softmax_and_contraction","separate_2k_call"),t)}
    out.append(res); print(json.dumps(res),flush=True); del s,Wq
json.dump(dict(ort=ort.__version__,threads=NT,T=T,k=k,rows=out),open(RES+"e9_ort.json","w"),indent=1)
