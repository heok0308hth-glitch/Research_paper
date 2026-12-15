import os, numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt, json
plt.rcParams.update({"font.family":"Libertinus Serif","font.size":9,"axes.spines.top":False,"axes.spines.right":False,"axes.edgecolor":"#999","axes.labelcolor":"#191919","xtick.color":"#666","ytick.color":"#666","axes.linewidth":.7})
from matplotlib import font_manager as fm
for f in("LinLibertine_R.otf","LinLibertine_RI.otf"): fm.fontManager.addfont("/usr/share/fonts/opentype/linux-libertine/"+f)
plt.rcParams.update({"mathtext.cal":"Linux Libertine O","font.family":"Linux Libertine O","mathtext.fontset":"custom","mathtext.rm":"Linux Libertine O","mathtext.it":"Linux Libertine O:italic"})
B,O,A="#257de0","#f47230","#00b894"; d,r=896,8
fig,ax=plt.subplots(1,2,figsize=(6.6,2.45),constrained_layout=True)
n=np.arange(10,d+r+1); m=n-r; k=n/2; P=2*d*r
ax[0].plot(n,np.sqrt(np.minimum(m/d,1)),color=B,lw=2); ax[0].plot(n,1/np.sqrt(1+(P-1)/k),color=O,lw=2)
HERE=os.path.dirname(os.path.abspath(__file__)); R=lambda f: os.path.join(HERE,"results",f)
e=json.load(open(R("e11_prop5.json")))[2]
ax[0].plot([64],[e["readout"]["cos"]],"o",ms=6,color=B,mec="white",mew=1.2); ax[0].plot([64],[e["jvp"]["cos"]],"o",ms=6,color=O,mec="white",mew=1.2)
ax[0].set(xlabel="extra head rows $2k$",ylabel="cosine with the exact gradient",xlim=(0,920),ylim=(0,1.03)); ax[0].text(400,.5,"matrix read-out, lower bound",color="#191919",ha="left",va="top"); ax[0].text(430,.235,"scalar forward mode",color="#191919",ha="left")
ax[0].set_title("a  Accuracy, $d=896$, $r=8$",loc="left",fontsize=9)
T=np.arange(16,513); K=32
ax[1].plot(T,1+2*K*(1/T+1/d),color=B,lw=2); ax[1].axhline(2,color=A,lw=2)
b=json.load(open(R("tiled.json")))["rows"]
for q in b:
    if q["V"]==32000: ax[1].plot(q["T"],q["ratio"]["jvp"],"o",ms=6,color=B,mec="white",mew=1.2); ax[1].plot(q["T"],q["ratio"]["exact"],"s",ms=5.5,color=A,mec="white",mew=1.2)
ts=2*K*d/(d-2*K); ax[1].axvline(ts,color="#999",lw=.8,ls=(0,(3,3))); ax[1].text(ts+6,2.86,"$T^*=69$",color="#666",va="top")
ax[1].set(xlabel="prompt length $T$",ylabel="cost / inference head pass",xlim=(16,512),ylim=(1,3)); ax[1].text(505,2.05,"exact gradient",ha="right",color="#191919"); ax[1].text(505,1.5,"forward mode (either read-out)",ha="right",color="#191919")
ax[1].set_title("b  Cost, $d=896$, $2k=64$",loc="left",fontsize=9)
for a in ax: a.grid(axis="y",color="#eee",lw=.6); a.set_axisbelow(True)
fig.savefig(os.path.join(HERE,"..","..","jair","figures","readout.pdf"))
