# Draws the three paper figures from the numbers reported in the paper (Tables 3-5, Appendix C). Run from paper/.
# Changed 2026-12-21, data unchanged: Figure 1 titles name the arm first and its reference second; Figure 3 shows product names;
# labels use the same terms as the text ("PPI-inspired", "repetition").
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, numpy as np
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":9,"axes.spines.top":False,"axes.spines.right":False,
 "axes.edgecolor":"#666666","axes.labelcolor":"#191919","xtick.color":"#666666","ytick.color":"#666666","axes.grid":True,
 "grid.color":"#e6e6e6","grid.linewidth":0.6})
BLUE="#257de0"; ORANGE="#f47230"; GRAY="#8c8c8c"; INK="#191919"
ns=np.array([3,5,10,20,50])
H={"H1: shrink-to-LLM vs shrink-to-0.5 (primary)":([-30.7,-20.1,-6.5,-2.3,-0.56],[-38.0,-24.3,-8.4,-3.3,-0.79],[-24.3,-16.4,-4.7,-1.4,-0.34]),
   "H2a: bias-calibrated LLM vs shrink-to-0.5":([-19.8,-6.2,-1.9,-1.3,-0.37],[-26.9,-9.3,-3.5,-2.2,-0.54],[-13.9,-3.6,-0.4,-0.4,-0.21]),
   "H2b: PPI-inspired correction vs shrink-to-0.5":([-55.7,-28.5,-9.0,-3.7,-0.56],[-66.7,-34.1,-11.2,-5.3,-0.79],[-45.5,-23.3,-6.9,-2.3,-0.34]),
   "H3: XGBoost prior vs dev prior (no LLM)":([-0.32,-0.31,0.62,-0.33,-0.24],[-3.01,-2.10,-0.63,-0.85,-0.46],[2.39,1.41,1.92,0.21,-0.003])}
fail={0,4}
fig,axs=plt.subplots(2,2,figsize=(7.2,5.4))
for k,(ax,(title,(m,lo,hi))) in enumerate(zip(axs.flat,H.items())):
    m,lo,hi=map(np.array,(m,lo,hi))
    ax.axhline(0,color=INK,lw=0.8)
    for i,n in enumerate(ns):
        tf = (i in fail) and k<3
        ax.plot([i,i],[lo[i],hi[i]],color=BLUE,lw=2,solid_capstyle="round")
        ax.plot(i,m[i],"o",ms=7,mfc=("white" if tf else BLUE),mec=BLUE,mew=2)
    ax.set_xticks(range(5)); ax.set_xticklabels([str(n) for n in ns])
    ax.set_title(title,fontsize=8.5,loc="left",color=INK)
    ax.set_xlabel("real respondents, n"); ax.set_ylabel("Δ × 1000 (positive = arm better)")
fig.text(0.01,0.005,"Points: mean paired Δ over 10 test products; bars: repetition-block bootstrap 95% interval. Hollow points: cell failed a technical validity limit\n(n = 3: one sample with no valid profile; n = 50: 20.9% invalid profiles). Panels have different y-scales.",fontsize=7,color="#666666")
fig.tight_layout(rect=(0,0.06,1,1)); fig.savefig("fig/fig1_hypotheses.png",dpi=200); plt.close(fig)
prod=["Capri Sun (1)","Doritos (8)","Beef franks (22)","Bacon (23)","Fajita strips (24)","Butter (25)","Eggs (30)","Bud Light (33)","Detergent (34)","Tylenol (39)"]  # Table A4 row in brackets, as in Appendix C
true=[0.353,0.417,0.495,0.443,0.503,0.531,0.827,0.189,0.654,0.499]
dbar=[0.107,0.862,0.994,0.978,0.721,0.970,0.997,0.908,0.994,0.967]
o=np.argsort(true)
fig,ax=plt.subplots(figsize=(6.4,3.8))
for r,i in enumerate(o):
    ax.plot([true[i],dbar[i]],[r,r],color="#cccccc",lw=2,zorder=1)
    ax.plot(true[i],r,"o",ms=8,color=GRAY,mec="white",mew=2,zorder=2)
    ax.plot(dbar[i],r,"o",ms=8,color=BLUE,mec="white",mew=2,zorder=3)
ax.set_yticks(range(10)); ax.set_yticklabels([prod[i] for i in o])
ax.set_xlim(0,1.05); ax.set_xlabel("share answering Yes")
ax.grid(axis="y",visible=False)
ax.plot([],[],"o",color=GRAY,label="real respondents (test truth)"); ax.plot([],[],"o",color=BLUE,label="LLM synthetic respondents (n = 10, mean over repetitions)")
ax.legend(loc="lower center",bbox_to_anchor=(0.45,1.0),ncol=2,frameon=False,fontsize=8)
fig.tight_layout(); fig.savefig("fig/fig3_ai_vs_truth.png",dpi=200); plt.close(fig)
mse={"sample mean":[.0784,.0453,.0214,.0125,.0045],"shrink to 0.5 (tuned k)":[.0205,.0168,.0127,.0088,.0039],
     "shrink to LLM (H1 combo)":[.0513,.0369,.0191,.0111,.0045],"bias-calibrated LLM (H2a)":[.0404,.0231,.0146,.0100,.0043],
     "XGBoost prior (H3)":[.0241,.0184,.0128,.0104,.0043]}
cols=["#666666",BLUE,ORANGE,"#00b894","#6a4ce2"]
fig,ax=plt.subplots(figsize=(6.4,3.8))
for (lab,v),c in zip(mse.items(),cols):
    ax.plot(ns,v,"-o",color=c,lw=2,ms=6,mec="white",mew=1.5,label=lab)
ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xticks(ns); ax.set_xticklabels(ns); ax.minorticks_off(); ax.set_yticks([0.004,0.01,0.02,0.04,0.08]); ax.set_yticklabels(["0.004","0.01","0.02","0.04","0.08"])
ax.set_xlabel("real respondents, n (log scale)"); ax.set_ylabel("mean squared error (log scale)")
ax.legend(frameon=False,fontsize=8)
fig.tight_layout(); fig.savefig("fig/fig2_mse.png",dpi=200); plt.close(fig)
print("ok")
