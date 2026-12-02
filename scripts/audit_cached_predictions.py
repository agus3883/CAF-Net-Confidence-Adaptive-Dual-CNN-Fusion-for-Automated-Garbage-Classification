import numpy as np, pandas as pd, json, math
from pathlib import Path
from sklearn.metrics import accuracy_score, f1_score
base=Path(__file__).resolve().parents[1]
pred=base/"predictions"
files={"M":"MobileNetV2_scratch_seed42_test_predictions.npz","R":"ResNet50_scratch_seed42_test_predictions.npz","CAF":"CAFNet_seed42_test_predictions.npz"}
D={k:np.load(pred/f) for k,f in files.items()}
y=D["M"]["y_true"]; assert np.array_equal(y,D["R"]["y_true"]) and np.array_equal(y,D["CAF"]["y_true"])
pm=D["M"]["y_prob"].astype(np.float64);pr=D["R"]["y_prob"].astype(np.float64)
pcaf=D["CAF"]["y_prob"].astype(np.float64)
alpha=D["CAF"]["alpha_m"]
pequal=(pm+pr)/2
preds={k:np.argmax(p,axis=1) for k,p in [("M",pm),("R",pr),("Equal",pequal),("CAF",pcaf)]}
n=len(y);rng=np.random.default_rng(20261103)
lines=[]
def out(*args):lines.append(" ".join(map(str,args)))
out("EVIDENCE AUDIT: CAF-Net, 3 Nov 2026. This is a re-analysis of existing fixed-seed-42 test probabilities, NOT new training.")
out("N =",n,"All label alignments identical:",True)
for k,p in [("M",pm),("R",pr),("Equal",pequal),("CAF",pcaf)]:
 yh=preds[k];out("METRICS",k,"correct",int((yh==y).sum()),"accuracy",round(100*accuracy_score(y,yh),4),"macro_f1",round(100*f1_score(y,yh,average="macro",zero_division=0),4))
correct_m=preds["M"]==y;correct_r=preds["R"]==y
out("COMPLEMENTARITY both correct",int((correct_m&correct_r).sum()),"only_M_correct",int((correct_m&~correct_r).sum()),"only_R_correct",int((~correct_m&correct_r).sum()),"both_wrong",int((~correct_m&~correct_r).sum()))
out("ORACLE upper bound accuracy, any expert correct",round(100*np.mean(correct_m|correct_r),4))
out("EXPERT disagree total",int(np.sum(preds["M"]!=preds["R"])))
for k in ["Equal","CAF"]:
 out("DISAGREEMENT",k,"correct",int(((preds[k]==y)&(preds["M"]!=preds["R"])).sum()))
eqcorr=preds["Equal"]==y; cafcorr=preds["CAF"]==y
b=int((eqcorr&(~cafcorr)).sum());c=int(((~eqcorr)&cafcorr).sum())
out("PAIRED_Equal_vs_CAF equal_only_correct",b,"caf_only_correct",c,"both_correct",int((eqcorr&cafcorr).sum()),"both_wrong",int((~eqcorr&~cafcorr).sum()),"pred_change",int((preds["Equal"]!=preds["CAF"]).sum()))
out("PAIR McNemar exact two-sided p",min(1,2*sum(math.comb(b+c,k) for k in range(min(b,c)+1))*0.5**(b+c)) if b+c else 1.0)
B=5000; diff_acc=np.empty(B);diff_f1=np.empty(B)
for j in range(B):
 idx=rng.integers(0,n,n)
 diff_acc[j]=100*(np.mean(cafcorr[idx])-np.mean(eqcorr[idx]))
 diff_f1[j]=100*(f1_score(y[idx],preds["CAF"][idx],average="macro",zero_division=0,labels=np.arange(10))-f1_score(y[idx],preds["Equal"][idx],average="macro",zero_division=0,labels=np.arange(10)))
out("PAIRED BOOTSTRAP (5000 resamples, seed 20261103, CAF minus Equal), accuracy pp observed",round(100*(cafcorr.mean()-eqcorr.mean()),5),"95pctCI",list(np.round(np.quantile(diff_acc,[.025,.975]),4)))
out("PAIRED BOOTSTRAP macro_f1 pp observed",round(100*(f1_score(y,preds["CAF"],average="macro")-f1_score(y,preds["Equal"],average="macro")),5),"95pctCI",list(np.round(np.quantile(diff_f1,[.025,.975]),4)))
out("ADAPTIVE weight mobile mean",round(alpha.mean(),6),"std",round(alpha.std(),6),"min",round(alpha.min(),6),"max",round(alpha.max(),6),"q05q50q95",list(np.round(np.quantile(alpha,[.05,.5,.95]),6)))
def cal(p):
 eps=1e-12;py=np.clip(p[np.arange(n),y],eps,1)
 nll=float(-np.log(py).mean());brier=float(np.mean(np.sum((p-np.eye(p.shape[1])[y])**2,axis=1)))
 conf=p.max(axis=1);cor=np.argmax(p,axis=1)==y; ece=0
 for lo,hi in zip(np.linspace(0,1,16)[:-1],np.linspace(0,1,16)[1:]):
  m=(conf>=lo)&(conf<hi if hi<1 else conf<=hi)
  if m.any():ece+=m.mean()*abs(cor[m].mean()-conf[m].mean())
 return ece,brier,nll
for k,p in [("M",pm),("R",pr),("Equal",pequal),("CAF",pcaf)]:
 out("CALIBRATION",k,"ECE15_BINS",round(cal(p)[0],6),"multiclass_Brier",round(cal(p)[1],6),"NLL",round(cal(p)[2],6))
for k,p in [("M",pm),("R",pr)]:
 h=-np.sum(p*np.log(np.clip(p,1e-12,1.0)),axis=1)/np.log(10)
 q=np.quantile(h,[0,.25,.5,.75,1])
 for j in range(4):
  m=(h>=q[j])&(h<=q[j+1] if j==3 else h<q[j+1])
  out("ENTROPY_QUARTILE",k,j+1,"n",int(m.sum()),"entropy bounds",[round(float(q[j]),4),round(float(q[j+1]),4)],"accuracy_pct",round(100*np.mean((preds[k]==y)[m]),3) if m.any() else "-")
manifest=base/"data"/"manifest_standardized_256_seed42.csv"
df=pd.read_csv(manifest)
out("MANIFEST columns",list(df.columns),"rows",len(df))
for col in df.columns:
 if any(z in col.lower() for z in ["file","path","relative"]):
  out("MANIFEST path column",col,"unique",df[col].nunique(),"duplicates",df[col].duplicated().sum())
for col in df.columns:
 if col.lower() in ["split","subset","partition"]:out("MANIFEST split counts",df[col].value_counts().to_dict())
out("LIMITATIONS: only seed42 cached predictions supplied; repeated training unavailable. No full CAF/equal latency benchmarking. No paired robustness for dual fusion. Do not label those as completed.")
path=base/"results"/"tables"/"CAFNet_Recomputed_PostHoc_Audit.txt"
path.write_text("\n".join(lines),encoding="utf-8")
print("\n".join(lines))
