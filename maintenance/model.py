"""Serializable preprocessing, estimator and Platt calibrator for each version."""
import json, subprocess, platform
from datetime import datetime, timezone
import numpy as np
import pandas as pd
import joblib
import sklearn
from scipy.special import logit
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import average_precision_score,roc_auc_score,brier_score_loss,precision_recall_fscore_support
from .data import ROOT,FEATURES,SENSORS,CATS,TARGET,LEAK,split

def save_json(name,obj):
    (ROOT/"eval"/name).write_text(json.dumps(obj,indent=2,allow_nan=False,default=str))
def load_json(name):return json.loads((ROOT/"eval"/name).read_text())
def model_path(v):return ROOT/"models"/f"{v}.joblib"
def cost_threshold(y,p,fp=500,fn=7500):
    if not np.isfinite([fp,fn]).all() or min(fp,fn)<=0:raise ValueError("Costs must be positive and finite.")
    y=np.asarray(y,dtype=int);p=np.asarray(p,dtype=float)
    # all distinct threshold candidates plus flag-none; highest threshold wins ties
    order=np.argsort(-p,kind="stable"); ps=p[order];ys=y[order]
    end=np.r_[np.flatnonzero(ps[:-1]!=ps[1:]),len(ps)-1]
    tp=np.cumsum(ys)[end]; k=end+1
    costs=(k-tp)*fp+(sum(y)-tp)*fn
    candidates=np.r_[np.nextafter(ps[0],np.inf),ps[end]]
    total=np.r_[sum(y)*fn,costs]
    i=int(np.argmin(total))
    return float(candidates[i]),float(total[i])
def cost(y,p,t,fp=500,fn=7500):
    d=p>=t;y=np.asarray(y)
    return float(fp*np.sum(d&(y==0))+fn*np.sum(~d&(y==1)))

class CalibratedPipeline:
    def __init__(self,pipeline,calibrator,features):
        self.pipeline=pipeline;self.calibrator=calibrator;self.features=features
    def raw(self,frame):
        return self.pipeline.predict_proba(frame[self.features])[:,1]
    def predict(self,frame):
        return self.calibrator.predict_proba(logit(np.clip(self.raw(frame),1e-7,1-1e-7)).reshape(-1,1))[:,1]
    def contributions(self,frame,baseline):
        frame=frame[self.features].copy(); p=self.predict(frame)[0]
        variants=pd.concat([frame]*len(self.features),ignore_index=True)
        for i,c in enumerate(self.features):variants.loc[i,c]=baseline[c]
        delta=p-self.predict(variants)
        return [{"feature":c,"observed_value":None if pd.isna(frame.iloc[0][c]) else frame.iloc[0][c],
                 "contribution":float(delta[i]),"direction":"increases_risk" if delta[i]>=0 else "decreases_risk"}
                for i,c in sorted(enumerate(self.features),key=lambda x:-abs(delta[x[0]]))[:3]]
def build(v,parameter,leak=False):
    cats=CATS+([LEAK] if leak else [])
    prep=ColumnTransformer([
      ("numeric",Pipeline([("fill",SimpleImputer(strategy="median")),("scale",StandardScaler())]),SENSORS),
      ("categorical",Pipeline([("fill",SimpleImputer(strategy="most_frequent")),("encode",OneHotEncoder(handle_unknown="ignore",sparse_output=False))]),cats)])
    estimator=(LogisticRegression(C=parameter,class_weight="balanced",max_iter=1000,random_state=73)
      if v=="v1" else HistGradientBoostingClassifier(max_iter=parameter,max_leaf_nodes=15,learning_rate=.075,l2_regularization=1,random_state=73))
    return Pipeline([("preprocess",prep),("estimator",estimator)])
def train():
    df=pd.read_csv(ROOT/"data"/"readings.csv",keep_default_na=True);df[LEAK]=df[LEAK].fillna("open")
    train,cal,tune,test=split(df)
    frames=[train,cal,tune,test];names=["train","calibration","threshold","test"]
    manifest={n:{"rows":len(f),"positives":int(f[TARGET].sum()),"start":f.timestamp.min(),"end":f.timestamp.max()} for n,f in zip(names,frames)}
    baseline={c:float(train[c].median()) for c in SENSORS};baseline.update({c:train[c].mode()[0] for c in CATS})
    ref={c:train[c].dropna().to_numpy() for c in SENSORS}
    refcats={c:sorted(train[c].unique().tolist()) for c in CATS}
    joblib.dump({"baseline":baseline,"reference":ref,"categories":refcats},ROOT/"models"/"reference.joblib",compress=3)
    save_json("split_manifest.json",manifest)
    results={}
    for v,params in [("v1",[.1,1]),("v2",[60,100])]:
        # Purge 14 days before validation so training labels would be mature.
        cvs={}
        for param in params:
            scores=[]
            for a,b in TimeSeriesSplit(n_splits=3,gap=14*48).split(train):
                p=build(v,param);p.fit(train.iloc[a][FEATURES],train.iloc[a][TARGET])
                scores.append(average_precision_score(train.iloc[b][TARGET],p.predict_proba(train.iloc[b][FEATURES])[:,1]))
            cvs[param]=float(np.mean(scores))
        selected=max(cvs,key=cvs.get)
        p=build(v,selected);p.fit(train[FEATURES],train[TARGET])
        raw=p.predict_proba(cal[FEATURES])[:,1]
        platt=LogisticRegression(C=1e6,max_iter=1000).fit(logit(np.clip(raw,1e-7,1-1e-7)).reshape(-1,1),cal[TARGET])
        # Use importable class when executing as a module for joblib.
        artifact=CalibratedPipeline(p,platt,FEATURES)
        t_raw=artifact.raw(tune);t_p=artifact.predict(tune)
        threshold,_=cost_threshold(tune[TARGET],t_p);bayes=500/8000
        test_raw=artifact.raw(test);test_p=artifact.predict(test);y=test[TARGET].to_numpy()
        prec,rec,f1,_=precision_recall_fscore_support(y,test_p>=threshold,average="binary",zero_division=0)
        check=test.iloc[:50]
        parity=float(np.max(np.abs(artifact.predict(check)-np.array([artifact.predict(check.iloc[[i]])[0] for i in range(len(check))]))))
        results[v]={"cv_pr_auc":cvs,"parameter":selected,"pr_auc":float(average_precision_score(y,test_p)),
          "roc_auc":float(roc_auc_score(y,test_p)),"brier_before":float(brier_score_loss(y,test_raw)),"brier_after":float(brier_score_loss(y,test_p)),
          "threshold_brier_before":float(brier_score_loss(tune[TARGET],t_raw)),"threshold_brier_after":float(brier_score_loss(tune[TARGET],t_p)),
          "precision":float(prec),"recall":float(rec),"f1":float(f1),"bayes_threshold":bayes,"empirical_threshold":threshold,"parity_error":parity,
          "test_cost":{"empirical":cost(y,test_p,threshold),"bayes":cost(y,test_p,bayes),"0.50":cost(y,test_p,.5),"none":cost(y,test_p,2),"all":cost(y,test_p,0)}}
        joblib.dump(artifact,model_path(v),compress=3)
        try: sha=subprocess.check_output(["git","rev-parse","HEAD"],cwd=ROOT,text=True,stderr=subprocess.DEVNULL).strip()
        except Exception:sha="uncommitted-local-build"
        (ROOT/"models"/f"{v}.json").write_text(json.dumps({"model_version":v,"git_sha":sha,"feature_list":FEATURES,
          "row_count":len(train),"timestamp":datetime.now(timezone.utc).isoformat(),"python":platform.python_version(),"sklearn":sklearn.__version__,
          "splits":manifest,"threshold":threshold,"calibration":"platt_sigmoid"},indent=2))
        np.savez_compressed(ROOT/"models"/f"{v}_tuning.npz",p=t_p,y=tune[TARGET].to_numpy())
    # Deliberately separate, never serialized as serving artifact.
    demo=build("v1",1,leak=True);demo.fit(train[FEATURES+[LEAK]],train[TARGET])
    results["leakage_demo"]={"test_pr_auc":float(average_precision_score(test[TARGET],demo.predict_proba(test[FEATURES+[LEAK]])[:,1])),
                        "warning":"INVALID for deployment: intentional post-event leakage demonstration"}
    results["dataset"]={"rows":len(df),"positive_rate":float(df[TARGET].mean()),"seed":73,"evaluated_utc":datetime.now(timezone.utc).isoformat()}
    save_json("eval_results.json",results)
    print(json.dumps(results,indent=2))
