"""Hard validity checks first; statistical shifts never silently bypass the contract."""
import numpy as np
import pandas as pd
from scipy.stats import ks_2samp
from .data import SENSORS,CATS,IDS,FEATURES
BOUNDS={"asset_age_days":(0,20000),"vibration_rms_mm_s":(0,100),"motor_current_a":(0,200),
        "bearing_temp_c":(-20,150),"ambient_temp_c":(-40,65),"runtime_hours_7d":(0,168),
        "pressure_bar":(0,30),"lube_days_since":(0,2000),"alarm_count_24h":(0,100)}
def psi(ref,actual):
    edges=np.unique(np.quantile(ref,np.linspace(0,1,9)))
    if len(edges)<=1:
        # constant training data: two bins, exact constant region versus outside
        a=np.array([np.mean(actual==edges[0]),np.mean(actual!=edges[0])]);e=np.array([1.,0.])
    else:
        edges=np.r_[-np.inf,edges[1:-1],np.inf]
        e=np.histogram(ref,bins=edges)[0].astype(float);e/=e.sum()
        a=np.histogram(actual,bins=edges)[0].astype(float);a/=max(1,a.sum())
    e+=1e-4;a+=1e-4;e/=e.sum();a/=a.sum()
    return float(np.sum((a-e)*np.log(a/e)))
def validate(frame,ref,batch=True):
    faults={};unseen={};stats={}
    frame=frame.copy()
    for col in IDS+FEATURES:
        if col not in frame: faults[col]="missing required field"
    for c in IDS+CATS:
        if c not in frame:continue
        if frame[c].isna().any() or not frame[c].map(lambda x:isinstance(x,str) and bool(x.strip())).all():faults[c]="nonempty string required"
        if c in CATS:
            unseen[c]=int((~frame[c].isin(ref["categories"][c])).sum())
    if "event_id" in frame and frame.event_id.duplicated().any():faults["event_id"]="duplicate ids"
    if "timestamp" in frame and pd.to_datetime(frame.timestamp,errors="coerce",utc=True).isna().any():faults["timestamp"]="invalid time"
    for c in SENSORS:
        if c not in frame:continue
        raw=frame[c];value=pd.to_numeric(raw,errors="coerce")
        if (raw.notna()&value.isna()).any():faults[c]="non-numeric values"
        elif (value.notna()&~np.isfinite(value)).any():faults[c]="nonfinite values"
        elif (batch and value.isna().mean()>.10) or (not batch and value.isna().all() and c in ["asset_age_days","vibration_rms_mm_s","runtime_hours_7d"]):faults[c]="excess nulls"
        elif ((value<BOUNDS[c][0])|(value>BOUNDS[c][1])).any():faults[c]="physical bounds violated"
        frame[c]=value
        if c=="vibration_rms_mm_s" and value.notna().any():
            median=float(value.median());base=float(np.median(ref["reference"][c]))
            if .025<median/base<.065:faults[c]="suspected mm/s to in/s conversion"
    if faults:return frame,{"verdict":"SCHEMA_PIPELINE_FAULT","faults":faults,"unseen_categories":unseen,"statistics":{}}
    if batch:
        for c in SENSORS:
            act=frame[c].dropna().to_numpy()
            if not len(act):continue
            historical=ref["reference"][c];ks=ks_2samp(historical,act);score=psi(historical,act)
            stats[c]={"ks_d":float(ks.statistic),"p_value":float(ks.pvalue),"psi":score,
                      "classification":"significant" if score>=.25 else "moderate" if score>=.1 else "stable"}
    drift=any(s["psi"]>=.25 for s in stats.values())
    return frame,{"verdict":"COVARIATE_OR_SEASONAL_DRIFT" if drift else "HEALTHY","faults":{},"unseen_categories":unseen,"statistics":stats}

def validate_single(row,ref):
    """Fast one-reading contract; equivalent rules without per-column pandas operations."""
    from datetime import datetime
    import math
    row=dict(row);faults={};unseen={}
    for c in IDS+FEATURES:
        if c not in row:faults[c]="missing required field"
    for c in IDS+CATS:
        if c not in row:continue
        if not isinstance(row[c],str) or not row[c].strip():faults[c]="nonempty string required"
        if c in CATS:unseen[c]=int(row[c] not in ref["categories"][c])
    if "timestamp" in row:
        try:datetime.fromisoformat(row["timestamp"].replace("Z","+00:00"))
        except (ValueError,TypeError,AttributeError):faults["timestamp"]="invalid time"
    for c in SENSORS:
        if c not in row:continue
        val=row[c]
        if val is None or (isinstance(val,float) and math.isnan(val)):
            if c in ("asset_age_days","vibration_rms_mm_s","runtime_hours_7d"):faults[c]="excess nulls"
            row[c]=np.nan;continue
        try:v=float(val)
        except (ValueError,TypeError):faults[c]="non-numeric values";continue
        if not math.isfinite(v):faults[c]="nonfinite values"
        elif not BOUNDS[c][0]<=v<=BOUNDS[c][1]:faults[c]="physical bounds violated"
        elif c=="vibration_rms_mm_s" and .025<v/ref["baseline"][c]<.065:faults[c]="suspected mm/s to in/s conversion"
        row[c]=v
    return pd.DataFrame([row]),{"verdict":"SCHEMA_PIPELINE_FAULT" if faults else "HEALTHY","faults":faults,"unseen_categories":unseen,"statistics":{}}
