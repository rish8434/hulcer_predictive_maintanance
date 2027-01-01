"""Deterministic synthetic readings; all predictors represent known-at-event measurements."""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.special import expit

ROOT = Path(__file__).resolve().parents[1]
SENSORS = ["asset_age_days","vibration_rms_mm_s","motor_current_a","bearing_temp_c",
           "ambient_temp_c","runtime_hours_7d","pressure_bar","lube_days_since","alarm_count_24h"]
CATS = ["asset_type","shift","line_id"]
FEATURES = SENSORS + CATS
IDS = ["event_id","timestamp","asset_id"]
LEAK = "work_order_closed_after_event"
TARGET = "failed_within_14d"

def generate(n=18000,seed=73):
    r=np.random.default_rng(seed); asset=r.integers(0,150,n)
    t=pd.date_range("2025-01-01", periods=n, freq="30min")
    day=np.arange(n)/48
    age=r.integers(180,4500,150)[asset]+day
    ambient=23+8*np.sin(2*np.pi*day/365)+r.normal(0,2,n)
    stress=r.gamma(1.6,0.56,n)
    wear=age/4500
    vibration=np.maximum(.2,1.8+1.2*stress+1.3*wear+r.normal(0,.5,n))
    current=np.maximum(1,7+1.8*stress+r.normal(0,1.3,n))
    bearing=48+.6*(ambient-23)+5*stress+3*wear+r.normal(0,2,n)
    runtime=np.clip(r.normal(115,23,n)+5*stress,0,168)
    pressure=np.clip(r.normal(5.5,.5,n)+.1*stress,2,10)
    lube=np.clip(r.gamma(3,15,n)+9*wear,0,365)
    alarms=r.poisson(.25+.6*stress)
    risk=expit(-7.20+.38*vibration+.09*(bearing-48-.6*(ambient-23))+.22*alarms+.013*lube+.45*wear+.08*(current-7)+.08*(vibration>5)*(bearing-60))
    target=r.binomial(1,risk)
    df=pd.DataFrame(dict(event_id=[f"E{i:05}" for i in range(n)],timestamp=t.strftime("%Y-%m-%dT%H:%M:%SZ"),
        asset_id=[f"A{i:03}" for i in asset],line_id=[f"L{i%8+1}" for i in asset],
        asset_type=np.array(["filler","capper","labeller","conveyor"])[asset%4],shift=np.array(["day","swing","night"])[(t.hour//8).astype(int)],
        asset_age_days=age,vibration_rms_mm_s=vibration,motor_current_a=current,bearing_temp_c=bearing,
        ambient_temp_c=ambient,runtime_hours_7d=runtime,pressure_bar=pressure,lube_days_since=lube,
        alarm_count_24h=alarms,failed_within_14d=target,work_order_closed_after_event=np.where(target==1,"closed","")))
    for col in ["motor_current_a","bearing_temp_c","pressure_bar","lube_days_since"]:
        df.loc[r.random(n)<.025,col]=np.nan
    df[SENSORS]=df[SENSORS].round(3)
    return df
def split(df):
    df=df.sort_values("timestamp",kind="stable").reset_index(drop=True)
    cuts=[0,int(.5*len(df)),int(.65*len(df)),int(.8*len(df)),len(df)]
    for i in range(1,4):
        while cuts[i]<len(df) and df.timestamp.iloc[cuts[i]]==df.timestamp.iloc[cuts[i]-1]:
            cuts[i]+=1
    parts=[df.iloc[a:b].copy() for a,b in zip(cuts,cuts[1:])]
    assert all(a.timestamp.max()<b.timestamp.min() for a,b in zip(parts,parts[1:]))
    assert all(p[TARGET].sum()>=60 for p in parts[1:]),[int(x[TARGET].sum()) for x in parts]
    return parts

def main():
    df=generate()
    p=ROOT/"data"/"readings.csv"; df.to_csv(p,index=False)
    print("rows",len(df),"positive rate",df[TARGET].mean(),"bytes",p.stat().st_size)
    assert 0.02<=df[TARGET].mean()<=.04
    assert p.stat().st_size<=5_000_000
    train,*_=split(df)
    base=train.sample(240,random_state=42)[IDS+FEATURES].copy()
    healthy=base.copy()
    fault=base.drop(columns="runtime_hours_7d").copy();fault["vibration_rms_mm_s"]/=25.4;fault.loc[fault.index[:80],"motor_current_a"]=np.nan
    seasonal=base.copy();seasonal["ambient_temp_c"]+=12;seasonal["bearing_temp_c"]+=7
    cov=base.copy();cov["vibration_rms_mm_s"]+=3;cov["bearing_temp_c"]+=12
    for name,frame in [("healthy",healthy),("unit_change",fault),("seasonal",seasonal),("covariate",cov)]:frame.to_csv(ROOT/"data"/f"{name}.csv",index=False)
if __name__=="__main__":main()
