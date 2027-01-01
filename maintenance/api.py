from collections import deque
from pathlib import Path
import asyncio,csv,io,json,logging,os,secrets,time,uuid
import numpy as np,pandas as pd,joblib
from fastapi import FastAPI,Request,UploadFile,File,HTTPException,Header
from fastapi.responses import JSONResponse,HTMLResponse,StreamingResponse
from fastapi.exceptions import RequestValidationError
from starlette.concurrency import run_in_threadpool
from .data import ROOT,FEATURES,IDS
from .model import model_path,cost_threshold
from .contract import validate, validate_single
from .triage import triage,fallback
logger=logging.getLogger("maintenance");logging.basicConfig(level=logging.INFO,format="%(message)s")
MODELS={v:joblib.load(model_path(v)) for v in ["v1","v2"]}
REF=joblib.load(ROOT/"models"/"reference.joblib")
TUNING={v:dict(np.load(ROOT/"models"/f"{v}_tuning.npz")) for v in MODELS}
MANIFEST={v:json.loads((ROOT/"models"/f"{v}.json").read_text()) for v in MODELS}
DEFAULT=os.getenv("MODEL_VERSION","v2"); STATE={"version":DEFAULT if DEFAULT in MODELS else "v2"}
app=FastAPI(title="Plant Reliability Risk Service")
app.state.provider=None
MET={"scored_count":0,"flag_count":0,"quarantined_batch_count":0,"llm_fallback_count":0,"llm_tokens":0}
latencies=deque(maxlen=1000);decisions=deque(maxlen=1000);logs=deque(maxlen=1000);sessions={};demo_versions={}
def trace(obj):
    logs.append(obj);logger.info(json.dumps(obj,default=str))
def err(request,code,message,status,retryable=False):
    return JSONResponse(status_code=status,content={"request_id":request.state.rid,"error_code":code,"message":str(message),"retryable":retryable})
@app.middleware("http")
async def request_id(request,call_next):
    request.state.rid=uuid.uuid4().hex
    request.state.session=request.cookies.get("demo_session") or secrets.token_urlsafe(20)
    try:r=await call_next(request)
    except Exception:
        trace({"request_id":request.state.rid,"verdict":"internal_error"})
        return err(request,"INTERNAL_ERROR","Unexpected service error",500,True)
    r.headers["X-Request-ID"]=request.state.rid
    if not request.cookies.get("demo_session") and "set-cookie" not in r.headers:r.set_cookie("demo_session",request.state.session,httponly=True,samesite="lax")
    return r
@app.exception_handler(HTTPException)
async def http_error(req,exc):return err(req,"HTTP_ERROR",exc.detail,exc.status_code,exc.status_code>=500)
@app.exception_handler(RequestValidationError)
async def validation_error(req,exc):return err(req,"VALIDATION_ERROR","Invalid request",422)
def active(req):
    sid=req.cookies.get("demo_session")
    return demo_versions.get(sid,STATE["version"])
@app.get("/healthz")
def health():return {"status":"ok","model_version":STATE["version"],"artifact_readiness":all(v in MODELS for v in ["v1","v2"])}
@app.get("/v1/meta")
def meta(request:Request):
    v=active(request);m=MANIFEST[v]
    return {"git_sha":os.getenv("RENDER_GIT_COMMIT",m["git_sha"]),"model_version":v,"available_model_versions":list(MODELS),"schema_version":"1",
       "feature_list":FEATURES,"threshold_default":m["threshold"],"calibration_method":"platt_sigmoid"}
@app.get("/v1/metrics")
def metrics():
    return {**MET,"rolling_flag_rate":sum(decisions)/max(1,len(decisions)),"training_positive_rate":MANIFEST["v1"]["splits"]["train"]["positives"]/9000,
      "p50_latency_ms":float(np.percentile(latencies,50)) if latencies else 0,"p95_latency_ms":float(np.percentile(latencies,95)) if latencies else 0}
def threshold(v,fp,fn):return cost_threshold(TUNING[v]["y"],TUNING[v]["p"],fp,fn)[0]
@app.get("/v1/threshold")
def thresholds(request:Request,fp:float=500,fn:float=7500):
    try:return {"empirical":threshold(active(request),fp,fn),"bayes":fp/(fp+fn)}
    except ValueError as e:raise HTTPException(422,str(e))
def numeric_json(value):
    if isinstance(value,np.generic):return value.item()
    return value
def infer(frame,v,t):
    artifact=MODELS[v];p=artifact.predict(frame)
    # Batch perturbations evaluated in one model call to avoid repeat preprocessing.
    variants=[]
    for c in FEATURES:
        tmp=frame[FEATURES].copy();tmp[c]=REF["baseline"][c];variants.append(tmp)
    vp=artifact.predict(pd.concat(variants,ignore_index=True)).reshape(len(FEATURES),len(frame))
    delta=p-vp
    result=[]
    for i,(_,row) in enumerate(frame.iterrows()):
        order=np.argsort(-np.abs(delta[:,i]))[:3]
        signals=[{"feature":FEATURES[j],"observed_value":None if pd.isna(row[FEATURES[j]]) else numeric_json(row[FEATURES[j]]),
                  "contribution":float(delta[j,i]),"direction":"increases_risk" if delta[j,i]>=0 else "decreases_risk"} for j in order]
        result.append((float(p[i]),"FLAG" if p[i]>=t else "PASS",signals))
    return result
# Coalesce simultaneous readings into one vectorized inference job per model/threshold.
# Pending lists are event-loop-local; a 2 ms window keeps sparse traffic responsive.
pending={}
async def infer_one(frame,v,t):
    loop=asyncio.get_running_loop()
    key=(loop,v,t)
    future=loop.create_future()
    group=pending.setdefault(key,[])
    group.append((frame,future))
    if len(group)==1:
        async def flush():
            await asyncio.sleep(.002)
            jobs=pending.pop(key)
            try:
                values=await run_in_threadpool(infer,pd.concat([j[0] for j in jobs],ignore_index=True),v,t)
                for (_,f),value in zip(jobs,values):
                    if not f.cancelled():f.set_result([value])
            except Exception as exc:
                for _,f in jobs:
                    if not f.cancelled():f.set_exception(exc)
        asyncio.create_task(flush())
    return await future
async def score(request,frame,fp,fn,batch):
    started=time.perf_counter();v=active(request)
    try:t=threshold(v,fp,fn)
    except ValueError as e:return err(request,"INVALID_COST",str(e),422)
    frame,diag=await run_in_threadpool(validate,frame,REF,True) if batch else validate_single(frame,REF)
    if diag["faults"]:
        MET["quarantined_batch_count"]+=1
        trace({"request_id":request.state.rid,"model_version":v,"decision":"QUARANTINE","latency_ms":(time.perf_counter()-started)*1000,"verdict":diag["verdict"],"generation_mode":"none","faults":diag["faults"]})
        return JSONResponse(status_code=422,content={"request_id":request.state.rid,"error_code":"SCHEMA_PIPELINE_FAULT","message":"Batch quarantined","retryable":False,"diagnostics":diag,"scored_rows":0})
    scored=await run_in_threadpool(infer,frame,v,t) if batch else await infer_one(frame,v,t)
    response=[];session=request.state.session
    for i,(p,d,signals) in enumerate(scored):
        brief=None;calls=0;tok=0
        if d=="FLAG":
            # Bound the entire session's paid/live attempts; batch rows use labeled template.
            if not batch and sessions.get(session,0)<=18:
                if len(sessions)>2000:sessions.clear()
                sessions[session]=sessions.get(session,0)+2
                brief,tok,calls=await triage(signals,p,app.state.provider)
                sessions[session]=max(0,sessions.get(session,0)-2+calls)
            else:brief=fallback(signals,p)
            MET["llm_tokens"]+=tok
            MET["llm_fallback_count"]+=int(brief["generation_mode"]=="fallback_template")
        MET["scored_count"]+=1;MET["flag_count"]+=int(d=="FLAG");decisions.append(int(d=="FLAG"))
        latency=(time.perf_counter()-started)*1000;latencies.append(latency)
        row=frame.iloc[i]
        record={"request_id":request.state.rid,"model_version":v,"decision":d,"latency_ms":latency,"verdict":diag["verdict"],"generation_mode":brief["generation_mode"] if brief else "none",
                "event_id":str(row.event_id),"asset_id":str(row.asset_id),"timestamp":str(row.timestamp),"score":p,"llm_attempts":calls}
        trace(record)
        response.append({"request_id":request.state.rid,"model_version":v,"event_id":str(row.event_id),"probability":p,"decision":d,"top_contributions":signals,"maintenance_brief":brief,"llm_attempts":calls})
    return {"request_id":request.state.rid,"diagnostics":diag,"threshold":t,"scored_rows":len(response),"results":response}
@app.post("/v1/score")
async def single(request:Request,fp:float=500,fn:float=7500):
    try:body=await request.json();frame=body
    except Exception:return err(request,"INVALID_JSON","Provide one JSON reading",400)
    if not isinstance(body,dict):return err(request,"INVALID_JSON","Provide one JSON object",400)
    out=await score(request,frame,fp,fn,False)
    return out if isinstance(out,JSONResponse) else {**out["results"][0],"diagnostics":out["diagnostics"],"threshold":out["threshold"]}
@app.post("/v1/score/batch")
async def batch(request:Request,file:UploadFile=File(...),fp:float=500,fn:float=7500):
    body=await file.read(1_000_001)
    if len(body)>1_000_000:return err(request,"UPLOAD_LIMIT","Maximum 1 MB",413)
    try:frame=await run_in_threadpool(pd.read_csv,io.BytesIO(body))
    except Exception:return err(request,"INVALID_CSV","Unreadable CSV",400)
    if not 1<=len(frame)<=500:return err(request,"ROW_LIMIT","Provide 1 to 500 rows",422)
    return await score(request,frame,fp,fn,True)
def clean_csv(v):
    s=str(v);return "'"+s if s.lstrip().startswith(("=","+","-","@")) else s
@app.get("/v1/export")
def export():
    out=io.StringIO();fields=["request_id","event_id","asset_id","timestamp","model_version","score","decision","latency_ms"]
    writer=csv.DictWriter(out,fieldnames=fields);writer.writeheader()
    for row in list(logs):
        if "score" in row:writer.writerow({k:clean_csv(row.get(k,"")) for k in fields})
    return StreamingResponse(iter([out.getvalue()]),media_type="text/csv",headers={"Content-Disposition":"attachment; filename=predictions.csv"})
@app.post("/v1/admin/rollback")
def rollback(request:Request,version:str="v1",x_admin_token:str|None=Header(None)):
    token=os.getenv("ADMIN_TOKEN")
    if not token or not x_admin_token or not secrets.compare_digest(token,x_admin_token):raise HTTPException(403,"Unauthorized")
    if version not in MODELS:raise HTTPException(422,"Unknown model")
    STATE["version"]=version;trace({"request_id":request.state.rid,"model_version":version,"verdict":"ROLLBACK"})
    return {"model_version":version}
@app.post("/v1/demo/rollback")
def demo_rollback(request:Request,version:str="v1"):
    if version not in MODELS:raise HTTPException(422,"Unknown model")
    sid=request.state.session
    if len(demo_versions)>2000:demo_versions.clear()
    demo_versions[sid]=version
    response=JSONResponse({"model_version":version,"scope":"this demo session only"})
    response.set_cookie("demo_session",sid,httponly=True,samesite="lax")
    return response
@app.get("/v1/preset/{name}")
def preset(name:str):
    if name not in ["healthy","unit_change","seasonal","covariate","low","borderline","high"]:raise HTTPException(404,"Unknown preset")
    if name in ["low","borderline","high"]:
        frame=pd.read_csv(ROOT/"data"/"healthy.csv");p=MODELS["v2"].predict(frame)
        i=int(np.argmin(p)) if name=="low" else int(np.argmax(p)) if name=="high" else int(np.argmin(abs(p-MANIFEST["v2"]["threshold"])))
        return json.loads(frame.iloc[i].to_json())
    return StreamingResponse(iter([(ROOT/"data"/f"{name}.csv").read_text()]),media_type="text/csv")
@app.get("/",response_class=HTMLResponse)
def index():return (ROOT/"docs"/"index.html").read_text()
