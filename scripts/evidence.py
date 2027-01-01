import asyncio,json,os,time,statistics
import httpx,numpy as np
from maintenance.api import app,MET,logs,STATE,sessions
from maintenance.data import ROOT
from maintenance.model import save_json
from maintenance.triage import NOTE, ACTIONS
async def main():
    os.environ["ADMIN_TOKEN"]="offline-test-only"
    async def invalid(prompt):
        return json.dumps({"priority":"P1","summary":"made up","top_risk_signals":[{"feature":"imaginary_sensor","observed_value":10,"direction":"increases_risk"}],"recommended_actions":["Inspect"],"uncertainty_note":"test","generation_mode":"live_llm"}),0
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app),base_url="http://offline") as c:
        high=(await c.get("/v1/preset/high")).json()
        before=MET["scored_count"]
        r=await c.post("/v1/score/batch",files={"file":("fault.csv",(ROOT/"data"/"unit_change.csv").read_bytes(),"text/csv")})
        assert r.status_code==422 and r.json()["scored_rows"]==0 and MET["scored_count"]==before
        drill1={"response":r.json(),"scored_count_unchanged":True,"trace":logs[-1]}
        app.state.provider=invalid
        r=await c.post("/v1/score",json=high);j=r.json();assert j["maintenance_brief"]["generation_mode"]=="fallback_template" and j["llm_attempts"]==2
        invalid_trace=logs[-1].copy()
        async def timeout(prompt):raise TimeoutError("simulated timeout")
        app.state.provider=timeout
        r=await c.post("/v1/score",json=high);assert r.json()["maintenance_brief"]["generation_mode"]=="fallback_template"
        timeout_trace=logs[-1].copy()
        before_version=(await c.get("/v1/meta")).json()["model_version"]
        r=await c.post("/v1/admin/rollback?version=v1",headers={"X-Admin-Token":"offline-test-only"});assert r.status_code==200
        after=(await c.get("/v1/meta")).json()["model_version"];score=(await c.post("/v1/score",json=high)).json();assert after==score["model_version"]=="v1"
        drill2={"invented_feature_retry":invalid_trace,"timeout_fallback":timeout_trace,"before":before_version,"after":after,"scoring_version":score["model_version"]}
        save_json("failure_drill.json",{"unit_change":drill1,"llm_and_rollback":drill2})
        save_json("sample_trace.json",invalid_trace)
        await c.post("/v1/admin/rollback?version=v2",headers={"X-Admin-Token":"offline-test-only"})
        # Prewarm and test a mix of LOW and HIGH inputs; mock all external LLM calls.
        async def valid_mock(prompt):
            obj=json.loads(prompt)
            return json.dumps({"priority":"P2","summary":obj["summary"],"top_risk_signals":obj["signals"],"recommended_actions":[ACTIONS[0]],"uncertainty_note":NOTE,"generation_mode":"live_llm"}),0
        app.state.provider=valid_mock
        sessions.clear()
        low=(await c.get("/v1/preset/low")).json()
        await c.post("/v1/score",json=low)
        async def hit(i):
            start=time.perf_counter();r=await c.post("/v1/score",json=high if i%3==0 else low);return (time.perf_counter()-start)*1000,r.status_code
        jitter=[];running=True
        async def heartbeat():
            while running:
                before=time.perf_counter();await asyncio.sleep(.01)
                jitter.append(max(0,(time.perf_counter()-before-.01)*1000))
        heartbeat_task=asyncio.create_task(heartbeat())
        start=time.perf_counter();res=await asyncio.gather(*(hit(i) for i in range(30)));elapsed=time.perf_counter()-start
        running=False;await heartbeat_task
        ms=[x[0] for x in res];errors=sum(x[1]!=200 for x in res)
        out={"concurrency":30,"requests":30,"throughput_per_second":30/elapsed,"p50_ms":float(np.percentile(ms,50)),
             "p95_ms":float(np.percentile(ms,95)),"p99_ms":float(np.percentile(ms,99)),"errors":errors,"event_loop_heartbeat_ticks":len(jitter),"event_loop_max_jitter_ms":max(jitter,default=0),
             "slo_pass":bool(errors==0 and np.percentile(ms,95)<=300),"method":"HTTP ASGI transport; real FastAPI handlers, 10 high and 20 low preset requests, mocked LLM, local machine"}
        save_json("load_results.json",out);print(json.dumps(out,indent=2))
        app.state.provider=None
if __name__=="__main__":asyncio.run(main())
