import unittest,os,json,asyncio
import numpy as np,pandas as pd,httpx,joblib
from maintenance.data import ROOT,FEATURES,LEAK,TARGET,split
from maintenance.model import model_path,load_json,cost_threshold
from maintenance.contract import validate,psi
from maintenance.api import app,REF,STATE,clean_csv,MET
from maintenance.triage import parse,fallback
class Integrity(unittest.TestCase):
    def test_splits_leakage(self):
        df=pd.read_csv(ROOT/"data"/"readings.csv");parts=split(df)
        self.assertEqual([len(x) for x in parts],[9000,2700,2700,3600])
        self.assertTrue(.02<=df[TARGET].mean()<=.04)
        self.assertNotIn(LEAK,FEATURES);self.assertNotIn(TARGET,FEATURES)
        self.assertLessEqual((ROOT/"data"/"readings.csv").stat().st_size,5_000_000)
        for v in ("v1","v2"):
            m=joblib.load(model_path(v));self.assertEqual(m.features,FEATURES)
            self.assertNotIn(LEAK,m.pipeline.named_steps["preprocess"].feature_names_in_)
            f=parts[-1].iloc[:12];a=m.predict(f);b=np.array([m.predict(f.iloc[[i]])[0] for i in range(len(f))])
            self.assertLessEqual(abs(a-b).max(),1e-6)
    def test_regression_gates(self):
        r=load_json("eval_results.json")
        for v in ("v1","v2"):
            self.assertGreaterEqual(r[v]["pr_auc"],.24);self.assertLessEqual(r[v]["brier_after"],.036)
            self.assertLessEqual(r[v]["parity_error"],1e-6)
        self.assertGreater(r["leakage_demo"]["test_pr_auc"],r["v1"]["pr_auc"])
    def test_threshold(self):
        t,c=cost_threshold([0,1],[.1,.9],500,7500);self.assertEqual(t,.9);self.assertEqual(c,0)
        with self.assertRaises(ValueError):cost_threshold([0,1],[.1,.9],0,10)
    def test_drift(self):
        for name,expected in [("healthy","HEALTHY"),("unit_change","SCHEMA_PIPELINE_FAULT"),("seasonal","COVARIATE_OR_SEASONAL_DRIFT"),("covariate","COVARIATE_OR_SEASONAL_DRIFT")]:
            f=pd.read_csv(ROOT/"data"/f"{name}.csv");self.assertEqual(validate(f,REF)[1]["verdict"],expected,name)
        self.assertTrue(np.isfinite(psi(np.ones(10),np.zeros(10))))
    def test_contract_edges(self):
        f=pd.read_csv(ROOT/"data"/"healthy.csv")
        for col,value in [("runtime_hours_7d",169),("vibration_rms_mm_s",-1),("bearing_temp_c","oops")]:
            g=f.copy();g[col]=g[col].astype(object);g.loc[0,col]=value;self.assertIn(col,validate(g,REF)[1]["faults"])
        g=f.copy();g["vibration_rms_mm_s"]/=25.4;self.assertIn("vibration_rms_mm_s",validate(g,REF)[1]["faults"])
    def test_csv_injection(self):
        for v in ("=HYPERLINK()","+cmd","-3","@x","  =x"):self.assertTrue(clean_csv(v).startswith("'"))
        self.assertEqual(clean_csv("A101"),"A101")
class API(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        STATE["version"]="v2";os.environ["ADMIN_TOKEN"]="test-token";app.state.provider=None
        self.c=httpx.AsyncClient(transport=httpx.ASGITransport(app=app),base_url="http://test")
    async def asyncTearDown(self):await self.c.aclose()
    async def test_rollback(self):
        c=self.c;self.assertEqual((await c.post("/v1/admin/rollback")).status_code,403)
        self.assertEqual((await c.post("/v1/admin/rollback",headers={"X-Admin-Token":"test-token"})).status_code,200)
        self.assertEqual((await c.get("/v1/meta")).json()["model_version"],"v1")
        high=(await c.get("/v1/preset/high")).json()
        self.assertEqual((await c.post("/v1/score",json=high)).json()["model_version"],"v1")
    async def test_demo_isolated(self):
        await self.c.post("/v1/demo/rollback?version=v1")
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app),base_url="http://test") as other:
            self.assertEqual((await self.c.get("/v1/meta")).json()["model_version"],"v1")
            self.assertEqual((await other.get("/v1/meta")).json()["model_version"],"v2")
    async def test_quarantine(self):
        before=MET["scored_count"]
        r=await self.c.post("/v1/score/batch",files={"file":("x.csv",(ROOT/"data"/"unit_change.csv").read_bytes())})
        self.assertEqual(r.status_code,422);self.assertEqual(r.json()["scored_rows"],0);self.assertEqual(before,MET["scored_count"])
    async def test_llm_retry_and_pass(self):
        calls=[]
        async def bad(prompt):calls.append(prompt);return '{"unknown":1}',0
        app.state.provider=bad
        high=(await self.c.get("/v1/preset/high")).json();low=(await self.c.get("/v1/preset/low")).json()
        r=await self.c.post("/v1/score",json=high);j=r.json();self.assertEqual(r.status_code,200)
        self.assertEqual(j["maintenance_brief"]["generation_mode"],"fallback_template")
        self.assertEqual(j["llm_attempts"],2);self.assertIn("Validation error",calls[1])
        r=await self.c.post("/v1/score",json=low);self.assertEqual(r.json()["decision"],"PASS");self.assertEqual(len(calls),2)
if __name__=="__main__":unittest.main()
