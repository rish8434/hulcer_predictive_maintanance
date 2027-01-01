"""Strict, bounded Gemini triage. No external request without an API key."""
import os,json,asyncio,re
from typing import Literal
from pydantic import BaseModel, ConfigDict
import httpx

class Signal(BaseModel):
    model_config=ConfigDict(extra="forbid",strict=True)
    feature:str
    observed_value: float|int|str|None
    direction:Literal["increases_risk","decreases_risk"]
class MaintenanceBrief(BaseModel):
    model_config=ConfigDict(extra="forbid",strict=True)
    priority:Literal["P1","P2","P3"]
    summary:str
    top_risk_signals:list[Signal]
    recommended_actions:list[str]
    uncertainty_note:str
    generation_mode:Literal["live_llm","fallback_template"]
ACTIONS=["Inspect the asset at the next planned stop.","Review recent sensor and maintenance history.","Escalate to a technician for verification."]
NOTE="Risk is advisory; failure labels may arrive up to 14 days later."
def canonical_summary(signals):
    names=", ".join(s["feature"] for s in signals)
    return f"The model identified {names} as local risk signals. Review these measurements before scheduling maintenance."
def fallback(signals,p):
    clean=[{k:s[k] for k in ("feature","observed_value","direction")} for s in signals]
    return MaintenanceBrief(priority="P1" if p>=.2 else "P2",summary=canonical_summary(clean),top_risk_signals=[Signal(**x) for x in clean],
        recommended_actions=ACTIONS[:2],uncertainty_note=NOTE,generation_mode="fallback_template").model_dump()
def parse(raw,signals):
    raw=re.sub(r"^\s*```(?:json)?\s*|\s*```\s*$","",raw.strip())
    obj=MaintenanceBrief.model_validate_json(raw);allowed={s["feature"]:s for s in signals}
    if obj.generation_mode!="live_llm" or not obj.top_risk_signals:raise ValueError("expected live_llm and signals")
    seen=set()
    for s in obj.top_risk_signals:
        if s.feature not in allowed or s.feature in seen:raise ValueError("invented or duplicate feature")
        actual=allowed[s.feature]
        if s.observed_value!=actual["observed_value"] or s.direction!=actual["direction"]:raise ValueError("signal mismatch")
        seen.add(s.feature)
    # Fixed grounded summary grammar and allow-list prevent unsupported factual claims.
    if obj.summary!=canonical_summary([s.model_dump() for s in obj.top_risk_signals]):raise ValueError("summary not grounded")
    if any(x not in ACTIONS for x in obj.recommended_actions) or not obj.recommended_actions:raise ValueError("unsupported action")
    if obj.uncertainty_note!=NOTE:raise ValueError("uncertainty note mismatch")
    return obj.model_dump()
async def gemini(prompt):
    key=os.getenv("GEMINI_API_KEY"); model=os.getenv("GEMINI_MODEL","gemini-3.5-flash-lite")
    if not key:raise RuntimeError("offline")
    async with httpx.AsyncClient(timeout=12) as client:
        res=await client.post(f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent",headers={"x-goog-api-key":key},
            json={"contents":[{"parts":[{"text":prompt}]}],"generationConfig":{"responseMimeType":"application/json","maxOutputTokens":512}})
        res.raise_for_status();payload=res.json()
        return payload["candidates"][0]["content"]["parts"][0]["text"],payload.get("usageMetadata",{}).get("totalTokenCount",0)
async def triage(signals,p,provider=None):
    use=provider or gemini
    if provider is None and not os.getenv("GEMINI_API_KEY"):return fallback(signals,p),0,0
    clean=[{k:s[k] for k in ("feature","observed_value","direction")} for s in signals]
    prompt=json.dumps({"instruction":"Return exact MaintenanceBrief JSON. Copy signals exactly, use provided summary and allowed actions; choose priority. No extra keys.",
      "schema":MaintenanceBrief.model_json_schema(),"signals":clean,"summary":canonical_summary(clean),"actions":ACTIONS,"note":NOTE,"generation_mode":"live_llm","probability":p})
    total=0;attempts=0
    try:
        async with asyncio.timeout(15):
            for i in range(2):
                attempts+=1
                try:
                    raw,tokens=await use(prompt);total+=tokens
                    return parse(raw,signals),total,attempts
                except (ValueError,KeyError,TypeError) as exc:
                    prompt+="\nValidation error: "+str(exc)[:250]+". Correct JSON."
                    if i==0:await asyncio.sleep(.1)
                except (httpx.HTTPError,TimeoutError,RuntimeError):break
    except TimeoutError:pass
    return fallback(signals,p),total,attempts
