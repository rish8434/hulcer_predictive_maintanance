"""Switch the active deployed process through the protected admin endpoint."""
import argparse,os,httpx
def main():
    p=argparse.ArgumentParser();p.add_argument("version",choices=["v1","v2"]);p.add_argument("--url",default="http://127.0.0.1:8000");args=p.parse_args()
    token=os.environ.get("ADMIN_TOKEN")
    if not token:raise SystemExit("Set ADMIN_TOKEN in your shell; never commit it.")
    response=httpx.post(args.url+"/v1/admin/rollback",params={"version":args.version},headers={"X-Admin-Token":token},timeout=10)
    response.raise_for_status();print(response.json())
if __name__=="__main__":main()
