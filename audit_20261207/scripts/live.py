"""Upload images to the live backend. Usage: live.py list.json out.jsonl"""
import json, sys, time, subprocess
from concurrent.futures import ThreadPoolExecutor
from common import MODELS
URL = "https://chart-check-backend-427936234454.europe-west1.run.app/predict?model="
items = json.load(open(sys.argv[1]))
done = set()
try:
    done = {(r["id"], r["model"]) for r in map(json.loads, open(sys.argv[2])) if "response" in r}
except FileNotFoundError:
    pass

def call(job):
    it, model = job
    err = None
    for attempt in range(4):
        ext = it["path"].rsplit(".", 1)[-1]
        p = subprocess.run(["curl", "-s", "-m", "180", "-w", "\n%{http_code}", "--form-string", "x=0",
                            "-F", f'file=@"{it["path"]}";filename=chart.{ext}', URL + model], capture_output=True, text=True)
        body, _, code = p.stdout.rpartition("\n")
        if code == "200":
            d = json.loads(body)
            d.pop("disclaimer", None)
            return {"id": it["id"], "model": model, "response": d}
        err = f"{code} {body[:300]}"
        if code.startswith("4") and code != "429":
            break
        time.sleep(5 * (attempt + 1))
    return {"id": it["id"], "model": model, "error": err}

with open(sys.argv[2], "a") as f, ThreadPoolExecutor(3) as ex:
    for model in MODELS:
        jobs = [(i, model) for i in items if (i["id"], model) not in done]
        for n, r in enumerate(ex.map(call, jobs), 1):
            f.write(json.dumps(r) + "\n"); f.flush()
            if n % 100 == 0: print(model, n, flush=True)
        print("done", model, flush=True)
