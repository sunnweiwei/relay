"""One line per ar-val cell of a run root: state, reward, stream progress, model requests, 429 waits.
python3 status.py [ROOT]"""
import glob, json, os, re, sys
root = sys.argv[1] if len(sys.argv) > 1 else "/usr0/home/weiweis/marl-root/ar-val/runs/v1"
rows = []
for d in sorted(glob.glob(f"{root}/*/*/*")):
    if not os.path.isdir(d) or "/aside" in d:
        continue
    run, arm, task = d.split("/")[-3:]
    res = glob.glob(f"{d}/jobs/*/*__*/result.json") + glob.glob(f"{d}/**/result.json", recursive=True)
    trial = [r for r in res if "__" in os.path.basename(os.path.dirname(r))]
    reward = exc = None
    if trial:
        r = json.load(open(trial[0]))
        reward = ((r.get("verifier_result") or {}).get("rewards") or {}).get("reward")
        exc = (r.get("exception_info") or {}).get("exception_type")
    st = glob.glob(f"{d}/jobs/*/*__*/private/interactive_stream.json")
    prog = ""
    if st:
        s = json.load(open(st[0]))
        prog = f"ops {s.get('n_ops_delivered')}/{s.get('n_ops_total')}" + (f" end={s.get('terminated_by')}" if s.get("terminated_by") else "")
    logs = glob.glob(f"{d}/relay/relay.log") + glob.glob(f"{d}/**/relay.log", recursive=True)
    req = w429 = 0
    for f in set(logs):
        t = open(f, errors="replace").read()
        req += len(re.findall(r"POST https://chatgpt.com/backend-api/codex/responses", t))
        w429 += sum(int(x) for x in re.findall(r"sending again in (\d+)", t))
    state = "done" if trial and (reward is not None or exc) else "running"
    rows.append(f"{run:14} {arm:16} {task:32} {state:8} reward={reward} exc={exc} {prog} req={req} wait429={w429}s")
print("\n".join(rows))
