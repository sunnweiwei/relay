"""Every Harbor-run cell (tb science pb lhtb) that ended with an exception, scored or not, per queue, slice and kind of
exception (its message's first words), so that a run the harness or the chain cut short is not read as the agent's
result.  audit_errors.py [queue ...]"""

import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def kind(message: str) -> str:
    for pattern, name in (("API key is missing", "opencode: no login"), ("ECONNRESET", "claude: connection dropped"),
                          ("rate limit", "rate limited"), ("exit 124", "stopped at its time (exit 124)"),
                          ("exit 1)", "exit 1"), ("timed out after", "timed out"), ("Docker compose", "compose failed"),
                          ("RewardFile", "no reward file")):
        if pattern.lower() in message.lower():
            return name
    return re.sub(r"\s+", " ", message)[:50]


def main() -> None:
    queues = sys.argv[1:] or sorted(p.name for p in ROOT.iterdir() if p.is_dir() and "-gpt-" in p.name)
    for queue in queues:
        rows: dict[str, Counter] = defaultdict(Counter)
        for result in sorted((ROOT / queue).glob("*/*/*/*/jobs/*/*/result.json")):
            if ".failed-" in str(result):
                continue
            data = json.loads(result.read_text())
            info = data.get("exception_info") or {}
            if not info.get("exception_type"):
                continue
            reward = ((data.get("verifier_result") or {}).get("rewards") or {}).get("reward")
            slice_ = result.relative_to(ROOT / queue).parts[0]
            rows[slice_][(info["exception_type"], kind(str(info.get("exception_message") or "")),
                          "scored" if reward is not None else "unscored")] += 1
        if rows:
            print(f"== {queue}")
            for slice_, counts in sorted(rows.items()):
                for (exc, what, scored), n in counts.most_common():
                    print(f"  {slice_:9} {n:3}  {exc} / {what} / {scored}")


if __name__ == "__main__":
    main()
