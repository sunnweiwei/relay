"""The test queues' quota monitor: every 2 minutes each login's weekly use (read-only, refresh_auth.py --no-refresh);
at or past its stop line PAUSE-test-<login> is written (testq.py starts no new cell; running ones go on), below it the
file goes; name@host: the file on that host (its queues run there). quota.py name[@host]=path:stop ...  (log: test-v1/quota.log)"""

import re
import subprocess
import sys
import time
from pathlib import Path

B = Path("/usr0/home/weiweis/marl-root/relay-evals-2026-11")
READ = "/usr1/data/weiweis/marl-coach/orchestrator/refresh_auth.py"
logins = [(spec.split("=")[0], *spec.split("=", 1)[1].rsplit(":", 1)) for spec in sys.argv[1:]]
while True:
    for name, path, stop in logins:
        out = subprocess.run(["python3", READ, path, "--no-refresh"], capture_output=True, text=True, timeout=120,
                             env={"TMPDIR": "/usr0/home/weiweis/marl-root/tmp", "PATH": "/usr/bin:/bin"}).stdout
        used = re.search(r"primary: (\d+)% used", out)
        login, _, host = name.partition("@")
        pause = B / f"PAUSE-test-{login}"
        paused = bool(used and int(used.group(1)) >= int(stop))
        if host:
            subprocess.run(["ssh", "-o", "BatchMode=yes", host, f"echo {used.group(1)} > {pause}" if paused else f"rm -f {pause}"],
                           capture_output=True, timeout=60) if used else None
        elif paused:
            pause.write_text(used.group(1))
        elif used:
            pause.unlink(missing_ok=True)
        with open(B / "test-v1/quota.log", "a") as log:
            log.write(f"{time.strftime('%m-%d %H:%M')} {name} {used.group(1) if used else '?'}% stop {stop}"
                      f"{' PAUSED' if paused else ''}\n")
    time.sleep(120)
