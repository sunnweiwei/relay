#!/bin/bash
# Run a harness so that it can write ONLY to its rollout folder and the shared clm context folder
# from INSIDE the MILES container (no apptainer there; unshare works). Everything else stays visible but read-only.
#
#   sandbox_ns.sh <rollout dir> <shared context dir> -- <command> [args...]
#
# New user + mount + PID namespaces:
#   - the rollout folder and the context folder are bound onto themselves (writable), then every other
#     mount under /home and /data is remounted read-only, one by one (a read-only /data alone would not
#     reach the NFS mounts below it); mounts this user cannot enter, and autofs placeholders, are skipped;
#   - private tmpfs on /tmp and /dev/shm; HOME = <rollout>/home;
#   - its own PID namespace: the harness and the model's commands cannot see or kill MILES, Relay, SGLang.
# The network is shared (the harness must reach Relay and the search service on 127.0.0.1).
# Exit code 97: the sandbox could not be set up (the command did not run).
set -euo pipefail
[ $# -ge 4 ] && [ "$3" = "--" ] || { echo "usage: sandbox_ns.sh <rollout> <ctx> -- cmd ..." >&2; exit 97; }
ROLLOUT=$(realpath "$1"); CTX=$(realpath "$2"); shift 3
[ -d "$ROLLOUT" ] && [ -d "$CTX" ] || { echo "sandbox: rollout or context folder missing" >&2; exit 97; }

HELPER="$(dirname "$(realpath "$0")")/ro_mounts.py"
[ -f "$HELPER" ] || { echo "sandbox: ro_mounts.py missing" >&2; exit 97; }

exec unshare --user --map-root-user --mount --pid --fork --mount-proc --propagation private \
  bash -c '
    set -uo pipefail
    R="$1"; CTX="$2"; HELPER="$3"; shift 3
    python3 "$HELPER" ro || exit 97                      # every mount tree under /home and /data: read-only
    for d in "$R" "$CTX"; do mount --bind "$d" "$d" || { echo "sandbox: cannot bind a folder" >&2; exit 97; }; done
    python3 "$HELPER" rw "$R" "$CTX" || exit 97          # only these two binds writable again
    mount -t tmpfs -o size=2g,mode=1777 none /tmp || { echo "sandbox: no private /tmp" >&2; exit 97; }
    [ -d /dev/shm ] && mount -t tmpfs -o size=256m,mode=1777 none /dev/shm 2>/dev/null || true
    export HOME="$R/home"; mkdir -p "$HOME"
    exec "$@"
  ' _ "$ROLLOUT" "$CTX" "$HELPER" "$@"
