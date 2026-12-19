#!/bin/bash
# ar-val stream cells (P4, repo sessions): the v4 ContextBench driver and image, 128K window (CB_BUDGET), effort medium,
# login RUN_LOGIN (its refresh token voided by the driver), tasks from CB_TASKS. run-stream.sh NAME [--arms ...] [--tasks ...]
B=/usr0/home/weiweis/marl-root/relay-evals-2026-11
S=${RELAY_SNAPSHOT:-$B/relay-arval7}
[ -f "$S/COMMIT" ] || { echo "no snapshot at $S"; exit 1; }
if [ -d /usr1/data/weiweis/relay ]; then AUTH=$HOME/${RUN_LOGIN:?RUN_LOGIN}.json; KEYS=/usr1/data/weiweis/tmp/harness-review-1101/secrets/openrouter.env
else AUTH=$B/secrets/login-voided.json; KEYS=$B/secrets/openrouter.env; fi
export TYPESAFE_API_KEY="$(grep '^OPENROUTER_API_KEY=' $KEYS | cut -d= -f2-)"
exec docker run --rm --name "arval-cb-$1" --network host --user "$(id -u):$(id -g)" --group-add "$(stat -c %g /var/run/docker.sock)" \
  -e HOME=/tmp -e TMPDIR=/tmp -e TYPESAFE_API_KEY -e CB_EFFORT=${CB_EFFORT:-medium} -e CB_BUDGET=${CB_BUDGET:-131072} -e CB_NATURAL_TURNS=${CB_NATURAL_TURNS:-1} -e CB_APP_SERVER=${CB_APP_SERVER:-1} -e CB_CUSTOM_STRATEGY -e RELAY_REPO_HOST=$S -e PATH="$B/bin:/usr/local/bin:/usr/bin:/bin" \
  -e TIKTOKEN_CACHE_DIR=$B/tiktoken-cache -v /var/run/docker.sock:/var/run/docker.sock -v "$S:/relay:ro" -v "$B:$B" -v /usr0/home/weiweis/marl-root/ar-val:/usr0/home/weiweis/marl-root/ar-val \
  -v "$AUTH:/auth/login.json:ro" -w /relay relay-cb:1 \
  python /relay/evals/context_bench.py --tasks-dir $CB_TASKS --skills $B/CB/clm_exp/skills --model gpt-6-luna --auth /auth/login.json \
  --codex $B/codex-0.167.0 --out "/usr0/home/weiweis/marl-root/ar-val/runs/${RUN_VERSION:-v1}/$1" "${@:2}"
