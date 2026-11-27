r"""CLE-Lite through Relay: a stream of office tasks, Codex solving them inside the task container.

    python evals/cle.py --catalog DIR --slug gpt-6-luna --codex-binary PATH [--window 100000000]

CLE-Lite (Continual Learning Exam Lite) is a separate private repository, not part of Relay. It runs
20 role-play office tasks back to back. A task has five levels, t1..t5; a level is cleared only when
every one of its rubric checks passes, and a failed level ends that task, so the later levels are
never reached. Under trial 2 a failed submission is told the names of the rubric categories it missed
and gets exactly one resubmission. The solver is Codex CLI 0.160 running inside each task's Harbor
0.22 container; its thread and its /app/cle-memory directory are carried from one task to the next,
which is the continual part. A separate judge model grades the frozen submission; the judge is not
Relay's concern. Relay, when a strategy is selected, runs inside that same container and manages the
solver's context (runtime/cle_relay.py there; see evals/cle_agent.py here for why it is in-container
and what the adapter does).

This script builds the one artefact a run needs from this side: a Codex model catalog that lifts
Codex's own compaction out of reach, so that an arm measures Relay's strategy and nothing else.

An arm is one `./run_stream.sh` invocation in CLE-Lite. With no strategy argument there is no Relay
at all and Codex compacts itself; with a strategy name, Relay is installed in each container and runs
that strategy:

    ./run_stream.sh 2 stream-lite20.json                                    # plain Codex
    ./run_stream.sh 2 stream-lite20.json clm '{"clm_budget":120000}'        # Relay's clm
    ./run_stream.sh 2 stream-lite20.json compaction '{"compact_threshold":120000}'

The fourth argument is merged last into Relay's settings.json, so it can set any Relay key. The
solver model is CLE_SOLVER_MODEL (default gpt-6-luna) and the catalog this script writes is picked up
through CLE_RELAY_CATALOG, which defaults to CLE-Lite/codex_model_catalog.json:

    CLE_SOLVER_MODEL=gpt-6-sol CLE_RELAY_CATALOG=$PWD/codex_model_catalog.json \
        ./run_stream.sh 2 stream-lite20.json clm '{"clm_budget":120000}'

Setting a run up from scratch, in order.

First, install the adapter into CLE-Lite, since nothing below has any effect without it: put
evals/cle_agent.py's body there as runtime/cle_relay.py and make the four harness edits listed in
that file under "Wiring it into the harness". Skip this and `./run_stream.sh ... clm` runs plain
Codex with no Relay and no error to tell you so.

Second, build the wheel in this repository, because the task container has no internet and installs
from local wheels only:

    relay_build=$(mktemp -d)
    python -m pip wheel . -w "$relay_build" --no-deps
    python -m pip download "$relay_build"/relay-*.whl --only-binary=:all: \
        --python-version 312 --platform manylinux_2_17_x86_64 -d CLE-Lite/relay-wheels

Use a fresh wheel directory. The local wheel is the requirement given to pip, so the index supplies
its dependencies, and the adapter installs that wheel by filename. Target options describe the task
image's Linux architecture and CPython 3.12, independent of the host used to gather the wheels.
On a host without index access, copy the complete directory from a machine that can gather it.

Third, build the catalog for the solver model you are about to run:

    CODEX=CLE-Lite/.cle-tools/lib/node_modules/@openai/codex/node_modules/@openai/codex-linux-x64
    python evals/cle.py --catalog CLE-Lite --slug gpt-6-luna \
        --codex-binary $CODEX/vendor/x86_64-unknown-linux-musl/bin/codex

and then launch the arm. The script reads the catalog entry Codex has compiled into its own binary
and overwrites only context_window and max_context_window, so the instructions, reasoning defaults
and everything else Codex would have used for that model are the ones that ship.

How a run is scored. CLE's own metric is completion: levels cleared / (5 x tasks in the list). It is
brutal, because one failed check costs the rest of the task, and it sits at exactly zero for long
stretches of a stream. CLE-Lite's make_curves.py therefore also plots `soft`, the best share of a
level's checks met so far summed over levels, over the same denominator, which moves while completion
is still flat. Both are drawn against elapsed hours and against spend, since a stream is one clock.
Tokens are recorded per role: `solver` from Codex's own rollout records (de-duplicated by response id,
because each task's rollout carries the earlier tasks' records), `summarizer` from Relay's
events.jsonl summary_usage, which is Relay's own compaction traffic that the agent's rollout never
sees, and `judge`. The judge's cost is deliberately not charged to the method; the summarizer's is.

The gotchas that actually bit.

The catalog must contain the model being run. Codex compacts at 90% of the context window it believes
in, and for a slug it does not know it assumes 272,000 and clamps config values to that, which puts
its trigger at 244,800 tokens. CLE-Lite's shipped codex_model_catalog.json holds one entry,
gpt-6-luna. Hand that catalog to a run whose solver is gpt-6-sol and Codex finds no entry for the
model it is running, falls back to 272k, and compacts at 244,800 behind Relay's back: the arm then
measures Relay and Codex compaction together and is not a clean result. Rebuild the catalog with this
script for every solver model. The adapter checks this before a run starts (check_catalog() in
evals/cle_agent.py) and refuses rather than producing a contaminated arm, but a run launched
without that check shows the trap as `compacted` events in the Codex rollout of a run that was
supposed to leave compaction to Relay.

Without a catalog at all, Relay's own threshold has to stay below 244,800 or Codex fires first and
Relay never sees a context long enough to act on.

A strategy left unset means Relay is not installed in the container at all, not installed and idle.
A plain arm is therefore a genuine no-Relay baseline, but it is also not a control for Relay's
install and startup cost.

Everything here shares one API key limited to 50 RPM, so run few arms at once; the observed symptom
of too much concurrency is requests blocking until they pass the gateway's ~180 s read timeout, not
a clean rate-limit error.

Results live under /ram/tmp/cle-results/<name>/, which is tmpfs: a reboot or a cleanup wipes a
finished run, curves and all. Copy a run off /ram before you rely on it. (The single-task entry
point, run_008_relay.sh, writes to CLE-Lite/results/ instead, which is not tmpfs.)

What has actually been run here, honestly. No Relay strategy has yet completed the twenty-task
stream. On 2026-11-05 clm ran a two-task stream (008 then 019) at trial 2 to completion and cleared
no level at all, completion 0/10; single-task smoke runs of compaction, clm and folding were made
the same day, of which only folding got through all five levels, failing each. On 2026-11-06 a
compaction arm on gpt-6-luna reached 7 of 20 tasks before being stopped. Both the two-task clm
stream and that compaction arm kept their results on tmpfs and lost them to a reboot, so only
hand-noted scores survive. clm on gpt-6-sol was started on 2026-11-27 and stopped within minutes,
before any task produced a result, and it would have hit the catalog-slug trap above. prolong and
the remaining strategies have never been run here. The only twenty-task streams that have completed
are plain arms with no Relay at all: gpt-6-sol over the full twenty, and a gpt-6-luna arm stopped at
9 of 20.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

WINDOW = 100_000_000  # far past anything a run reaches, so Codex's 90% trigger is unreachable
SLUG_KEY = re.compile(rb'"slug"\s*:\s*"([A-Za-z0-9._-]+)"')


def entry_at(blob: bytes, key: int) -> dict | None:
    """The JSON object whose `"slug"` key starts at `key`, or None if that is not one.

    Codex's catalog is compiled into the binary as JSON text. Walk back to the `{` that opens the
    object, then forward counting braces, skipping anything inside a string literal so that a brace
    in an instructions field does not end the object early.
    """

    start = blob.rfind(b"{", 0, key)
    if start < 0:
        return None
    depth, index, in_string, escaped = 0, start, False, False
    while index < len(blob):
        char = blob[index : index + 1]
        if in_string:
            if escaped:
                escaped = False
            elif char == b"\\":
                escaped = True
            elif char == b'"':
                in_string = False
        elif char == b'"':
            in_string = True
        elif char == b"{":
            depth += 1
        elif char == b"}":
            depth -= 1
            if depth == 0:
                try:
                    return json.loads(blob[start : index + 1].decode("utf-8"))
                except (UnicodeDecodeError, ValueError):
                    return None
        index += 1
    return None


def catalog_entry(blob: bytes, slug: str) -> dict:
    """Codex's own catalog entry for `slug`, as the binary carries it."""

    wanted = slug.encode()
    for match in SLUG_KEY.finditer(blob):
        if match.group(1) != wanted:
            continue
        entry = entry_at(blob, match.start())
        if isinstance(entry, dict) and entry.get("slug") == slug and "context_window" in entry:
            return entry
    known = sorted({m.group(1).decode() for m in SLUG_KEY.finditer(blob)})
    raise SystemExit(f"No catalog entry for {slug!r} in this Codex binary. It knows: {', '.join(known) or '(none)'}")


def build(binary: Path, slug: str, window: int, out: Path) -> Path:
    entry = catalog_entry(binary.read_bytes(), slug)
    entry["context_window"] = entry["max_context_window"] = window
    out.mkdir(parents=True, exist_ok=True)
    path = out / "codex_model_catalog.json"
    path.write_text(json.dumps({"models": [entry]}, indent=2) + "\n")
    print(f"{path}: {slug}, context window {window:,} ({len(entry)} fields)")
    return path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--catalog", type=Path, required=True, help="write codex_model_catalog.json here")
    parser.add_argument("--slug", required=True, help="the solver model, as CLE_SOLVER_MODEL names it")
    parser.add_argument("--codex-binary", type=Path, required=True, help="the Codex CLI's vendored binary")
    parser.add_argument("--window", type=int, default=WINDOW)
    options = parser.parse_args()
    if not options.codex_binary.is_file():
        raise SystemExit(f"No Codex binary at {options.codex_binary}")
    build(options.codex_binary, options.slug, options.window, options.catalog)
    return 0


if __name__ == "__main__":
    sys.exit(main())
