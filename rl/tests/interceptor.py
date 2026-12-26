"""Mirror interceptor (prototype): the connection layer takes over the model's edits of the CLM mirror file.

Sits in FRONT of Relay (harness -> interceptor -> Relay -> session server), one instance per trajectory (tenant).
Relay's clm writes the mirror to its own, private `ctx_dir`; the sandbox does NOT have that directory. When a request
arrives, the harness has already run the model's last bash calls in its sandbox (where a mirror path fails or reads
nothing). For each NEW tool call whose command names `ctx_dir`, this module

  1. copies this conversation's mirror files (the paths Relay's guidance names, plus their withheld/ files) into a
     private scratch copy of ctx_dir ("shadow"),
  2. runs the SAME bash text there, with the ctx_dir prefix rewritten to the shadow (variant (c) of the design),
  3. writes changed mirror files back into ctx_dir (atomically) BEFORE the request goes on to Relay, so clm.plan sees
     the edit on this very request, exactly as it would have seen the sandbox's write on a shared disk,
  4. replaces the tool result the harness sent (the sandbox's wrong observation) with the shadow's result, rendered in
     the harness's own observation format; the same replacement is re-applied on every later request (cached by
     tool_call_id), so the history Relay and MILES see stays a stable prefix.

Commands that mix mirror access with other work (a search, a script) are NOT run here (re-running the other part would
repeat its side effects); their observation keeps the sandbox's output plus a note that the edit was not applied.
Only OpenAI Chat tool calls (`tool_calls` + role=tool results) are handled; mini-swe-agent's observation JSON is the
renderer implemented.

SECURITY: step 2 runs model-written bash on the Relay host. This prototype only isolates cwd/HOME/env and the files it
copies; a real deployment must run the shadow in its own namespace sandbox (no network, read-only /, like
adapter/sandbox_ns.sh) -- see REPORT.md.
"""

from __future__ import annotations

import copy
import hashlib
import json
import os
import re
import shutil
import subprocess
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

# How clm.GUIDANCE names the file: "Your conversation is mirrored to `{path}`".
GUIDANCE_PATH = re.compile(r"mirrored to `([^`]+)`")
HEREDOC = re.compile(r"(?<!<)<<(?!<)-?\s*(['\"]?)([A-Za-z_][\w]*)\1")
QUOTED = re.compile(r"'[^']*'|\"(?:[^\"\\]|\\.)*\"")
REDIRECT = re.compile(r"\d*>&\d*|&>>?|\d*[<>]>?")
SEPARATORS = re.compile(r"&&|\|\||[;|\n&]")
# Commands that only read/transform text: a segment starting with one of these may sit next to a mirror access.
TEXT_TOOLS = frozenset("""cat head tail sed grep egrep fgrep awk python python3 echo printf wc cp mv tee true false ls
test [ diff cmp cd pwd sort uniq cut tr nl perl rm touch mkdir stat file realpath readlink basename dirname set export
exit :""".split())
NOT_APPLIED = ("[context manager: this command mixes the context file {path} with other work, so the context file was "
               "NOT touched (it is not reachable from your shell). Edit or read the context file in a bash call of its "
               "own, with nothing else in it.]")

# mini-swe-agent 2.4.6 config/mini.yaml observation_template, with run_mini.py's threshold change (<= limit).
MINI_TEMPLATE = """{%- if output.output | length <= limit -%}
{
  "returncode": {{ output.returncode }},
  "output": {{ output.output | tojson }}
  {%- if output.exception_info %}, "exception_info": {{ output.exception_info | tojson }}{% endif %}
}
{%- else -%}
{
  "returncode": {{ output.returncode }},
  "output_head": {{ output.output[:5000] | tojson }},
  "output_tail": {{ output.output[-5000:] | tojson }},
  "elided_chars": {{ output.output | length - 10000 }},
  "warning": {{ hint | tojson }}
  {%- if output.exception_info %}, "exception_info": {{ output.exception_info | tojson }}{% endif %}
}
{%- endif -%}"""
TOO_LONG_HINT = ("The output of your last command was too long. Try a command that produces less output "
                 "(head/tail/sed for fewer lines, a more selective grep/find, or redirect to a file and search it).")


def render_mini_swe(returncode: int, output: str, exception_info: str = "", limit: int = 60000) -> str:
    from jinja2 import StrictUndefined, Template
    return Template(MINI_TEMPLATE, undefined=StrictUndefined).render(
        output={"returncode": returncode, "output": output, "exception_info": exception_info},
        limit=limit, hint=TOO_LONG_HINT)


def command_hash(cmd: str) -> str:  # = run_mini.command_hash
    return hashlib.sha1(cmd.strip().encode("utf-8")).hexdigest()


@dataclass
class Outcome:
    """What the interceptor did with one tool call (also the edit report the reward code needs)."""
    tool_call_id: str
    command: str
    kind: str                      # "shadow" (run here) | "mixed" (not run, note added) | "stale" (seen too late)
    returncode: int | None = None
    output: str = ""
    changed: list[str] = field(default_factory=list)   # mirror files the command changed (written back)
    observation: str | None = None  # what replaces the harness's tool result

    @property
    def edit(self) -> bool:
        """run_mini's free-turn rule (the authors' ctx_turn_is_free), per call: mirror changed, silent, exit 0."""
        return self.kind == "shadow" and bool(self.changed) and not self.output.strip() and self.returncode == 0

    @property
    def hash(self) -> str:
        return command_hash(self.command)


def strip_heredocs(cmd: str) -> str:
    """The command without heredoc bodies (their lines are data, not commands)."""
    out, lines, i = [], cmd.split("\n"), 0
    while i < len(lines):
        line = lines[i]
        out.append(line)
        for m in HEREDOC.finditer(line):
            end = m.group(2)
            i += 1
            while i < len(lines) and lines[i].strip() != end:
                i += 1
        i += 1
    return "\n".join(out)


OTHER_PATH = re.compile(r"(?:^|[\s'\"=(<>])(?:/(?!dev/null\b)[A-Za-z_.]|~/)")


def is_pure(cmd: str, ctx_dir: str = "") -> bool:
    """Every top-level segment is a text tool, and no path outside ctx_dir is named (so running the whole command again
    has no side effect outside the mirror files, and needs nothing from the sandbox's own files). Heuristic: subshells,
    `$(...)`, functions, aliases and relative paths are not analysed (see REPORT.md)."""
    if OTHER_PATH.search(cmd.replace(ctx_dir, "CTX") if ctx_dir else cmd):
        return False
    flat = REDIRECT.sub(" ", QUOTED.sub("Q", strip_heredocs(cmd)))
    for segment in SEPARATORS.split(flat):
        words = segment.strip().lstrip("({!").split()
        while words and re.match(r"^\w+=", words[0]):  # VAR=value prefixes
            words = words[1:]
        if words and os.path.basename(words[0]) not in TEXT_TOOLS:
            return False
    return True


class MirrorInterceptor:
    def __init__(self, ctx_dir: str, *, render=render_mini_swe, timeout: float = 20.0) -> None:
        self.ctx_dir = str(ctx_dir).rstrip("/")
        self.render, self.timeout = render, timeout
        self.done: dict[str, Outcome] = {}   # tool_call_id -> outcome (per trajectory)
        self.learned: set[str] = set()       # mirror paths Relay's guidance named (seen on Relay's OUTGOING requests)

    def learn(self, forwarded: dict) -> None:
        """Call with the body Relay forwarded upstream: the guidance (and so the mirror path) is added by Relay, so
        the harness's own requests never carry it. A deployment sees it after Relay (in-process, or the proxy slot
        where notes_keeper sits)."""
        self.learned |= self._mirrors(forwarded.get("messages", []))

    # -- request rewriting ------------------------------------------------------------------------------------------
    def process(self, body: dict) -> tuple[dict, list[Outcome]]:
        """An OpenAI Chat request body as the harness sent it -> the body to forward to Relay, and the new outcomes."""
        body = copy.deepcopy(body)
        messages = body.get("messages", [])
        mirrors = self.learned | self._mirrors(messages)
        new: list[Outcome] = []
        last_assistant = max((n for n, m in enumerate(messages) if m.get("role") == "assistant"), default=-1)
        for n, message in enumerate(messages):
            calls = (message.get("tool_calls") or []) if message.get("role") == "assistant" else []
            for call in calls:
                cid, cmd = call.get("id", ""), _command(call)
                if cid in self.done or cmd is None or self.ctx_dir not in cmd:
                    continue
                if n != last_assistant:  # a mirror call we never saw (restart): its moment has passed
                    self.done[cid] = Outcome(cid, cmd, "stale")
                elif not is_pure(cmd, self.ctx_dir):
                    self.done[cid] = Outcome(cid, cmd, "mixed")
                else:
                    self.done[cid] = self._shadow(cid, cmd, mirrors)
                new.append(self.done[cid])
        for message in messages:
            outcome = self.done.get(message.get("tool_call_id", "")) if message.get("role") == "tool" else None
            if outcome is None or outcome.kind == "stale":
                continue
            if outcome.observation is None:  # mixed: the sandbox's output, plus the note (fixed on first sight)
                outcome.observation = f"{_text(message)}\n{NOT_APPLIED.format(path=self.ctx_dir)}"
            message["content"] = outcome.observation
        return body, new

    def _mirrors(self, messages: list[dict]) -> set[str]:
        """The mirror files this conversation may touch: every path Relay's guidance has named (the newest system
        message carries the current one; a renamed file `<name>~<hash>.md` shows up there too)."""
        found = set()
        for m in messages:
            if m.get("role") in ("system", "developer"):
                found.update(p for p in GUIDANCE_PATH.findall(_text(m)) if p.startswith(self.ctx_dir + "/"))
        return found

    # -- the shadow shell -----------------------------------------------------------------------------------------
    def _shadow(self, cid: str, cmd: str, mirrors: set[str]) -> Outcome:
        root = Path(tempfile.mkdtemp(prefix="mirror_shadow_"))
        try:
            shadow, work = root / "ctx", root / "work"
            (shadow / "withheld").mkdir(parents=True)
            work.mkdir()
            copied: dict[str, str] = {}
            real = Path(self.ctx_dir)
            for path in mirrors:
                name = Path(path).name
                if (real / name).is_file():
                    shutil.copy2(real / name, shadow / name)
                    copied[name] = (real / name).read_text(encoding="utf-8")
                for w in (real / "withheld").glob(f"{Path(name).stem}.*"):  # its withheld outputs: read-only data
                    shutil.copy2(w, shadow / "withheld" / w.name)
            text = cmd.replace(self.ctx_dir, str(shadow))
            env = {"PATH": "/usr/bin:/bin:/usr/sbin:/sbin", "HOME": str(work), "LANG": "C.UTF-8", "TMPDIR": str(work)}
            try:
                run = subprocess.run(["bash", "-c", text], cwd=work, env=env, capture_output=True, text=True,
                                     timeout=self.timeout, stdin=subprocess.DEVNULL)
                rc, output, exc = run.returncode, run.stdout + run.stderr, ""
            except subprocess.TimeoutExpired as e:
                rc, output = -1, _decode(e.stdout) + _decode(e.stderr)
                exc = f"timeout after {self.timeout:g} s"
            output = output.replace(str(shadow), self.ctx_dir)  # paths in messages as the model knows them
            changed = []
            for name, before in copied.items():  # write back what changed (a partial edit too, as a shared disk would)
                after = (shadow / name).read_text(encoding="utf-8") if (shadow / name).is_file() else ""
                if after != before:
                    tmp = real / f".{name}.mirror_tmp"
                    tmp.write_text(after, encoding="utf-8")
                    tmp.chmod(0o600)
                    tmp.replace(real / name)
                    changed.append(f"{self.ctx_dir}/{name}")
            outcome = Outcome(cid, cmd, "shadow", rc, output, changed)
            outcome.observation = self.render(rc, output, exc)
            return outcome
        finally:
            shutil.rmtree(root, ignore_errors=True)

    def report(self) -> dict:
        """Per trajectory, what run_mini's TurnCountingAgent derives today from the sandbox file (edit calls)."""
        return {"edit_hashes": [o.hash for o in self.done.values() if o.edit],
                "calls": [{"id": o.tool_call_id, "kind": o.kind, "edit": o.edit, "rc": o.returncode,
                           "changed": o.changed} for o in self.done.values()]}


def _command(call: dict) -> str | None:
    try:
        args = json.loads((call.get("function") or {}).get("arguments") or "")
    except (TypeError, ValueError):
        return None
    return str(args["command"]) if isinstance(args, dict) and "command" in args else None


def _text(message: dict) -> str:
    content = message.get("content")
    if isinstance(content, list):
        return "".join(p.get("text", "") for p in content if isinstance(p, dict))
    return content or ""


def _decode(raw) -> str:
    return raw.decode("utf-8", "replace") if isinstance(raw, bytes) else (raw or "")
