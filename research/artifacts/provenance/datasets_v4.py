"""The v4 Harbor datasets, built once on sf and copied to sa and sd as they are.

tb       TB 4.0's tasks of the evaluation but ctr-optimization (its grading window is 4.2-4.8 h of real time),
         their stated time the agent's real one (owner, 2026-11-09: 7200 s)
science  the six TB-Science tasks, likewise
pb       the ten ProgramBench tasks with the official baseline's prompt (mini-swe-agent's programbench.yaml, its
         rules and task; its command-format sections are mini-swe-agent's own), its 6 h wall time, its container
         (20 CPUs, 60 GB) and no network for the agent
"""
import re, shutil, sys
from pathlib import Path
import yaml

B = Path("/usr0/home/weiweis/marl-root/relay-evals-2026-11")
OUT = B / "datasets-v4"
TB = Path("/usr1/data/weiweis/tmp/claude-25738/-usr1-data-weiweis/8f2e0fa1-902c-5be2-99a4-0d9a5c60527c/scratchpad/tb4/terminal-bench")
MSA = Path("/usr1/data/weiweis/tmp/pb-official/msa")  # SWE-agent/mini-swe-agent at 04d809c
TB_TASKS = "cumulative-layout-shift distributed-dedup ks-solver-cpp kv-live-surgery live-database-cutover".split()
SECONDS = 7200


def copy(source: Path, dest: Path) -> None:
    shutil.copytree(source, dest, symlinks=True)
    text = (dest / "instruction.md").read_text()
    told = "You have 28800 seconds to complete this task."
    assert text.count(told) == 1, dest
    (dest / "instruction.md").write_text(text.replace(told, f"You have {SECONDS} seconds to complete this task."))


def pb_instruction() -> str:
    agent = yaml.safe_load((MSA / "src/minisweagent/config/benchmarks/programbench.yaml").read_text())["agent"]
    rules = agent["system_template"].split("\n", 1)[1].lstrip("\n")  # (less "You are a helpful assistant that can interact with a computer.")
    task = agent["instance_template"].split("## Command Execution Rules")[0].rstrip() + "\n"
    assert "{{" not in rules + task and "You do NOT have access to the internet." in task
    return rules.rstrip() + "\n\n" + task


PB_TOML = """schema_version = "1.1"

[task]
name = "programbench/{task}"

[agent]
timeout_sec = 21600.0
user = "agent"
network_mode = "no-network"

[verifier]
timeout_sec = 600.0

[environment]
build_timeout_sec = 600.0
cpus = 20
memory_mb = 61440
"""

if __name__ == "__main__":
    if OUT.exists():
        sys.exit(f"{OUT} exists")
    for task in TB_TASKS:
        copy(TB / task, OUT / "tb" / task)
    for source in sorted((B / "tb-science-flat").iterdir()):
        copy(source, OUT / "science" / source.name)
    instruction = pb_instruction()
    for source in sorted((B / "pb-tasks").iterdir()):
        dest = OUT / "pb" / source.name
        shutil.copytree(source, dest)
        (dest / "task.toml").write_text(PB_TOML.format(task=source.name))
        (dest / "instruction.md").write_text(instruction)
    print("built", OUT)
