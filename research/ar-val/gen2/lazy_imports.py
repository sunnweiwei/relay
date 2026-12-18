"""Hidden tests that import, at module level, a name the session's starting code does not have (a private helper a
later commit added, or an export of an ungraded ticket): without it the whole file fails to collect and every
ticket's tests in it error. Such imports become guarded, so that only the tests that use the name fail.
Run inside the task's image with the starting code on PYTHONPATH:
python3 lazy_imports.py TASK_DIR [--src-root .] [--apply]"""
import argparse, ast, importlib, os, sys
from pathlib import Path

p = argparse.ArgumentParser()
p.add_argument("task", type=Path)
p.add_argument("--src-root", default=".")
p.add_argument("--apply", action="store_true")
a = p.parse_args()
sys.path.insert(0, str(a.task / "environment/app" / a.src_root))


def missing(module: str, name: str) -> bool:
    try:
        m = importlib.import_module(module)
    except Exception:
        return False  # (a module the start lacks entirely: the ticket asks for it; leave it)
    if hasattr(m, name):
        return False
    try:
        importlib.import_module(f"{module}.{name}")
        return False
    except Exception:
        return True


total = 0
for f in sorted((a.task / "tests/hidden").rglob("*.py")):
    src = f.read_text()
    tree = ast.parse(src)
    lines = src.splitlines(keepends=True)
    edits = []
    for node in tree.body:
        if isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
            gone = [al for al in node.names if missing(node.module, al.name)]
            if not gone:
                continue
            keep = [al for al in node.names if al not in gone]
            indent = " " * node.col_offset
            new = ""
            if keep:
                new += f"{indent}from {node.module} import " + ", ".join(
                    al.name + (f" as {al.asname}" if al.asname else "") for al in keep) + "\n"
            for al in gone:
                local = al.asname or al.name
                new += (f"{indent}try:  # (added by a later change: only the tests that use it fail without it)\n"
                        f"{indent}    from {node.module} import {al.name}" + (f" as {al.asname}" if al.asname else "") +
                        f"\n{indent}except ImportError:\n{indent}    {local} = None\n")
            edits.append((node.lineno, node.end_lineno, new))
            print(f"{f.relative_to(a.task)}:{node.lineno}: from {node.module} import " + ", ".join(al.name for al in gone))
    total += len(edits)
    if a.apply and edits:
        for start, end, new in sorted(edits, reverse=True):
            lines[start - 1:end] = [new]
        f.write_text("".join(lines))
print(f"{total} guarded" if a.apply else f"{total} found")
