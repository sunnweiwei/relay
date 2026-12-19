"""Record a stream task's identity the way ContextBench's driver checks it (op count, canonical sha256, path) in its
task.toml, and for tasks built from a Dockerfile copy the stream into the image's work directory.
python3 stream_identity.py TASK_DIR..."""
import hashlib, json, re, sys
from pathlib import Path


def canonical_sha256(records):  # (contextbench.harbor.turn_source.canonical_sha256)
    return hashlib.sha256("\n".join(json.dumps(dict(r), sort_keys=True) for r in records).encode("utf-8")).hexdigest()


def fix(d: Path, path: str = "/app/stream/chunks.jsonl"):
    records = [json.loads(l) for l in open(d / "environment/stream/chunks.jsonl") if l.strip()]
    toml = (d / "task.toml").read_text()
    toml = re.sub(r"\n\[environment\.env\]\n(?:[A-Z_]+ = .*\n?)*", "\n", toml).rstrip() + "\n"
    toml += (f'\n[environment.env]\nCONTEXTBENCH_STREAM_COUNT = "{len(records)}"\n'
             f'CONTEXTBENCH_STREAM_SHA256 = "{canonical_sha256(records)}"\nCONTEXTBENCH_STREAM_PATH = "{path}"\n')
    (d / "task.toml").write_text(toml)
    docker = d / "environment/Dockerfile"
    if docker.exists() and " stream/ /" not in docker.read_text():
        docker.write_text(docker.read_text().rstrip() + "\nCOPY stream/ /app/stream/\n")


if __name__ == "__main__":
    for d in map(Path, sys.argv[1:]):
        fix(d)
        print(d.name, "ok")
