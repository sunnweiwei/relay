"""Re-derive every schema-migrations answer from the stream's text alone (SQL parsed from the messages; the generator's
state is not used) and compare with gold.json. python3 schema_migrations_solve.py TASK_DIR..."""
import json, re, sys
from pathlib import Path

ADD = re.compile(r"ALTER TABLE (\w+) ADD COLUMN (\w+) (\S+?)( NOT NULL)?(?: DEFAULT (.+?))?;$")


def solve(chunks):
    tables, indexes, where, applied, answers = {}, {}, {}, [], {}
    dropped = {}  # (migration, table, column) -> labels the drop took away

    def run(line, mid, up):
        if m := ADD.match(line):
            t, c, typ, nn, d = m.groups()
            tables[t][c] = [typ, bool(nn), d]
            labs = [f"{mid} {t}.{c}"] if up else dropped.pop((mid, t, c), [])
            for lab in labs:
                where[lab] = (t, c)
        elif m := re.match(r"ALTER TABLE (\w+) DROP COLUMN (\w+);$", line):
            t, c = m.groups()
            del tables[t][c]
            labs = [k for k, v in where.items() if v == (t, c)]
            if up:
                dropped[(mid, t, c)] = labs
            for k in labs:
                where[k] = None
        elif m := re.match(r"ALTER TABLE (\w+) RENAME COLUMN (\w+) TO (\w+);$", line):
            t, a, b = m.groups()
            tables[t] = {(b if k == a else k): v for k, v in tables[t].items()}
            for d in (where, indexes):
                for k, v in d.items():
                    if v == (t, a):
                        d[k] = (t, b)
        elif m := re.match(r"ALTER TABLE (\w+) RENAME TO (\w+);$", line):
            a, b = m.groups()
            tables[b] = tables.pop(a)
            for d in (where, indexes):
                for k, v in d.items():
                    if v and v[0] == a:
                        d[k] = (b, v[1])
        elif m := re.match(r"ALTER TABLE (\w+) ALTER COLUMN (\w+) TYPE (\S+);$", line):
            tables[m[1]][m[2]][0] = m[3]
        elif m := re.match(r"ALTER TABLE (\w+) ALTER COLUMN (\w+) SET DEFAULT (.+);$", line):
            tables[m[1]][m[2]][2] = m[3]
        elif m := re.match(r"ALTER TABLE (\w+) ALTER COLUMN (\w+) DROP DEFAULT;$", line):
            tables[m[1]][m[2]][2] = None
        elif m := re.match(r"ALTER TABLE (\w+) ALTER COLUMN (\w+) (SET|DROP) NOT NULL;$", line):
            tables[m[1]][m[2]][1] = m[3] == "SET"
        elif m := re.match(r"CREATE INDEX (\w+) ON (\w+) \((\w+)\);$", line):
            indexes[m[1]] = (m[2], m[3])
        elif m := re.match(r"DROP INDEX (\w+);$", line):
            del indexes[m[1]]
        elif line.strip():
            raise ValueError(line)

    for ch in chunks:
        body, h = ch["body"], ch["header"]
        if h == "schema":
            sql = body.split("```sql\n")[1].split("```")[0]
            for t, cols in re.findall(r"CREATE TABLE (\w+) \(\n(.*?)\n\);", sql, re.S):
                tables[t] = {}
                for line in cols.splitlines():
                    m = re.match(r"\s+(\w+) (\S+?)( NOT NULL)?(?: DEFAULT (.+?))?(?: PRIMARY KEY)?,?$", line)
                    tables[t][m[1]] = [m[2], bool(m[3]), m[4]]
            for name, t, c in re.findall(r"CREATE INDEX (\w+) ON (\w+) \((\w+)\);", sql):
                indexes[name] = (t, c)
        elif h.startswith("migrations"):
            for mid, name, up, down in re.findall(r"-- migrations/(\d{4})_(\w+)\.sql.*?\n```sql\n-- \+migrate Up\n(.*?)\n\n"
                                                  r"-- \+migrate Down\n(.*?)\n```", body, re.S):
                for line in up.splitlines():
                    run(line, mid, True)
                applied.append((mid, down.splitlines()))
        elif h == "rollback":
            for mid in re.findall(r"Rolled back (\d{4})_", body):
                top, down = applied.pop()
                assert top == mid, (top, mid)
                for line in down:
                    run(line, mid, False)
        elif h.startswith("question "):
            qid = h.split()[1]
            if m := re.search(r"definition of column `(\w+)` in table `(\w+)`", body):
                c, t = m.groups()
                col = tables.get(t, {}).get(c)
                answers[qid] = f"{t}.{c}=" + (f"{col[0]},{'not null' if col[1] else 'null'},{col[2] or 'none'}" if col else "absent") + ";"
            elif m := re.search(r"migration (\d{4}) added a column `(\w+)` to `(\w+)`", body):
                mid, c, t = m.groups()
                loc = where.get(f"{mid} {t}.{c}")
                answers[qid] = f"{mid}={loc[0] + '.' + loc[1] if loc else 'gone'};"
            elif m := re.search(r"which indexes exist on table `(\w+)`", body):
                t = m[1]
                answers[qid] = f"{t}.indexes={','.join(sorted(i for i, v in indexes.items() if v[0] == t)) or 'none'};"
            elif m := re.search(r"how many columns \(including `id`\) does table `(\w+)`", body):
                answers[qid] = f"{m[1]}.columns={len(tables[m[1]])};"
            elif "newest one currently applied" in body:
                answers[qid] = f"head={applied[-1][0] if applied else 'none'};"
    return answers


if __name__ == "__main__":
    bad = 0
    for d in map(Path, sys.argv[1:]):
        chunks = [json.loads(l) for l in open(d / "environment/stream/chunks.jsonl")]
        gold = {q["key"]: q["value"] for q in json.load(open(d / "tests/gold.json"))["queries"]}
        got = solve(chunks)
        wrong = {q: (gold[q], got.get(q)) for q in gold if got.get(q) != gold[q]}
        bad += len(wrong)
        print(f"{d.name}: {len(gold)} questions, {len(gold) - len(wrong)} re-derived equal", wrong or "")
    sys.exit(1 if bad else 0)
