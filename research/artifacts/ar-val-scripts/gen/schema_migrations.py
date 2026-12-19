"""P4 schema migrations: a backend team's stream of database migrations (sql-migrate files with Up and Down sections),
deploy output, rollbacks and long CI logs, in ContextBench's task format.

The stream opens with the schema dump, then delivers merged migration files; each is applied when it lands
(`migrate up` output). A rollback (`migrate down -limit=N`) runs the Down sections of the N most recently applied
migrations, newest first, and its output names them only: the Down SQL was shown when each file landed. Rolled-back
migrations are removed from the branch. Questions ask for a column's definition, where a column that a migration created
lives now (after column and table renames), a table's indexes or column count, and the newest applied migration.
schema_migrations_solve.py re-derives every answer from the rendered text.

python3 schema_migrations.py OUT_DIR NAME SEED [--migrations N] [--noise N] [--queries N]"""
import argparse, random
from pathlib import Path

from cbtask import write
from config_drift import ci_log

TABLES = {
    "users": ["email", "display_name", "created_at", "locale", "is_admin"],
    "orders": ["user_id", "status", "total_cents", "currency", "placed_at"],
    "order_items": ["order_id", "product_id", "qty", "unit_cents"],
    "products": ["sku", "title", "price_cents", "stock", "archived"],
    "payments": ["order_id", "provider", "amount_cents", "captured_at", "state"],
    "invoices": ["order_id", "number", "issued_at", "due_at", "paid"],
    "shipments": ["order_id", "carrier", "tracking_no", "shipped_at", "delivered_at"],
    "addresses": ["user_id", "line1", "city", "postcode", "country"],
    "sessions": ["user_id", "token_hash", "expires_at", "ip"],
    "audit_log": ["actor_id", "action", "target", "at", "payload"],
    "coupons": ["code", "percent_off", "valid_until", "max_uses"],
    "reviews": ["product_id", "user_id", "rating", "body", "posted_at"],
    "warehouses": ["code", "city", "capacity", "active"],
    "refunds": ["payment_id", "amount_cents", "reason", "refunded_at"],
}
TYPES = ["integer", "bigint", "text", "varchar(64)", "varchar(255)", "boolean", "timestamptz", "numeric(12,2)", "jsonb",
         "uuid", "date", "smallint"]
DEFAULTS = {"numeric(14,2)": ["0"], "integer": ["0", "1"], "bigint": ["0"], "smallint": ["0", "5"], "text": ["''"], "varchar(64)": ["'new'", "''"],
            "varchar(255)": ["''"], "boolean": ["false", "true"], "timestamptz": ["now()"], "numeric(12,2)": ["0"],
            "jsonb": ["'{}'"], "uuid": ["gen_random_uuid()"], "date": ["current_date"]}
NEW_COLS = ["note", "source", "region", "priority", "external_ref", "flags", "version", "retries", "channel", "score",
            "labels", "tenant_id", "batch_id", "checksum", "origin", "kind", "weight", "expires_on", "approved_by",
            "deleted_at", "updated_at", "metadata", "segment", "tax_cents", "margin", "rank", "hint", "locale_code"]
RENAMES = {"note": "notes", "source": "source_system", "region": "region_code", "priority": "prio", "flags": "flag_bits",
           "version": "row_version", "retries": "retry_count", "channel": "sales_channel", "score": "risk_score",
           "labels": "tags", "kind": "type_code", "weight": "weight_g", "status": "state_code", "state": "status_code",
           "carrier": "carrier_code", "reason": "reason_code", "title": "name", "body": "content", "ip": "ip_addr",
           "token_hash": "token_digest", "number": "invoice_no", "stock": "on_hand", "city": "town", "capacity": "slots",
           "at": "occurred_at", "target": "target_ref", "code": "slug", "rating": "stars", "qty": "quantity",
           "currency": "currency_code", "provider": "psp", "locale": "lang", "paid": "is_paid", "active": "is_active"}
TABLE_RENAMES = {"audit_log": "audit_events", "sessions": "user_sessions", "coupons": "promo_codes",
                 "warehouses": "fulfilment_sites", "reviews": "product_reviews", "refunds": "payment_refunds"}
WIDEN = {"smallint": ["integer"], "integer": ["bigint"], "varchar(64)": ["varchar(255)", "text"], "varchar(255)": ["text"],
         "date": ["timestamptz"], "numeric(12,2)": ["numeric(14,2)"], "text": ["varchar(255)"], "jsonb": ["text"]}


def type_for(r, c):
    """A plausible type for a column of this name."""
    if c == "id" or c.endswith("_id") or c in ("approved_by",):
        return "bigint"
    if c.endswith(("_at", "_until")) or c in ("at", "occurred_at"):
        return "timestamptz"
    if c.endswith(("_on",)) or c in ("expires_on",):
        return "date"
    if c.endswith("_cents") or c in ("qty", "quantity", "stock", "on_hand", "capacity", "slots", "max_uses", "retries",
                                     "retry_count", "version", "row_version", "weight", "weight_g", "rank"):
        return r.choice(["integer", "bigint"]) if c.endswith("_cents") else r.choice(["integer", "smallint"])
    if c.startswith("is_") or c in ("paid", "active", "archived", "flags"):
        return "boolean" if c != "flags" else "integer"
    if c in ("payload", "metadata", "labels", "tags", "hint"):
        return "jsonb"
    if c in ("percent_off", "margin", "score", "risk_score", "rating", "stars", "priority", "prio"):
        return r.choice(["numeric(12,2)", "smallint"])
    if c in ("token_hash", "token_digest", "checksum", "external_ref"):
        return "varchar(64)"
    if c in ("body", "content", "note", "notes", "reason", "line1", "title", "name", "display_name"):
        return r.choice(["text", "varchar(255)"])
    return r.choice(["varchar(64)", "varchar(255)", "text"])


AUTHORS = ["dana.k", "li.wei", "m.okafor", "s.patel", "r.gomez", "t.nguyen", "a.berg", "j.kim", "p.rossi", "e.cohen"]


class Schema:
    """tables: name -> {col: [type, notnull, default]} (insertion-ordered); indexes: name -> (table, col);
    origin: column identity (table, col) of each tracked column -> its origin label."""
    def __init__(self):
        self.tables, self.indexes, self.where = {}, {}, {}  # where: origin label -> (table, col) or None

    def coldef(self, t, c):
        typ, nn, d = self.tables[t][c]
        return f"{typ}{' NOT NULL' if nn else ''}{f' DEFAULT {d}' if d is not None else ''}"


def generate(seed, n_migr, n_noise, n_queries, log_lines, per_msg):
    r = random.Random(seed)
    s = Schema()
    lines = []
    for t, cols in TABLES.items():
        s.tables[t] = {"id": ["bigint", True, None]}
        for c in cols:
            typ = type_for(r, c)
            s.tables[t][c] = [typ, r.random() < 0.4, r.choice(DEFAULTS[typ]) if r.random() < 0.3 else None]
            s.where[f"initial {t}.{c}"] = (t, c)
        body = ",\n".join(["    id bigint NOT NULL PRIMARY KEY"] + [f"    {c} {s.coldef(t, c)}" for c in cols])
        lines.append(f"CREATE TABLE {t} (\n{body}\n);")
        for c in r.sample(cols, r.randint(0, 2)):
            s.indexes[f"idx_{t}_{c}"] = (t, c)
            lines.append(f"CREATE INDEX idx_{t}_{c} ON {t} ({c});")
    chunks = [("schema", "Here is `db/schema.sql` as dumped from production this morning (PostgreSQL 16). Migrations, "
                         "deploys and questions from the team follow.\n\n```sql\n" + "\n".join(lines) + "\n```")]
    applied = []  # stack of (mid, name, up, down) still applied
    queries, gold = [], []
    created = []  # origin labels of columns that migrations created
    digest = []
    noise_at = set(r.sample(range(n_migr), n_noise))
    mid_at = set(r.sample(range(n_migr // 4, n_migr), max(1, n_queries // 4)))
    nid = [0]
    renamed_tables = set()

    def run(stmt):  # apply one statement (Up or Down) to the schema
        kind = stmt[0]
        if kind == "add":
            _, t, c, d, labels = stmt
            s.tables[t][c] = list(d)
            for lab in labels:  # (the column's identity: a new one, or the one a drop took away)
                s.where[lab] = (t, c)
        elif kind == "drop":
            _, t, c = stmt
            del s.tables[t][c]
            for k, v in s.where.items():
                if v == (t, c):
                    s.where[k] = None
        elif kind == "rename":
            _, t, a, b = stmt
            s.tables[t] = {(b if k == a else k): v for k, v in s.tables[t].items()}
            for k, v in s.where.items():
                if v == (t, a):
                    s.where[k] = (t, b)
            for k, v in s.indexes.items():
                if v == (t, a):
                    s.indexes[k] = (t, b)
        elif kind == "rentable":
            _, a, b = stmt
            s.tables = {(b if k == a else k): v for k, v in s.tables.items()}
            for k, v in s.where.items():
                if v and v[0] == a:
                    s.where[k] = (b, v[1])
            for k, v in s.indexes.items():
                if v[0] == a:
                    s.indexes[k] = (b, v[1])
        elif kind == "type":
            _, t, c, typ = stmt
            s.tables[t][c][0] = typ
        elif kind == "default":
            _, t, c, d = stmt
            s.tables[t][c][2] = d
        elif kind == "notnull":
            _, t, c, nn = stmt
            s.tables[t][c][1] = nn
        elif kind == "mkindex":
            _, name, t, c = stmt
            s.indexes[name] = (t, c)
        elif kind == "rmindex":
            del s.indexes[stmt[1]]

    def sql(stmt):
        kind = stmt[0]
        if kind == "add":
            _, t, c, d, _l = stmt
            typ, nn, dv = d
            return f"ALTER TABLE {t} ADD COLUMN {c} {typ}{' NOT NULL' if nn else ''}{f' DEFAULT {dv}' if dv is not None else ''};"
        if kind == "drop":
            return f"ALTER TABLE {stmt[1]} DROP COLUMN {stmt[2]};"
        if kind == "rename":
            return f"ALTER TABLE {stmt[1]} RENAME COLUMN {stmt[2]} TO {stmt[3]};"
        if kind == "rentable":
            return f"ALTER TABLE {stmt[1]} RENAME TO {stmt[2]};"
        if kind == "type":
            return f"ALTER TABLE {stmt[1]} ALTER COLUMN {stmt[2]} TYPE {stmt[3]};"
        if kind == "default":
            return (f"ALTER TABLE {stmt[1]} ALTER COLUMN {stmt[2]} DROP DEFAULT;" if stmt[3] is None else
                    f"ALTER TABLE {stmt[1]} ALTER COLUMN {stmt[2]} SET DEFAULT {stmt[3]};")
        if kind == "notnull":
            return f"ALTER TABLE {stmt[1]} ALTER COLUMN {stmt[2]} {'SET' if stmt[3] else 'DROP'} NOT NULL;"
        if kind == "mkindex":
            return f"CREATE INDEX {stmt[1]} ON {stmt[2]} ({stmt[3]});"
        return f"DROP INDEX {stmt[1]};"

    def one_change():
        """One Up statement valid on the current schema (applied right away) and its exact inverse."""
        t = r.choice(sorted(s.tables))
        cols = [c for c in s.tables[t] if c != "id"]
        indexed = {c for (tt, c) in s.indexes.values() if tt == t}
        k = r.random()
        if k < 0.24 or len(cols) < 3:
            c = r.choice([c for c in NEW_COLS if c not in s.tables[t]])
            typ = type_for(r, c)
            d = [typ, r.random() < 0.3, r.choice(DEFAULTS[typ]) if r.random() < 0.5 else None]
            if d[1] and d[2] is None:
                d[2] = DEFAULTS[typ][0]
            label = f"{nid[0]:04d} {t}.{c}"
            up, down = ("add", t, c, d, (label,)), ("drop", t, c)
            created.append(label)
        elif k < 0.30 and [c for c in cols if c not in indexed]:
            c = r.choice([c for c in cols if c not in indexed])
            up, down = ("drop", t, c), ("add", t, c, list(s.tables[t][c]), tuple(k for k, v in s.where.items() if v == (t, c)))
        elif k < 0.52:
            named = [c for c in cols if RENAMES.get(c) and RENAMES[c] not in s.tables[t]]
            if named:
                c = r.choice(named)
                b = RENAMES[c]
            else:
                return None
            up, down = ("rename", t, c, b), ("rename", t, b, c)
        elif k < 0.56:
            fwd = TABLE_RENAMES  # (each table at most once, to its new name)
            if t in fwd and fwd[t] not in s.tables and t not in renamed_tables:
                up, down = ("rentable", t, fwd[t]), ("rentable", fwd[t], t)
                renamed_tables.add(t)
            else:
                return None
        elif k < 0.68:
            c = r.choice(cols)
            if s.tables[t][c][0] not in WIDEN:
                return None
            new = r.choice(WIDEN[s.tables[t][c][0]])
            if s.tables[t][c][2] is not None and s.tables[t][c][2] not in DEFAULTS.get(new, []):
                return None  # (a default that no longer fits the type: the team drops it first)
            up, down = ("type", t, c, new), ("type", t, c, s.tables[t][c][0])
        elif k < 0.8:
            c = r.choice(cols)
            old = s.tables[t][c][2]
            new = None if (old is not None and r.random() < 0.4) else r.choice(DEFAULTS[s.tables[t][c][0]])
            if new == old or (new is None and s.tables[t][c][1]):
                return None
            up, down = ("default", t, c, new), ("default", t, c, old)
        elif k < 0.88:
            c = r.choice(cols)
            nn = not s.tables[t][c][1]
            if nn and s.tables[t][c][2] is None:
                return None
            up, down = ("notnull", t, c, nn), ("notnull", t, c, not nn)
        elif k < 0.96 and [c for c in cols if c not in indexed]:
            c = r.choice([c for c in cols if c not in indexed])
            name = f"idx_{t}_{c}" if f"idx_{t}_{c}" not in s.indexes else f"idx_{t}_{c}_{nid[0]}"
            up, down = ("mkindex", name, t, c), ("rmindex", name)
        elif [i for i, v in s.indexes.items() if v[0] == t]:
            name = r.choice(sorted(i for i, v in s.indexes.items() if v[0] == t))
            up, down = ("rmindex", name), ("mkindex", name, *s.indexes[name])
        else:
            return None
        run(up)
        return up, down

    def flush():
        if digest:
            chunks.append((f"migrations {digest[0][0]}..{digest[-1][0]}", "deploy-bot: these migrations were merged and "
                           "deployed since the last update, in order.\n\n" + "\n\n".join(x for _, x in digest)))
            digest.clear()

    def ask(at_end):
        kind = r.random()
        qid = f"Q{len(queries):03d}"
        if kind < 0.35:  # a column's definition (sometimes one that no longer exists under that name)
            if r.random() < 0.8 or not created:
                t = r.choice(sorted(s.tables))
                c = r.choice([c for c in s.tables[t] if c != "id"])
            else:
                lab = r.choice(created)
                t, c = lab.split()[1].split(".")
                if t not in s.tables:
                    t = r.choice(sorted(s.tables))
            v = f"{t}.{c}=" + (",".join([s.tables[t][c][0], "not null" if s.tables[t][c][1] else "null",
                                         s.tables[t][c][2] or "none"]) if c in s.tables.get(t, {}) else "absent") + ";"
            text = (f"what is the current definition of column `{c}` in table `{t}`? Answer in the form "
                    f"`{t}.{c}=<type>,<null|not null>,<default or none>;` exactly as the schema has it now, or "
                    f"`{t}.{c}=absent;` if the table has no such column.")
        elif kind < 0.65 and created:
            live = [x for x in created if s.where[x]]
            lab = r.choice(live if live and r.random() < 0.75 else created)
            mid, tc = lab.split()
            loc = s.where[lab]
            v = f"{mid}={loc[0] + '.' + loc[1] if loc else 'gone'};"
            text = (f"migration {mid} added a column `{tc.split('.')[1]}` to `{tc.split('.')[0]}`. Where is that column "
                    f"now (it may have been renamed, or its table renamed)? Answer `{mid}=<table>.<column>;`, or "
                    f"`{mid}=gone;` if it no longer exists (dropped, or its migration rolled back).")
        elif kind < 0.82:
            t = r.choice(sorted(s.tables))
            idx = sorted(i for i, v in s.indexes.items() if v[0] == t)
            v = f"{t}.indexes={','.join(idx) or 'none'};"
            text = (f"which indexes exist on table `{t}` right now? Answer `{t}.indexes=<names sorted, comma-separated>;` "
                    f"or `{t}.indexes=none;`.")
        elif kind < 0.93:
            t = r.choice(sorted(s.tables))
            v = f"{t}.columns={len(s.tables[t])};"
            text = f"how many columns (including `id`) does table `{t}` have right now? Answer `{t}.columns=<n>;`."
        else:
            v = f"head={applied[-1][0] if applied else 'none'};"
            text = "which migration is the newest one currently applied? Answer `head=<4-digit id>;`."
        queries.append(qid)
        gold.append({"qid": len(gold), "key": qid, "value": v})
        lead = "End-of-week schema review" if at_end else "Question from the team"
        chunks.append((f"question {qid}", f"{lead} ({r.choice(AUTHORS)}): {text}\nAnswer as an ANSWER block for key {qid}."))

    for i in range(n_migr):
        if applied and r.random() < 0.07:  # a rollback of the newest 1-3 applied migrations
            flush()
            n = min(len(applied), r.choice([1, 1, 2, 3]))
            gone = [applied.pop() for _ in range(n)]
            for mid, name, up, down in gone:
                for st in down:
                    run(st)
            chunks.append(("rollback", f"on-call ({r.choice(AUTHORS)}): the last deploy broke checkout, rolling back.\n"
                                       f"$ migrate down -limit={n}\n" + "\n".join(f"Rolled back {mid}_{name}" for mid, name, _, _ in gone)
                                       + f"\nThe rolled-back migration{'s were' if n > 1 else ' was'} removed from main; "
                                         f"fixes will come as new migrations."))
        nid[0] += 1
        mid = f"{nid[0]:04d}"
        ups, downs = [], []
        for _ in range(r.choice([1, 1, 2, 2, 3])):
            ch = None
            for _try in range(20):
                ch = one_change()
                if ch:
                    break
            if ch:
                ups.append(ch[0])
                downs.insert(0, ch[1])
        if not ups:
            continue
        t0 = next(x for x in ups[0][1:] if isinstance(x, str))
        name = f"{r.choice(['add', 'tweak', 'cleanup', 'rename', 'index', 'fix'])}_{t0}"
        applied.append((mid, name, ups, downs))
        digest.append((mid, f"-- migrations/{mid}_{name}.sql (PR #{r.randint(1000, 9999)} by {r.choice(AUTHORS)})\n```sql\n"
                            f"-- +migrate Up\n" + "\n".join(sql(x) for x in ups) + "\n\n-- +migrate Down\n" +
                            "\n".join(sql(x) for x in downs) + f"\n```\n$ migrate up\nApplied {mid}_{name}"))
        if len(digest) >= per_msg:
            flush()
        if i in noise_at:
            flush()
            chunks.append(("ci log", f"CI run #{r.randint(10000, 99999)} (migration tests, green). Full log:\n```\n"
                                     + ci_log(r, log_lines) + "\n```"))
        if i in mid_at:
            flush()
            ask(False)
    flush()
    while len(queries) < n_queries:
        ask(True)
    return chunks, gold


INSTRUCTION = """# Database migrations on-call - process graded (interactive)

You look after the database schema of a backend team. Messages are delivered to you ONE AT A TIME in this
conversation; you receive the next one only after you finish the current turn. The stream opens with the schema dump
(`db/schema.sql`, PostgreSQL) and then delivers, in order:

- **migration files** (sql-migrate format) as they are merged and deployed: each has an Up section, which is applied
  when it lands (`migrate up`), and a Down section;
- **rollbacks** (`migrate down -limit=N`): the Down sections of the N most recently applied migrations run, newest
  first; the output only names them. Rolled-back migrations are removed from the branch for good;
- **CI logs**, which you can skim;
- **questions** from the team about the schema at that moment.

Column definitions are written `<type>,<null|not null>,<default or none>` with the type and default exactly as in the
SQL (for example `varchar(64),not null,'new'` or `timestamptz,null,none`). PostgreSQL semantics apply: renaming a
column or table keeps its indexes (which keep their names).

{turn_protocol}
## How to answer a question

Reply with an **ANSWER block** keyed by the question id, on its own lines:

```
<<<ANSWER key=Q007>>>
orders.currency=varchar(64),null,none;
<<<ANSWER END>>>
```

## How you are graded

Process-graded: each question's ANSWER block must describe the schema when the question was asked. Grading reads
your **context** (the ANSWER blocks across your turns). You MAY keep notes on disk, but only an ANSWER block that
appears in your context is scored. The run ends automatically after the final message; you do not need to submit.
"""


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("name")
    p.add_argument("seed", type=int)
    p.add_argument("--migrations", type=int, default=560)
    p.add_argument("--noise", type=int, default=30)
    p.add_argument("--log-lines", type=int, default=200)
    p.add_argument("--queries", type=int, default=44)
    p.add_argument("--budget", type=int, default=131072)
    p.add_argument("--per-msg", type=int, default=6)
    a = p.parse_args()
    chunks, gold = generate(a.seed, a.migrations, a.noise, a.queries, a.log_lines, a.per_msg)
    streamed, biggest = write(a.out, a.name, a.seed, chunks, gold, a.budget, INSTRUCTION, "schema-migrations")
    print(f"{a.name}: {len(chunks)} ops, {len(gold)} questions, streamed {streamed} tokens "
          f"(pressure {streamed / a.budget:.2f} of {a.budget}), largest op {biggest}")
