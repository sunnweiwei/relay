# Database migrations on-call - process graded (interactive)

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


Messages may bundle several consecutive updates, in order (separated by `---`), and end with one or more questions about the state after them: answer every question in the message.
## Turn protocol (IMPORTANT)

Messages arrive ONE AT A TIME: you receive the next message only when you end your turn. Do everything the current message
needs first; then end your turn with a short reply. Do not wait for the next message inside your turn: it cannot arrive
until your turn has ended.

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
