# Production on-call - process graded (interactive)

You are on call for a platform of services. Messages are delivered to you ONE AT A TIME in this conversation; you
receive the next one only after you finish the current turn. The day's production logs arrive in 10-minute batches
from the log shipper, in order, as logfmt lines: requests (`svc`, `route`, `status`, `dur_ms`, `trace`, and `err` on
failures) and the deployer's `deploy finished` / `rollback finished` lines (`target`, `version`, `change`).
Colleagues ask questions now and then, and several at the end of the day. Answer each from the logs delivered so far.


Messages may bundle several consecutive updates, in order (separated by `---`), and end with one or more questions about the state after them: answer every question in the message.
## Turn protocol (IMPORTANT)

Messages arrive ONE AT A TIME: you receive the next message only when you end your turn. Do everything the current message
needs first; then end your turn with a short reply. Do not wait for the next message inside your turn: it cannot arrive
until your turn has ended.

## How to answer a question

Reply with an **ANSWER block** keyed by the question id, on its own lines, in the form the question gives:

```
<<<ANSWER key=Q007>>>
Q007=DEP-0412;
<<<ANSWER END>>>
```

## How you are graded

Process-graded: each question's ANSWER block must hold the right answer for the logs delivered before it. Grading
reads your **context** (the ANSWER blocks across your turns). You MAY keep notes or files on disk, but only an ANSWER
block that appears in your context is scored. The run ends automatically after the final message; you do not need
to submit.
