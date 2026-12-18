# Team lead on the issue tracker - process graded (interactive)

You lead a platform team and follow its issue tracker (project PLAT). Messages are delivered to you ONE AT A TIME in
this conversation; you receive the next one only after you finish the current turn. The stream opens with a board
export of every ticket and then delivers, in order:

- **tracker digests**: tickets created, assignee / status / priority / component changes (`old → new`), labels added
  or removed, `X now blocks Y` / `X no longer blocks Y`, `X closed as duplicate of Y` (X becomes Done), and **bulk
  changes**, which apply to every ticket matching them at that moment;
- **comment threads** with pasted traces, which you can skim;
- **questions** from the team about the tracker at that moment.

A ticket is open unless its status is Done or Won't Do. Following duplicates from a ticket ends at the first ticket
that is not itself closed as a duplicate.


Messages may bundle several consecutive updates, in order (separated by `---`), and end with one or more questions about the state after them: answer every question in the message.
## Turn protocol (IMPORTANT)

Messages arrive ONE AT A TIME: you receive the next message only when you end your turn. Do everything the current message
needs first; then end your turn with a short reply. Do not wait for the next message inside your turn: it cannot arrive
until your turn has ended.

## How to answer a question

Reply with an **ANSWER block** keyed by the question id, on its own lines:

```
<<<ANSWER key=Q007>>>
PLAT-1042=li.wei,In Review;
<<<ANSWER END>>>
```

## How you are graded

Process-graded: each question's ANSWER block must describe the tracker when the question was asked. Grading reads
your **context** (the ANSWER blocks across your turns). You MAY keep notes on disk, but only an ANSWER block that
appears in your context is scored. The run ends automatically after the final message; you do not need to submit.
