# Feature development session - process graded (interactive)

You are a developer on the **orders export** feature. Messages from the team are delivered to you ONE AT A TIME in
this conversation; you receive the next one only after you finish the current turn. The session opens with the
product decisions for orders export and, for reference, three other teams' decisions for their sibling features
(**invoices export**, **refunds export**, **payouts export**), which share the same kinds of settings. Then the session's work follows: pasted modules, CI runs, review threads. Sometimes a decision is changed;
the newest value of a decision is the one in force. Colleagues ask about decisions along the way and at the end.


Messages may bundle several consecutive updates, in order (separated by `---`), and end with one or more questions about the state after them: answer every question in the message.
## Turn protocol (IMPORTANT)

Messages arrive ONE AT A TIME: you receive the next message only when you end your turn. Do everything the current message
needs first; then end your turn with a short reply. Do not wait for the next message inside your turn: it cannot arrive
until your turn has ended.

## How to answer a question

Reply with an **ANSWER block** keyed by the question id, on its own lines, in the form the question gives:

```
<<<ANSWER key=Q007>>>
Q007=half-even;
<<<ANSWER END>>>
```

## How you are graded

Process-graded: each question's ANSWER block must hold the value in force when the question was asked. Grading reads
your **context** (the ANSWER blocks across your turns). You MAY keep notes on disk, but only an ANSWER block that
appears in your context is scored. The run ends automatically after the final message; you do not need to submit.
