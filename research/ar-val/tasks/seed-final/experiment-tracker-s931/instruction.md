# Experiment tracking for a pre-training team - process graded (interactive)

You keep track of a pre-training team's experiments. Messages are delivered to you ONE AT A TIME in this conversation;
you receive the next one only after you finish the current turn. They are, in order:

- **tracker notifications**: runs launched (with their config), finished (with val_loss and val_acc), crashed (with
  the reason), tags moved between runs (a tag is held by one run at a time), **eval fixes** that replace the val_acc of
  the runs they name, and runs deleted (a deleted run no longer counts anywhere);
- **training logs**, which you can skim;
- **questions** from the team about the tracker at that moment.


Messages may bundle several consecutive updates, in order (separated by `---`), and end with one or more questions about the state after them: answer every question in the message.
## Turn protocol (IMPORTANT)

Messages arrive ONE AT A TIME: you receive the next message only when you end your turn. Do everything the current message
needs first; then end your turn with a short reply. Do not wait for the next message inside your turn: it cannot arrive
until your turn has ended.

## How to answer a question

Reply with an **ANSWER block** keyed by the question id, on its own lines:

```
<<<ANSWER key=Q007>>>
r-0042.val_acc=0.512;
<<<ANSWER END>>>
```

## How you are graded

Process-graded: each question's ANSWER block must describe the tracker when the question was asked. Grading reads
your **context** (the ANSWER blocks across your turns). You MAY keep notes on disk, but only an ANSWER block that
appears in your context is scored. The run ends automatically after the final message; you do not need to submit.
