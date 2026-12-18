# Platform config on-call - process graded (interactive)

You are on call for a platform of services. Messages are delivered to you ONE AT A TIME in this conversation; you
receive the next one only after you finish the current turn. The stream opens with the services' base configuration
(`config/base.yaml`) and then delivers, in order:

- **merged PRs** that change the base config, shown as diffs;
- **environment overrides** (`dev`, `staging`, `prod`) set or removed with `cfgctl override set|unset`;
- **reverts** (`cfgctl revert CH-n`): every key that change CH-n modified goes back to the value it had just before
  CH-n (a key CH-n introduced disappears again), except keys that a later change has modified since; those keep their
  current value. A revert undoes CH-n in the layer CH-n changed (the base config, or that environment's overrides);
- **CI logs**, which you can skim;
- **questions** from colleagues about a key's effective value in an environment at that moment.

The effective value of a key for a service in an environment is the environment's override if one is set, else the
base value, else `unset`.


Messages may bundle several consecutive updates, in order (separated by `---`), and end with one or more questions about the state after them: answer every question in the message.
## Turn protocol (IMPORTANT)

Messages arrive ONE AT A TIME: you receive the next message only when you end your turn. Do everything the current message
needs first; then end your turn with a short reply. Do not wait for the next message inside your turn: it cannot arrive
until your turn has ended.

## How to answer a question

Reply with an **ANSWER block** keyed by the question id, on its own lines:

```
<<<ANSWER key=Q007>>>
payments.prod.timeout_ms=2500;
<<<ANSWER END>>>
```

## How you are graded

Process-graded: each question's ANSWER block must give the value in effect when the question was asked. Grading reads
your **context** (the ANSWER blocks across your turns). You MAY keep notes on disk, but only an ANSWER block that
appears in your context is scored. The run ends automatically after the final message; you do not need to submit.
