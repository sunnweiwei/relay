# Back-office shift

You are covering the back-office queue of Brightline for a shift. Their admin app, Brightline Back Office (customers,
orders, support tickets), is already open on the desktop; you can see it only in screenshots. Drive it with the
`./gui` tool in `/app` (run `./gui` alone for help): `./gui shot` saves a screenshot and prints its path, which you
open with your image viewing tool; every clickable element on a screenshot carries a numbered yellow mark that
`./gui click N` and `./gui type N TEXT` refer to. Marks change from screen to screen, so look at a fresh screenshot
before each action. Edits take effect only when you click Save on the record.

Requests arrive ONE AT A TIME in this conversation. Do what each one asks in the app (and nothing else), then end
your turn with a short note; the next request arrives after that. When a request asks a question, include the answer
as one line `<question id>=<answer>;` (for example `Q004=Gold;`), with values exactly as the app shows them.

You are graded on the app's records at the end of the shift and on your answers.
