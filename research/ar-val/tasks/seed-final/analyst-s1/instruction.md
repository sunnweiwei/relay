# Analyst on the weekly business review

You are the analyst supporting Dana, head of analytics, through a review cycle. The order and customer exports are in
`/app/data/` (see its README). Messages arrive ONE AT A TIME in this conversation: meeting notes and chat threads
(much of it unrelated to you; definitions you must follow are mentioned inside them and may change or be corrected
later) and Dana's questions. You receive the next message only after you end your turn.

Answer each question with the definitions in force at the time it is asked. Reply with one line per question, exactly
`<question id>=<answer>;`, for example `Q004=1234.56;`. Money in USD with 2 decimals, counts as plain integers,
category names exactly as reported. Answer every question in the message, then end your turn.

Your answers are read from your messages in the turn that received the question. You may keep notes and scripts on
disk.
