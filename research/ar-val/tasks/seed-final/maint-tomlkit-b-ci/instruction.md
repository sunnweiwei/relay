# Maintaining tomlkit

You are a maintainer of `tomlkit`; its repository is checked out at `/app` (the package is importable from there;
pytest is installed; there is no network). Items from the issue tracker arrive ONE AT A TIME in this conversation, in
the order the team wants them done. For each one, change the code in `/app` so the issue is resolved, as a careful
maintainer would (add or update tests if you like), and make sure the existing behaviour keeps working. When the item
is done, end your turn with a short note of what you changed; the next item arrives after that. Later items may touch
code you changed for earlier ones.

After you finish an item, the next message starts with the project's CI result on it (its tests: how many passed, which failed, short errors); you may go back and fix earlier items at any time.

Your work is graded at the end on the repository's own tests for each item (hidden from you) and on the existing test
suite.
