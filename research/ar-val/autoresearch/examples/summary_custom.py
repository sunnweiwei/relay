"""Example custom strategy: Relay's compaction at the summary arm's threshold (compact at 75% of the window plus
Codex's tool overhead), written as an outside file against relay.strategies.base."""
from relay.strategies.compaction import Compaction


class SummaryCompaction(Compaction):
    name = "summary_custom"

    @classmethod
    def from_settings(cls):
        return cls(ratio=0.7629, retain_user_tokens=20000)
