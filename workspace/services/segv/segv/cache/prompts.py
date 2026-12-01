"""The two fixed strings an epoch opening carries.

The guide is sent once per epoch, next to the recent turns; the status
line reports whether the index is caught up. Long-term memory is not
pushed any more: the model pulls it with `segv search`.
"""

from __future__ import annotations

GUIDE = """<segv-guide>
Context was cleared; only the blocks below survived.
Task/constraints are not here: see AGENT.md, notes/ and the earliest turns.
Pull: segv search "text" [--mode hybrid|lexical|vector|grep] [--rerank]
  [--seq-from N --seq-to N] [--since T --until T] [--limit K] [--full]
  segv turns --limit 20 | segv turn <seq>
hybrid default; --rerank for quality; grep for exact words or a rebuilding index.
latest_seq = newest archived turn; lag_turns > 0 means recent turns may be missing.
</segv-guide>"""


def status_block(index_ok: bool, lag: int, latest: int) -> str:
    state = "ok" if index_ok else "warming"

    return f'<segv-status index="{state}" lag_turns="{lag}" latest_seq="{latest}"/>'
