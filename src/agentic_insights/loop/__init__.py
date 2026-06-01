"""Corpus self-improvement loop. Reads accumulated per-card stats and proposes
promote / demote / rewrite / retarget / merge actions. Propose-only: nothing in
`cards/` is ever mutated here — the curator emits a lineage-bearing proposal
report for human review."""
