# TODO — superseded

**This file was stale and has been retired.** Its last real update was 2026-08-09, and it
described Phase 2 and Phase 4 work as "in flight" long after those arms had completed. A
session planning from it would have re-run finished experiments — in particular it asked
for angle/IQP encodings that were already built and reported at n = 30.

Current sources of truth, in order:

1. **`HANDOFF.md`** — session pickup: state, what is left, how to verify it in two minutes.
2. **`docs/A2_STATUS.md`** — the A2 phase-by-phase board.
3. The verifier scripts, which re-derive the numbers rather than asserting them:

   ```bash
   python scripts/verify_manuscript_claims.py
   ```

   ```bash
   python scripts/verify_references.py
   ```

The general lesson, which cost real time twice in this repo: **verify a "still owed" item
against the actual file before acting on it.** The A1 §2 Zając paragraph sat marked
outstanding here and in the project memory for about three weeks after it landed in
`33e518c`.
