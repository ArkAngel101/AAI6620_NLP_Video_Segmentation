# User test protocol (≈ 30 min per participant)

**Question.** Do students find a specific moment in a lecture faster and more reliably with
Lecture Navigator than with what they do today (find-in-transcript + scrubbing)?

## Design
- **Within-subjects, 2 conditions:** `navigator` (semantic search + chapters) vs `baseline`
  (literal find in the transcript, plus the normal player). Same page, `?mode=` switches.
- **Two lectures, A and B** (from the OCW set), so no participant searches the same lecture twice.
- **Counterbalance** order and pairing (Latin square). With 6–8 participants:

  | Participant | First | Second |
  |---|---|---|
  | P01, P05 | navigator · A | baseline · B |
  | P02, P06 | baseline · A | navigator · B |
  | P03, P07 | navigator · B | baseline · A |
  | P04, P08 | baseline · B | navigator · A |

- **Tasks:** 4 per lecture, written as a student need ("Find where the lecturer explains why
  the learning rate can't be too large"), with an answer range, in `usertest/tasks.json`.
  Do **not** reuse the 122 test-query wordings; dev queries are fine as a starting point.
- **Success** = player position within the answer range ±15 s when the participant presses
  *Found it* (same rule as Hit@1). Time limit 3 min per task, then *Give up*.

## Running a session
```bash
python scripts/run.py --config configs/eval.yaml   # with run: [baseline_index]; or Bijay's build_index.py
python scripts/serve.py                                               # API on :8000
python scripts/serve_plugin.py --config configs/eval.yaml             # static server WITH byte ranges (video seeking)
# open, e.g.:
http://localhost:8080/plugin/?lecture=A_ID&mode=navigator&participant=P01&tasks=usertest/tasks.json
http://localhost:8080/plugin/?lecture=B_ID&mode=baseline&participant=P01&tasks=usertest/tasks.json
```
At the end of each condition the page offers **Download session log**
(`usertest_P01_navigator.json`); a copy is also kept in the browser's localStorage. After both
conditions, the participant fills in the 10-item SUS for each condition (`sus.csv`:
`participant,condition,q1..q10`).

## Script for the facilitator
1. Consent: anonymous, no recording of the screen or voice, participant ID only, can stop at any time.
2. 1-minute demo of the condition on a practice lecture (not A or B).
3. Read each task aloud once; do not help with search terms.
4. After both conditions: SUS ×2, then two open questions — *"When did the tool help?"* and
   *"When did it mislead you?"* (record notes; these feed the error analysis).

## Analysis
```bash
python scripts/run.py --config configs/eval.yaml   # with run: [user_test]; logs/SUS: paths.user_logs, paths.sus
```
With fewer than ~10 participants, report success rates and times **descriptively** with CIs;
the Wilcoxon test is printed only for ≥ 5 paired participants and should be framed as indicative.
