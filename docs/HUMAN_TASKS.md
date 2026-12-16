# Human tasks for the final submission

These three items need real human judgement. Do them in this order: the peer annotation must come
first, because the user-test task file contains reference answers.

## 1. Peer annotation (you, blind, ~30–40 min)

- Sheet: `data/eval/peer/peer_sheet.csv` (15 queries).
- Aid: `data/eval/peer/annotation_transcripts/<lecture_id>.txt`, the full transcript with a `[m:ss]`
  stamp per sentence. Use Ctrl+F there, then confirm in the video (`video_url` in the sheet).
- For each row fill `answer_start`, `answer_end` (m:ss or h:mm:ss), `annotator` = Bijay, and
  optionally `notes`. Don't change the other columns.
- Save as `data/eval/peer/peer_answers.csv`.
- **Stay blind:** don't open `data/eval/queries*`, `data/eval/query_stats.csv`,
  `plugin/usertest/tasks.json`, `outputs/results/*per_query*` or `outputs/results/error_analysis*`.
- Then run: `.venv/bin/python scripts/run.py --config configs/eval.yaml --profile agreement`

## 2. Manual title rating (you, ~15–20 min)

- Sheet: `data/eval/title_rating/rater_bijay.csv`. It has 30 segments with 3 candidate titles each,
  shuffled: one is T5, one is TF-IDF, one is the creator's own title. You aren't told which is which.
- Guide (`data/eval/title_rating/GUIDE.txt`): 3 = accurate and readable, 2 = partly accurate or
  awkward, 1 = wrong, misleading or unreadable. Put the number in `rating_1to3`.
- Don't open `outputs/results/titles_rating_key.csv`.
- Then run: `.venv/bin/python scripts/run.py --config configs/eval.yaml --profile rating_score`
- If a second person rates too, save their copy as `rater_<name>.csv` and add it to
  `rating_score.titles.rating_files` in `configs/eval.yaml`.

## 3. User study (2–4 participants, ~20–25 min each)

The protocol is in `plugin/USER_TEST.md`. The tasks are ready in `plugin/usertest/tasks.json`:
lecture **A = 6.006-s20-lec21** and **B = 6.0002-f16-lec11**, 4 tasks each, taken from dev queries
only.

```bash
make serve-plugin        # page + API on http://127.0.0.1:8080
```

Per participant (P01…), one condition per lecture, with order counterbalanced:

| Participant | First | Second |
|---|---|---|
| P01 | navigator · A | baseline · B |
| P02 | baseline · A | navigator · B |
| P03 | navigator · B | baseline · A |
| P04 | baseline · B | navigator · A |

URL pattern:
`http://127.0.0.1:8080/plugin/?config=ocw-config.json&lecture=<ID>&mode=<navigator|baseline>&participant=P01&tasks=usertest/tasks.json`

- After each condition, click **Download session log** and save it as
  `data/usertest/usertest_P01_navigator.json` (and so on).
- After both conditions, add two rows to `data/usertest/sus.csv` (one per condition, answers 1–5
  for q1–q10).
- The facilitator must not help with search terms. A participant must not be the facilitator.
- Then run: `.venv/bin/python scripts/run.py --config configs/eval.yaml --profile usertest`

If the study can't happen before the deadline, the report says so as a limitation (proposal
Risk 2). No numbers are invented.
