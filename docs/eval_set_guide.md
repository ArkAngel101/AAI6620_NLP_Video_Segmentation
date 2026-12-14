# Building the MIT OCW evaluation set (the part code cannot do)

This is ~10 of Abhishek's hours and the **single biggest threat to the validity of the retrieval
results**. The tooling (the `eval_set` stage of `scripts/run.py`, steps set in `eval_set.steps` of `configs/eval.yaml`) enforces the mechanics; the judgment is yours.

## 1. Choose 8 lectures (~8 h total)
Criteria, in order:
1. **Licence**: the OCW course page states a Creative Commons licence (OCW uses
   CC BY-NC-SA 4.0). Record the exact string + URL + who checked + date in `lectures.yaml`.
   `check-licenses` refuses anything else (and anything *ND*), and the `transcribe` stage won't touch a FAIL.
2. **Mix**: 4 CS + 4 statistics, at least 4 different lecturers (the accent / WER breakdown is
   meaningless with one speaker), a mix of board-heavy and slide-heavy lectures.
3. **Topical structure**: lectures that move through 4+ identifiable sub-topics. A 50-minute
   proof of one theorem makes segmentation trivially "one segment".
4. **Downloadable media**: OCW lecture pages link a downloadable `.mp4` (often via the Internet
   Archive) -> `download_url`; the YouTube URL goes in `video_url` for the player.
5. **Not in YTSeg**: YTSeg includes university course channels (e.g. YaleCourses, ~1,000 videos). Check that the chosen video IDs are
   not in the YTSeg train split (`grep <youtube_id> data/processed/ytseg_train.jsonl` returns nothing),
   otherwise the learned segmenter may have trained on the lecture.

Candidate courses to *verify* (do not take this list as checked): 6.006 Introduction to
Algorithms, 18.06 Linear Algebra, 6.034 Artificial Intelligence, 18.650 Statistics for
Applications, 6.0002 Introduction to Computational Thinking and Data Science, 18.05 Introduction
to Probability and Statistics.

`speaker_accent`: leave `unknown` unless the lecturer publicly describes it. Do not infer accent
from names or voices; the report's accent analysis is descriptive and must say how labels were obtained.

## 2. Transcribe
```bash
# run: [transcribe]; transcribe.whisper: {model: small, initial_prompt: "eigenvalue, gradient descent, backpropagation"}
python scripts/run.py --config configs/eval.yaml
```
Spot-check each transcript (`eval_set.steps: [context]` with `eval_set.context_query: <query_id>`, after queries exist):
look for domain terms Whisper mangles — these become the ASR examples in the error analysis.

**WER against OCW's own transcripts (accent analysis).** Save each lecture's OCW "Download transcript"
file (.pdf, .txt, .srt or .vtt) under `data/eval/references/` and set its `reference_transcript` in
`lectures.yaml`. PDFs need `pip install pypdf`; their page headers, speaker labels and `[notes]` are removed.
```bash
# run: [asr_noise]; asr_noise.tasks: [ocw]   -> outputs/results/asr_ocw_wer.*, grouped by speaker_accent
python scripts/run.py --config configs/eval.yaml
```

## 3. Write the queries (the frozen set: 172, ~21 per lecture)
Write them **while watching**, in the sheet `data/eval/queries.csv` (`init` creates it):
`query_id, lecture_id, query, answer_start, answer_end, query_type, author, notes` — times as `m:ss`.

Rules that keep the evaluation honest:
- **Phrase it as a student would ask it**, not as the lecturer said it. Target a mix
  (`query_type`): ~⅓ `lexical` (shares key terms with the speech), ~⅓ `paraphrase`
  (same idea, different words), ~⅓ `conceptual` ("why can't the learning rate be too big?").
  `validate` reports lexical overlap per query and warns if the set is dominated by copied wording,
  which would hand the win to keyword search/BM25.
- **The answer range is where the explanation happens**, start = the first sentence a student
  would need, end = where the lecturer moves on. Typical span 30 s–3 min; `validate` warns outside 10 s–10 min.
- If the topic is covered in two places, choose the main explanation and note the other in `notes`
  (these become "multiple valid locations" cases in the error analysis).
- Do not look at any system output before the split is frozen.

```bash
# run: [eval_set]; eval_set.steps: [import-queries, validate, split]   (sheet: paths.query_sheet)
python scripts/run.py --config configs/eval.yaml   # fix every ERROR; read every warning; eval_set.n_dev: 50 -> 50 dev / 122 test, refuses to re-split
```

## 4. Peer check (15 queries, Cohen's κ)
```bash
# eval_set.steps: [peer-sheet]   -> paths.peer_sheet, answers hidden
python scripts/run.py --config configs/eval.yaml
# classmate fills answer_start / answer_end (m:ss) independently -> peer_answers.csv
# eval_set.steps: [agreement]    (reads paths.peer_answers)
python scripts/run.py --config configs/eval.yaml
```
Kappa is computed on 5-second bins of the timeline (inside/outside the answer), because a time
range has no categorical label of its own; the script also reports temporal IoU and the share of
queries on which the two annotators would agree under the ±15 s hit rule. Adjudicate disagreements
by discussion and record changes in `notes`; report κ **before** adjudication.
