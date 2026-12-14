# Report sections owned by Abhishek — skeleton

Fill from `docs/report/results_tables.md` (the `collect` stage of `scripts/run.py`). Every number in
the text must be traceable to a table produced by a script. `[…]` = to write after results exist.

---

## Data

**YTSeg.** [videos/hours/splits from the EDA table]. Labels: chapter starts were converted to
binary sentence labels (`labels[i] = 1` iff sentence *i* opens a chapter). The binary targets'
convention is not documented upstream; we derived labels from the `[CSTART]…[CEND]` markers in
`target_text_ref` and verified agreement with the binary targets on [n] videos
(`data/processed/manifest.json`). Boundaries are rare ([boundary rate]% of sentence gaps), which
motivates negative subsampling for the classifier. Hyper-parameters for the baselines (fixed window
N = median train segment length = [N] sentences; minimum segment length) were derived from the
**train** split only.

**MIT OCW evaluation set.** [8] lectures ([CS/stats split], [n] lecturers, [h] hours), all
CC BY-NC-SA 4.0 (licence audit: `data/eval/license_audit.csv`). Transcribed with
faster-whisper `[model]` with word timestamps. [172] queries [authored/drafted by …, checked against the video by …],
typed as lexical / paraphrase / conceptual ([counts]); mean lexical overlap with the answer span =
[x]. Split 50 dev / 122 test, stratified by lecture, frozen before any system was run.
Agreement on 15 double-annotated queries: Cohen's κ = [κ] on 5-s bins ([band]), mean temporal IoU
= [x], ±15 s rule agreement = [x]. *Limitation: 122 test queries → CIs of about ±0.09 on Hit@1, so small differences are not significant.*

## Evaluation protocol

Segmentation: boundary P/R/F1 (strict; F1@±2 sentences as secondary), Pk and WindowDiff with
k = half the mean reference segment length per document; Pk/WD macro-averaged, F1 micro-averaged;
95% percentile bootstrap CIs over documents (10,000 resamples). Our Pk/WD implementation matches
`segeval` exactly (unit-tested). Titles: ROUGE-L (stemmed), BERTScore F1 (roberta-large, rescaled),
blinded 1–3 manual ratings on 30 segments. Retrieval: a result is correct if its start time is within
the labelled range ±15 s (proposal Fig. 3); Hit@1/3/5 and MRR@10, CIs by bootstrap over queries;
system differences by paired bootstrap on per-query reciprocal rank with Holm correction. Test splits
were evaluated [once — see test ledger].

## Results  *(numbers only from results_tables.md)*

1. **Segmentation** — [table]. […which baselines beat fixed windows, by how much, significant?]
2. **Titles** — [table + manual ratings].
3. **Retrieval & segmentation→retrieval ablation** — [table]. Discuss: (a) keyword baseline vs best
   system; (b) does segmentation quality transfer to retrieval? compare the `ceiling` column
   (share of queries any segment can hit) with Hit@1; (c) latency vs the sub-second target.
4. **ASR noise** — WER of Whisper-tiny/large vs reference on YTSeg; ΔWindowDiff and ΔMRR with
   CIs; the `gold segments` row isolates text noise from boundary noise; Spearman ρ(WER, ΔWD).
   OCW per-lecture WER [descriptive].
5. **User test** — [n] participants, success rate and time per condition, SUS.

## Error analysis

From `outputs/results/error_analysis_test.md` (auto categories confirmed by hand in the CSV):
share of top-1 misses due to segmentation (no segment can hit), near misses (< 60 s), lexical gap
(paraphrase queries), ASR mis-recognitions of domain terms, and ranking. Give 1 example each.
Segmentation: share of missed boundaries that were near misses (±2 sentences).

## Ethics and limitations

- **Accent / speaker bias.** YTSeg has no accent metadata; we report WER by YTSeg speaker category
  and, descriptively, per OCW lecturer, with accent labels only where publicly self-described
  (n = [k] — no statistical claims). [results]
- **Licensing.** Only CC-licensed OCW lectures (audit file) and CC BY-NC-SA YTSeg; non-commercial
  research use; no redistribution of media; transcripts kept out of the repository.
- **Auto-generated titles/boundaries** are labelled "auto" in the UI and may be wrong ([manual
  rating evidence]); the chapter list carries a visible disclaimer.
- **Over-reliance / skipping lectures.** Designed for review: search jumps to a moment but does
  not summarise; [user-test observations].
- **Evaluation validity.** Queries were written by the team, which may bias wording toward the
  transcript; we measured and report lexical overlap and query types. Small test set → CIs.
- **Privacy.** User test anonymous (participant IDs only), no screen/voice recording, logs local.
