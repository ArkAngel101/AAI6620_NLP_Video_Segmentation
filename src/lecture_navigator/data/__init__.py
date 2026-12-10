"""OWNER: Abhishek -- YTSeg preprocessing, windowing, boundary labels, EDA.

TODO (see docs/interfaces.md for the exact output formats Bijay's training code expects):
  - download YTSeg (HF), publish train/val/test splits to data/processed/
  - ytseg_{train,val,test}.jsonl          {"video_id", "sentences": [...], "labels": [0/1, ...]}
  - ytseg_titles_{train,val,test}.jsonl   {"text", "title"}
  - data/eval/: 8 MIT OCW lectures, transcripts (schemas.Transcript JSON), 60 queries
"""
