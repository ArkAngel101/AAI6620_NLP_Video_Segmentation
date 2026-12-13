"""ASR layer (OWNER: Abhishek).

* ``whisper``   -- faster-whisper transcription, word timestamps, cached on disk
* ``sentences`` -- words -> timestamped sentences (``schemas.Sentence``)
* ``wer``       -- normalised word error rate
* ``noise``     -- ASR-noise experiment: WER -> segmentation / retrieval degradation, speaker
                   and accent breakdowns

Transcripts are written as ``schemas.Transcript`` JSON so Bijay's pipeline consumes them as-is.
"""
