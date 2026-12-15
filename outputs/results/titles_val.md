**Title generation on YTSeg[Titles] val (n=2000; BERTScore F1 is baseline-rescaled, so 0 ≈ unrelated text)**

| system | rougeL | bertscore_f1 | words |
|---|---|---|---|
| tfidf | 0.156 [0.148, 0.164] | 0.119 [0.112, 0.127] | 4.173 [4.130, 4.216] |
| t5 | **0.382 [0.365, 0.399]** | **0.450 [0.435, 0.464]** | 4.005 [3.865, 4.147] |
| (creator titles) | – | – | 3.776 |
