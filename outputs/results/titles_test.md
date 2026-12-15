**Title generation on YTSeg[Titles] test (n=2000; BERTScore F1 is baseline-rescaled, so 0 ≈ unrelated text)**

| system | rougeL | bertscore_f1 | words |
|---|---|---|---|
| tfidf | 0.161 [0.152, 0.169] | 0.117 [0.110, 0.125] | 4.175 [4.131, 4.219] |
| t5 | **0.392 [0.374, 0.409]** | **0.448 [0.434, 0.463]** | 4.236 [4.082, 4.390] |
| (creator titles) | – | – | 3.931 |
