"""Build the final presentation deck: docs/report/final_presentation.pptx (16:9).

    .venv/bin/python docs/report/make_slides.py
"""

from pathlib import Path

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.util import Inches, Pt

HERE = Path(__file__).parent
NAVY, TEAL, GREY, BLUE = RGBColor(0x1E, 0x29, 0x3B), RGBColor(0x0F, 0x76, 0x6E), RGBColor(0x47, 0x55, 0x69), RGBColor(0x25, 0x63, 0xEB)

prs = Presentation()
prs.slide_width, prs.slide_height = Inches(13.333), Inches(7.5)
BLANK = prs.slide_layouts[6]


def text(slide, x, y, w, h, lines, size=20, color=NAVY, bold=False):
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = True
    for i, line in enumerate([lines] if isinstance(lines, str) else lines):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        bullet = line.startswith("- ")
        p.text = ("•  " + line[2:]) if bullet else line
        p.font.size, p.font.color.rgb, p.font.bold = Pt(size), color, bold
        p.space_after = Pt(8)
    return tb


def slide(title, kicker=None):
    s = prs.slides.add_slide(BLANK)
    text(s, 0.6, 0.35, 12, 0.9, title, 32, NAVY, True)
    if kicker:
        text(s, 0.6, 1.1, 12, 0.6, kicker, 18, TEAL)
    return s


def table(s, x, y, w, rows, col_w=None, size=14, bold_row=None):
    t = s.shapes.add_table(len(rows), len(rows[0]), Inches(x), Inches(y), Inches(w), Inches(0.42 * len(rows))).table
    for r, row in enumerate(rows):
        for c, v in enumerate(row):
            cell = t.cell(r, c)
            cell.text = str(v)
            for p in cell.text_frame.paragraphs:
                p.font.size = Pt(size)
                p.font.bold = r == 0 or r == bold_row
    if col_w:
        for c, cw in enumerate(col_w):
            t.columns[c].width = Inches(cw)
    return t


# 1 title
s = prs.slides.add_slide(BLANK)
text(s, 0.8, 2.0, 11.7, 1.2, "Lecture Navigator", 48, NAVY, True)
text(s, 0.8, 3.1, 11.7, 0.8, "Topic Segmentation & Semantic Search for Lecture Video", 26, TEAL)
text(s, 0.8, 4.4, 11.7, 1.2, ["AAI6620 Applied NLP · Group 9", "Abhishek Thadem · Bijay Chhetri · Prof. Mitch Harris"], 18, GREY)

# 2 problem
s = slide("The problem", "Finding the moment a concept is explained in a 1-hour lecture")
text(s, 0.6, 1.9, 6.6, 4.5, [
    "- Keyword search on the transcript misses paraphrase (\"step size\" vs \"learning rate\")",
    "- Most lecture videos have no creator-written chapters",
    "- Input: lecture audio + a natural-language query",
    "- Output: titled, timestamped segments and a ranked list; the player jumps to the best match",
    "- Research question: how do ASR errors propagate downstream?",
], 20)
s.shapes.add_picture(str(HERE / "figures" / "pipeline.png"), Inches(7.3), Inches(2.2), width=Inches(5.7))

# 3 data
s = slide("Data", "YTSeg for training · MIT OCW for retrieval")
table(s, 0.6, 1.9, 6.0, [["YTSeg", "train", "val", "test"], ["Videos", "16,403", "1,447", "1,448"], ["Hours", "5,542", "500", "499"],
                         ["Segments / video", "9.1", "9.2", "9.2"], ["Boundary rate", "4.16%", "4.18%", "4.11%"]], size=15)
text(s, 7.0, 1.9, 5.8, 4.5, [
    "- 8 MIT OCW lectures (7.9 h), 4 CS + 4 math/stats, 10 lecturers, CC BY-NC-SA",
    "- Whisper-small transcripts (per-lecture WER 0.04–0.16)",
    "- 172 queries with answer time ranges: 50 dev / 122 test",
    "- Correct = segment starts within the answer ±15 s",
    "- Test sets evaluated once (logged)",
], 18)

# 4 methods
s = slide("Methods", "Baselines vs fine-tuned transformers at every stage")
table(s, 0.6, 1.9, 12.1, [
    ["Stage", "Baselines", "Our model"],
    ["Segmentation", "Fixed windows · TextTiling · embedding-similarity dips", "MiniLM boundary classifier (3+3 sentence context, fine-tuned on YTSeg)"],
    ["Titles", "TF-IDF keywords", "T5-small fine-tuned on 149k segment–title pairs"],
    ["Retrieval", "Raw-transcript keyword search · BM25", "Sentence-BERT dense + cross-encoder rerank (and hybrid RRF)"],
    ["Application", "–", "FastAPI backend + JS widget that seeks the player"],
], col_w=[2.0, 4.6, 5.5], size=15)
text(s, 0.6, 5.3, 12, 2, ["- Class imbalance (4% boundaries): 1:5 negative subsampling + positive class weight 2",
                          "- Boundary threshold / min_len tuned on YTSeg val by WindowDiff; retrieval knobs on the 50 dev queries"], 17, GREY)

# 5 segmentation
s = slide("Result 1 · Topic segmentation", "YTSeg test, 1,448 videos (lower Pk / WindowDiff is better)")
table(s, 0.6, 1.9, 9.0, [["System", "F1", "Pk", "WindowDiff"], ["Fixed windows", "0.056", "0.525", "0.605"], ["TextTiling", "0.084", "0.446", "0.485"],
                         ["Embedding dips", "0.106", "0.438", "0.479"], ["Boundary classifier (ours)", "0.389", "0.320", "0.336"]], size=17, bold_row=4)
text(s, 0.6, 4.4, 12, 2, ["- WindowDiff −30% relative vs best baseline, 3.7× boundary F1; CIs disjoint",
                          "- Val ≈ test (0.348 vs 0.336): no over-fitting from threshold tuning"], 19)

# 6 titles
s = slide("Result 2 · Title generation", "YTSeg test, 2,000 segment–title pairs")
table(s, 0.6, 1.9, 7.5, [["System", "ROUGE-L", "BERTScore F1"], ["TF-IDF keywords", "0.161", "0.117"], ["T5-small (ours)", "0.392", "0.448"]], size=18, bold_row=2)
table(s, 0.6, 3.8, 12.1, [["Creator title", "TF-IDF", "T5"], ["Bulk buys", "Aldi, Onions, Bulk", "Bulk quantities"],
                          ["6b. Collar Jewelry", "Jewelry, Collar, Shops", "Collar Jewelry"],
                          ["1st screen", "Original Design, Buttons, Generated New", "Colors in user interface design"]], size=15)
text(s, 8.4, 1.9, 4.5, 1.6, "+0.231 ROUGE-L, p < 0.001 (paired bootstrap)", 18, TEAL, True)

# 7 retrieval test
s = slide("Result 3 · Retrieval on MIT OCW (test)", "122 held-out queries, evaluated once")
table(s, 0.6, 1.9, 12.1, [["System", "Hit@1", "Hit@5", "MRR", "Ceiling"], ["Keyword search (what students do today)", "0.459", "0.721", "0.576", "–"],
                          ["TextTiling + hybrid", "0.393", "0.549", "0.470", "0.656"], ["Fixed 71 s + dense", "0.508", "0.861", "0.660", "0.992"],
                          ["Fixed 71 s + dense + rerank", "0.648", "0.861", "0.737", "0.992"]], col_w=[5.6, 1.6, 1.6, 1.6, 1.7], size=17, bold_row=4)
text(s, 0.6, 4.5, 12, 2, ["- +0.161 MRR over keyword search (significant, Holm-corrected); reranking is the biggest single gain",
                          "- Coarse segmenters hurt: a topic that starts mid-segment can't be hit (ceiling 0.66)",
                          "- Latency well under 1 s (dense 4 ms, rerank ~40–130 ms)"], 18)

# 8 learned seg for retrieval
s = slide("Result 4 · Chapters ≠ search units", "Learned segmenter operating point, OCW dev (50 queries)")
s.shapes.add_picture(str(HERE / "figures" / "threshold_tradeoff.png"), Inches(0.5), Inches(1.8), width=Inches(7.2))
text(s, 7.9, 1.9, 5.0, 5, [
    "- Chapter-optimal threshold 0.9: ~7 segments / lecture, ceiling 0.26, MRR 0.20",
    "- Search-tuned threshold 0.1: ~81 segments (~40 s), ceiling 0.98",
    "- Learned + rerank MRR 0.655 vs fixed windows 0.606 vs keyword 0.538",
    "- One model, two thresholds: chapters for display, fine units for seeking",
], 18)

# 9 ASR
s = slide("Result 5 · ASR noise", "Captions vs Whisper transcripts, 300 YTSeg test videos")
table(s, 0.6, 1.9, 9.5, [["Transcript", "WER", "Classifier WD (captions → ASR)", "Retrieval proxy ΔMRR (gold segs)"],
                         ["Whisper-tiny", "0.144", "0.335 → 0.346", "−0.050"], ["Whisper-large", "0.075", "0.335 → 0.345", "−0.016"]], size=16)
text(s, 0.6, 3.6, 12, 2.5, ["- Trained on captions, the classifier transfers to ASR text with only about 0.01 WindowDiff loss",
                            "- A better ASR model recovers most of the downstream retrieval loss",
                            "- OCW: worst WER on the two-speaker, notation-heavy lecture (0.158)"], 19)

# 10 demo
s = slide("Demo", "make serve-plugin → http://127.0.0.1:8080/plugin/?config=ocw-config.json")
text(s, 0.6, 1.9, 12, 4, ["- Type a question → ranked matches with start times and auto-generated titles",
                          "- Player seeks to the top result; coarse chapters (threshold 0.9) on the timeline, fine units (0.1) for search",
                          "- Query: \"what is the singular value decomposition\" → 7:46 \"Singular Value Decomposition\"",
                          "- Query: \"how do we build a confidence interval\" → 19:07 \"confidence interval of level 1 minus alpha\""], 20)

# 10b chrome extension
s = slide("Chrome extension · search inside any online video", "extension/ · YouTube and other yt-dlp sites")
text(s, 0.6, 1.9, 12, 4.5, ["- Floating 🔎 panel on the video page; first use transcribes the audio in the background (~1 min for a 50-min lecture), then cached",
                          "- Same backend: Whisper → boundary classifier → T5 titles → dense + rerank; seeks the page's own video",
                          "- MIT SVM lecture on YouTube: \"how do kernels work\" → 44:16 \"Popular kernels\" (≈100 ms per query)",
                          "- Local recordings: scripts/add_video.py adds any video file in one command",
                          "- Not supported: login-gated, DRM-protected or live videos"], 20)

# 11 ethics / limitations
s = slide("Ethics & limitations")
text(s, 0.6, 1.4, 12, 5.5, [
    "- Titles and boundaries are auto-generated and labelled as such; they can be wrong",
    "- ASR accuracy varies by speaker; no accent metadata, so no accent claims",
    "- Only CC-licensed data; no media redistributed",
    "- Designed for review: jumps to moments, doesn't summarise lectures",
    "- Team-written queries and small test set (±0.09 CI on Hit@1)",
    "- Learned-segment retrieval reported on dev only (test queries were already used once)",
    "- Answer key checked by a blind second annotator (κ = 0.706); manual title rating and user test not reported",
], 20)

# 12 conclusion
s = slide("Takeaways")
text(s, 0.6, 1.4, 12, 5.5, [
    "- Fine-tuned small transformers beat classic baselines at every stage: segmentation (WD 0.336 vs 0.479) and titles (ROUGE-L 0.392 vs 0.161)",
    "- Semantic search with reranking finds the right moment first 65% of the time vs 46% for keyword search",
    "- Segment coverage, not segment quality, limits retrieval; tune the boundary model separately for search",
    "- ASR noise is a minor factor at Whisper-small/large quality",
    "- Contributions: Bijay: models, retrieval, backend, integration · Abhishek: data, baselines, evaluation, ASR study, plugin",
], 20)

out = HERE / "final_presentation.pptx"
prs.save(out)
print("saved", out, len(prs.slides), "slides")
