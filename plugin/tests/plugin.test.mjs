// Unit tests for the DOM-free parts of the plugin.  Run:  node --test plugin/tests/*.test.mjs
import { test } from "node:test";
import assert from "node:assert/strict";
import { fmtTime, youTubeId, TranscriptFindBaseline, NavigatorApi } from "../lecture-navigator.js";

test("fmtTime", () => {
  assert.equal(fmtTime(0), "0:00");
  assert.equal(fmtTime(65.4), "1:05");
  assert.equal(fmtTime(3723), "1:02:03");
  assert.equal(fmtTime(-5), "0:00");
});

test("youTubeId parses common URL forms", () => {
  assert.equal(youTubeId("https://www.youtube.com/watch?v=dQw4w9WgXcQ&t=10"), "dQw4w9WgXcQ");
  assert.equal(youTubeId("https://youtu.be/dQw4w9WgXcQ"), "dQw4w9WgXcQ");
  assert.equal(youTubeId("https://www.youtube.com/embed/dQw4w9WgXcQ"), "dQw4w9WgXcQ");
  assert.equal(youTubeId("https://example.org/video.mp4"), null);
});

test("TranscriptFindBaseline is a literal, case-insensitive find in transcript order", () => {
  const f = new TranscriptFindBaseline({ sentences: [
    { text: "The Learning rate matters.", start: 10, end: 12 },
    { text: "Gradient descent uses the learning   rate.", start: 30, end: 33 },
    { text: "Momentum helps.", start: 50, end: 52 },
  ] });
  assert.deepEqual(f.search("learning rate").map((r) => r.segment.start), [10, 30]);
  assert.equal(f.search("step size").length, 0);   // no paraphrase matching: that is the point
  assert.equal(f.search("   ").length, 0);
});

test("NavigatorApi: posts the interface payload, surfaces server errors, aborts superseded queries", async () => {
  const calls = [];
  globalThis.fetch = async (url, init) => {
    calls.push({ url, init });
    if (url.endsWith("/lectures/missing/segments")) {
      return { ok: false, status: 404, statusText: "Not Found", json: async () => ({ detail: "lecture 'missing' not indexed" }) };
    }
    await new Promise((r) => setTimeout(r, 20));
    if (init.signal?.aborted) throw new DOMException("aborted", "AbortError");
    return { ok: true, json: async () => ({ query: JSON.parse(init.body).query, method: "bm25", latency_ms: 1, results: [] }) };
  };
  const api = new NavigatorApi("http://x/");
  const res = await api.search("q1", { lectureId: "L1", topK: 3, method: "bm25" });
  assert.equal(calls[0].url, "http://x/search");
  assert.deepEqual(JSON.parse(calls[0].init.body), { query: "q1", lecture_id: "L1", top_k: 3, method: "bm25" });
  assert.equal(res.query, "q1");
  await assert.rejects(api.segments("missing"), /404: lecture 'missing' not indexed/);
  const first = api.search("old");
  const second = api.search("new");
  await assert.rejects(first, (e) => e.name === "AbortError");
  assert.equal((await second).query, "new");
});
