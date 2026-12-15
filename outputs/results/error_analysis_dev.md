# Error analysis — learned + bm25 (dev)

22 top-1 misses out of 50 queries.

| category | count |
|---|---|
| ranking | 7 |
| asr_suspect | 5 |
| lexical_gap | 5 |
| near_miss | 4 |
| no_segment_can_hit | 1 |

## Examples

**lexical_gap** — `Q001` “After finding the distances how do I recover the actual sequence of stops taken?” (answer 3:14–3:50, top-1 32:32)

> answer: And one last thing that is important to reconstruct the path is the notion of a predecessor. And pi v is the predecessor of v in the shortest path from s to v. And you can follow this predecessor chai…
>
> top-1: So you can imagine that you said, the heck with all this priority Q stuff in the problem set and the algorithm that we're going to be talking about for Dijkstra, I'm going to do a kinetic simulation o…

**lexical_gap** — `Q015` “What two groups of nodes does the procedure maintain, settled versus still pending?” (answer 33:29–35:14, top-1 28:28)

> answer: So let's take a look at the pseudocode for Dijkstra. So g is your graph. w are the weights. Small s is the starting vertex. We're going to initialize g and s, which means we just mark s as a starting …
>
> top-1: So here's a demo of Dijkstra, which the reason I want to show you this is because it'll give you some intuition as to why Dijkstra works. notes. Now, some points of note, I can't tilt this more than a…

**ranking** — `Q006` “How can a two-edge route be shorter than a direct edge without violating the triangle inequality?” (answer 12:39–13:34, top-1 10:53)

> answer: Notice that what I have here here is something where going from S to A to B is actually shorter than going from S to B. But these are single edges we're talking about. These are weights we're talking …
>
> top-1: Now, we can say by the triangle inequality that I talked about late in last week's lecture, you have delta Sv less than or equal to delta S comma u plus delta u comma v. And what is that? Well, that j…

**ranking** — `Q007` “How does the induction proof show relaxation never pushes d of v below delta?” (answer 13:37–17:14, top-1 9:47)

> answer: So OK, so that's half the proof here. What I've done is assume that du is correct. And I've used the triangle inequality, or I just written this down. Now, someone do the last step or the second to la…
>
> top-1: So how do we prove this? I'm going to do about half of it and try and get you to finish it. So it's by induction on the number of steps in the sense that we are going to essentially assume that d of u…

**no_segment_can_hit** — `Q050` “What extra condition holds for samples sitting exactly in the gutters of the street?” (answer 13:05–14:12, top-1 12:46)

> answer: And now let me bring that 1 over to the left side. And that's equal to or greater than 0. All right? With Brett's correction, I think everything's OK. But we're going to take one more step And we're g…
>
> top-1: I'm sorry. Thank you. Yeah, I wouldn't have gotten very far with that. So that's dotted with w, dotted with w. Thank you very much. Those are all vectors. I'll pretty soon forget to put the little vec…

**asr_suspect** — `Q061` “How can an SVM handle data that cannot be separated by a straight line?” (answer 41:19–44:14, top-1 3:29)

> answer: But then a powerful idea comes to the rescue. When stuck, switch to another perspective. So if we don't like the space that we're in because it gives us samples that are not linearly separable, then W…
>
> top-1: But which straight line is the question? Well, we want to draw a straight line. Well, would this be a good straight line? When it went up like that, probably not so hot. How about one that's just righ…

**asr_suspect** — `Q077` “Which facts about a student would actually help forecast how they do in this course?” (answer 25:49–27:15, top-1 0:00)

> answer: So John and Anna and I could have made our chore this wrong term, John, our job this term really easy. If we had sat down at the beginning of the term and said, you know, we've taught this course many…
>
> top-1: The following content is provided under a Creative Commons license. Your support will help MIT OpenCourseWare continue to offer high quality educational resources for free. To make a donation or to vi…

**near_miss** — `Q066` “Why did it take about 30 years for the kernel idea to be appreciated?” (answer 48:17–49:19, top-1 47:58)

> answer: Was this the first time anybody tried a kernel? Vapnik actually had the idea in his thesis, but never thought it was very important. As soon as it was shown to work in the early 90s on the problem of …
>
> top-1: So, Vapnik's colleague, who's working on this problem of handwritten recognition, decides to try a support vector machine with a kernel in which n equals 2, just slightly nonlinear. Works like a charm…

**near_miss** — `Q128` “What's the difference between the reduced economy SVD and the full SVD with extra zeros?” (answer 42:20–45:01, top-1 41:54)

> answer: So let me write out A is the u's times the sigma's sigma's 1 to r times the v's, v transpose, v1 transpose down to vr transpose. So those are across. Yeah, actually, what I've written here, so you cou…
>
> top-1: But of course, what we'll do next time, starting right away, is use SVD. And let me tell you even today the most important pieces of the SVD. So what do I mean by pieces of the SVD? I've got one more …

## Segmentation: missed boundaries that were near misses (±2 sentences)

| method | missed | near misses | share |
|---|---|---|---|
| fixed | 10808 | 3930 | 36% |
| texttiling | 10842 | 2438 | 22% |
| embedding | 10587 | 2282 | 22% |
