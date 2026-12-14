# Error analysis — fixed_71s + hybrid (dev)

25 top-1 misses out of 50 queries; 25 labelled by hand.

Auto category agrees with the manual label on 19/25.

| category | auto | manual |
|---|---|---|
| asr_suspect | 7 | 1 |
| near_miss | 6 | 6 |
| ranking | 6 | 10 |
| lexical_gap | 5 | 7 |
| no_segment_can_hit | 1 | 1 |

## Examples

**lexical_gap** — `Q001` “After finding the distances how do I recover the actual sequence of stops taken?” (answer 3:14–3:50, top-1 43:21)

> answer: And one last thing that is important to reconstruct the path is the notion of a predecessor. And pi v is the predecessor of v in the shortest path from s to v. And you can follow this predecessor chai…
>
> top-1: It's sort of a mixed breadth -first, depth -first search. You do a breadth -first search when you're given a particular vertex, and you look at all of the vertices that you can reach from that vertex.…

**lexical_gap** — `Q015` “What two groups of nodes does the procedure maintain, settled versus still pending?” (answer 33:29–35:14, top-1 4:04)

> answer: So let's take a look at the pseudocode for Dijkstra. So g is your graph. w are the weights. Small s is the starting vertex. We're going to initialize g and s, which means we just mark s as a starting …
>
> top-1: let's put down a few weights here. And what you do is potentially relax the edges that go out of s. And this notion of relaxation that I'll write out formally in a minute, we looked at it last time, i…

**near_miss** — `Q005` “What does the triangle inequality say about delta s v, delta s u, and delta u v?” (answer 10:52–12:38, top-1 10:22)

> answer: Now, we can say by the triangle inequality that I talked about late in last week's lecture, you have delta Sv less than or equal to delta S comma u plus delta u comma v. And what is that? Well, that j…
>
> top-1: su. you, and we're going to do this relaxation operation. So it's like a base case is that this is correct. And now we want to show that that relaxation operation doesn't make d of v incorrect. And so…

**near_miss** — `Q030` “How can engineered DNA pieces with sticky ends attach to each other and compute something?” (answer 14:23–16:26, top-1 14:07)

> answer: Cool, all right, now I want to talk about something completely different which is self -assembly. A fun thing you can do with DNA, which we all have, just pick out some cool DNA strands and design the…
>
> top-1: It's a lot of fun, and there's a really interesting algorithm here also for computing the crease pattern, how to fold your piece of paper to align. In fact, any graph you draw on a piece of paper, you…

**ranking** — `Q006` “How can a two-edge route be shorter than a direct edge without violating the triangle inequality?” (answer 12:39–13:34, top-1 11:39)

> answer: Notice that what I have here here is something where going from S to A to B is actually shorter than going from S to B. But these are single edges we're talking about. These are weights we're talking …
>
> top-1: It could be a single edge. But we think of this as a path between s and v. This is a path between s and u. This is a path between u and v. And in particular, if there's a way of getting from S to U an…

**ranking** — `Q007` “How does the induction proof show relaxation never pushes d of v below delta?” (answer 13:37–17:14, top-1 7:54)

> answer: So OK, so that's half the proof here. What I've done is assume that du is correct. And I've used the triangle inequality, or I just written this down. Now, someone do the last step or the second to la…
>
> top-1: So we want relaxation to be safe, and we can fairly easily prove a simple lemma using induction that says that the relaxation operation, and it doesn't matter what sequence you relax things. This is a…

**no_segment_can_hit** — `Q026` “What does the Origamizer software do and how efficient is its crease pattern?” (answer 8:12–8:46, top-1 7:55)

> answer: And one of the cool ways these days are just invented by Tomohiro Atachi and then analyzed by the two of us. It's called Origamizer. It's free software. where you take a 3D model and you can, it makes…
>
> top-1: And then that was back in the 90s, late 90s, one of the first results in computational origami. And in modern times, we look for better algorithms that are more efficient, that try to minimize the sca…

**asr_suspect** — `Q061` “How can an SVM handle data that cannot be separated by a straight line?” (answer 41:19–44:14, top-1 3:52)

> answer: But then a powerful idea comes to the rescue. When stuck, switch to another perspective. So if we don't like the space that we're in because it gives us samples that are not linearly separable, then W…
>
> top-1: So maybe what we ought to do is we ought to draw our straight line in here, sort of like this. And that line is drawn with a view toward putting in the widest street that separates the positive sample…

**asr_suspect** — `Q093` “Why fit a single-parameter Poisson to sibling counts instead of estimating each probability separately?” (answer 10:09–14:41, top-1 53:41)

> answer: But the problem is, if my sample size is not huge, here I have seven numbers to estimate. And if I have, you know, 20 observations, the ratio is not really in my favor, right? I mean, you know, 20 obs…
>
> top-1: Remember, well -specified says that the true distribution is one of the distribution in these parametric families of distribution. The true distribution of my siblings is actually a Poisson with some …

## Segmentation: missed boundaries that were near misses (±2 sentences)

| method | missed | near misses | share |
|---|---|---|---|
| fixed | 10808 | 3930 | 36% |
| texttiling | 10842 | 2438 | 22% |
| embedding | 10587 | 2282 | 22% |
