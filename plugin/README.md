# Plugin (OWNER: Abhishek)

Single-page demo (not a full browser extension): JS snippet that POSTs the query to the
FastAPI backend (`POST /search`, see `docs/interfaces.md`) and sets the video player's
`currentTime` to `results[0].segment.start`. Also render the ranked list (start time + title)
and the segment-boundary ticks from `GET /lectures/{id}/segments`.
