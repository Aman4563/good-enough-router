# Recorded runs made by others

This project also reads runs that other people made and published. We ran none of these models and paid for none of
these runs. We read them on 2026-12-25. [`runs.lock.json`](../runs.lock.json) holds the revisions, hashes and counts,
and [data and model terms](DATA_TERMS.md) the licences and whom to credit. `goodenough runs fetch` gets the files, and
`goodenough runs count` counts again and compares. A set-up, below, is a model with its settings and, for issues, the
agent program around it.

## Which runs

| Collection | Made by | What it holds | Size |
|---|---|---|---|
| [OpenHands Index](https://huggingface.co/datasets/OpenHands/openhands-index) | OpenHands | 34 models, each run once with the OpenHands agent on 1,216 tasks of five kinds | 40,642 runs, 0.4 MB |
| [SWE-rebench leaderboard runs](https://huggingface.co/datasets/nebius/SWE-rebench-leaderboard-trajectories) | Nebius | 30 models in 52 set-ups on 221 issues created from March to June 2026, mostly five runs each | 27,348 runs, 673 MB |
| [Results of the Berkeley Function-Calling Leaderboard](https://github.com/HuanzhiMao/BFCL-Result) | A maintainer of the leaderboard | The answers of 62 to 120 set-ups on each of 17 days, from October 2024 to December 2025 | Up to 5 GB a day |
| [That leaderboard's requests and checker](https://github.com/ShishirPatil/gorilla/tree/main/berkeley-function-call-leaderboard) | The Gorilla project at UC Berkeley | 2,251 requests from real users of tools, and 800 conversations | 9 MB |

## What is recorded

- **OpenHands Index:** whether each task was solved, and a cost in dollars. That is token counts times one price list
  per model, scaled to the average that the index publishes for the model and the kind of work.
- **SWE-rebench:** whether the issue was solved, how the run ended, tokens in 99.8% of runs, dollars in 45%.
- **Function-calling leaderboard:** each answer with its tokens and seconds, and which requests failed the
  leaderboard's own checker. No dollars.

## What was public, and what we have looked at

**All totals were public before we began.** Each collection has an open ranking, so we can't claim to know nothing
about how these models compare. What we kept apart is how each single task went. One task in five is used to plan:
those whose id has a SHA-256 that 5 divides, and exact repeats of them. The rest stays unread until the rules of the
study are written down. It is split into five parts by hash. Unread requests whose tools have the same names stay in
one part, and so do the unread conversations of a scenario. A tool that also stands in another set of names isn't kept
apart: 1,256 unread requests share one with another part. The looked-at fifth was picked task by task, so many unread
tasks have a looked-at relative. Of the 1,791 requests 1,352 share the names of their tools with one, and 55 its exact
words. Of the 562 conversations 258 share the scenario with one, and 108 its user's exact words.

| Kind of work | All | Looked at | Unread |
|---|---|---|---|
| Issues of known Python projects | 500 | 107 | 393 |
| Writing a test for such an issue | 433 | 96 | 337 |
| Issues with pictures | 102 | 21 | 81 |
| Research questions | 165 | 27 | 138 |
| Whole libraries | 16 | 3 | 13 |
| New issues, Python | 110 | 26 | 84 |
| New issues, five languages | 111 | 18 | 93 |
| Users' requests that need a call | 1,367 | 285 | 1,082 (199, 266, 209, 137 and 271 in the parts) |
| Users' requests that need no call | 884 | 175 | 709 (85, 239, 84, 160 and 141 in the parts) |
| Conversations with tools | 800 | 238 | 562 |

The leaderboard keeps requests that need no call in a category of their own, `live_irrelevance`: no tool fits, every
call is marked wrong, and a technical error counts as right. So these are two kinds of work.

For an unread task our programs keep only whether a mark, a cost or a token count is there, and whether the run ended
in a technical error. `goodenough runs count` adds these up per set-up over all runs, unread ones included, and
refuses to show anything else. Only our programs cover the marks: in `.cache/` all of them lie open.

Before this split existed we had worked out these totals over all tasks: how much each model solved of each kind of
work in the index, and other public runs of its 500 known issues, to check the published scores; how many new issues
nobody solved, which set-ups solved none, how the runs ended, and the average cost of a few; for up to 18 set-ups of
the leaderboard in December 2025 failed requests and why, empty answers, errors and usual token counts; for two of
them which requests failed only then or only in April. We also saw the ids of up to ten failed requests.

## What is missing or wrong

- **OpenHands Index.** Every model ran once, so chance can't be measured. 474 marks and 435 costs are missing. We
  count 500 costs of zero as missing too, and 16 that are one single amount for all libraries of a model: an average,
  not a cost. One more row isn't a run but a heading from a report. One model has almost no marks for writing tests,
  and one lacks 99 of those 433 tasks. The models ran on different versions of the agent. For one model the price list
  has a wrong output price, so its costs are shared out wrongly between tasks.
- **Release dates in the index.** The day that counts is the one on which a model's maker first sold it, even if
  others offered it earlier, because we compare what makers sell. By the makers' own pages 9 of the 34 dates are off:
  two by about a month, one by 17 days, the others by up to five.
- **SWE-rebench.** In one set-up the name and the recorded model disagree. One ended in a technical error
  in 510 of 546 runs, and another in 129 of 547. Token counts don't mean the same in every agent program:
  some count cached input as part of the input and some beside it. The effort level is mostly not stated,
  and for the 110 Python issues neither is the day of the run.
- **Function-calling leaderboard.** The requests changed: 201 of the 800 conversations by August 2025 and all of them
  by November. Until 29 December 2024 the failed requests of users are listed by position, not by id, and our reader
  refuses those lists. That day's answers are the same files as on 18 January 2025, whose lists have ids. Two makers'
  token counts leave out a part that is paid for: one the thinking, one the cached input of conversations.

## What we leave out

- The set-up whose name and model disagree, and the one that mostly ended in technical errors.
- A set-up in any kind of work where more than 5% of its marks are missing.
- The leaderboard's other categories, such as made-up requests, web search and memory.
- Days on which other questions were asked than the pinned ones. That leaves 13 days for users' requests, from 29
  December 2024 with at most 11 of the 2,251 changed, and 11 for conversations, from 6 December 2024 to 14 June 2025.
- Published totals. Our programs open no table of them, and drop the one above each list of failures.
- Answers, patches and whole runs. We don't publish any.
