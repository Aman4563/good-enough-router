# Recorded runs made by others

This project also reads runs that other people made and published. We ran none of these models and paid
for none of these runs. This page says which runs they are, what they record, what is missing or wrong in
them, and what we leave out. We read them on 2026-12-25. [`runs.lock.json`](../runs.lock.json) holds the
revisions, hashes and counts, and [data and model terms](DATA_TERMS.md) the licences and whom to credit.
A set-up, below, is a model with its settings and, for issues, the agent program around it.

## Which runs

| Collection | Made by | What it holds | Size |
|---|---|---|---|
| [OpenHands Index](https://huggingface.co/datasets/OpenHands/openhands-index) | OpenHands | 34 models, each run once with the OpenHands agent on 1,217 tasks of five kinds | 40,643 runs, 0.4 MB |
| [SWE-rebench leaderboard runs](https://huggingface.co/datasets/nebius/SWE-rebench-leaderboard-trajectories) | Nebius | 30 models in 52 set-ups on 221 issues created from March to June 2026, mostly five runs each | 27,348 runs, 673 MB |
| [Results of the Berkeley Function-Calling Leaderboard](https://github.com/HuanzhiMao/BFCL-Result) | A maintainer of the leaderboard | The answers of 62 to 120 set-ups on each of 17 days, from October 2024 to December 2025 | Up to 5 GB a day |
| [That leaderboard's requests and checker](https://github.com/ShishirPatil/gorilla/tree/main/berkeley-function-call-leaderboard) | The Gorilla project at UC Berkeley | 2,251 requests from real users of tools, and 800 conversations | 9 MB |

## What is recorded

- **OpenHands Index:** whether each task was solved, and a cost in dollars. The index worked the cost out
  from token counts and one price list per model.
- **SWE-rebench:** whether the issue was solved, how the run ended, tokens in 99.8% of runs, dollars in 45%.
- **Function-calling leaderboard:** each answer with its tokens and seconds, and which requests failed the
  leaderboard's own checker. No dollars.

## What was public, and what we have looked at

**All totals were public before we began.** Each collection has an open ranking, so we can't claim to know
nothing about how these models compare. What we kept apart is how each single task went. One task in five
is used to plan: those whose id has a SHA-256 that 5 divides, and exact repeats of them. The rest stays
unread until the rules of the study are written down. It is split into five parts by hash. Requests whose
tools have the same names stay in one part, and so do the four conversations of a scenario. A tool that
also stands in another set of names isn't kept apart: 1,256 unread requests share one with another part.

| Kind of work | All | Looked at | Unread |
|---|---|---|---|
| Issues of known Python projects | 500 | 107 | 393 |
| Writing a test for such an issue | 433 | 96 | 337 |
| Issues with pictures | 103 | 22 | 81 |
| Research questions | 165 | 27 | 138 |
| Whole libraries | 16 | 3 | 13 |
| New issues, Python | 110 | 26 | 84 |
| New issues, five languages | 111 | 18 | 93 |
| Users' requests for a tool | 2,251 | 460 | 1,791 |
| Conversations with tools | 800 | 238 | 562 |

For an unread task our programs keep only whether a mark, a cost or a token count is there. `goodenough runs
count` adds up rows and gaps, and stops if a share or a price is about to be shown. One exception: before
this split existed, we worked out a few totals over all tasks, such as how many new issues nobody solved.

## What is missing or wrong

- **OpenHands Index.** Every model ran once, so chance can't be measured. 475 marks and 436 costs are
  missing, and 500 costs are zero, which we also count as missing. One model has almost no marks for
  writing tests, and one lacks 99 of those 433 tasks. The models ran on different versions of the agent.
  For one model the price list has a wrong output price, so its costs are shared out wrongly between
  tasks. By the makers' own pages 8 of the 34 release dates aren't the day from which customers could call
  the model. Two of these are about a month off, the others up to five days.
- **SWE-rebench.** In one set-up the name and the recorded model disagree. One ended in a technical error
  in 510 of 546 runs, and another in 129 of 547. Token counts don't mean the same in every agent program:
  some count cached input as part of the input and some beside it. The effort level is mostly not stated,
  and for the 110 Python issues neither is the day of the run.
- **Function-calling leaderboard.** The requests changed over time: 201 of the 800 conversations by August
  2025 and all of them by November. Until 29 December 2024 the failed requests of users are listed by their
  position and not by their id, and our reader refuses those lists. The answers of that last day are the
  same files as on 18 January 2025, where the lists have ids. For 884 requests no tool fits, and there a
  technical error counts as right. Two makers' token counts leave out a part that is paid for: one the
  thinking, one the cached input of conversations.

## What we leave out

- The set-up whose name and model disagree, and the one that mostly ended in technical errors.
- A set-up in any kind of work where more than 5% of its marks are missing.
- The leaderboard's other categories, such as made-up requests, web search and memory.
- Days on which the leaderboard asked other questions than the pinned ones. That leaves 13 days for users'
  requests, from 29 December 2024, with at most 11 of the 2,251 changed, and 11 days for conversations,
  from 6 December 2024 to 14 June 2025.
- Published totals. Our programs open no table of them, and drop the one above each list of failures.
- Answers, patches and whole runs. We don't publish any.

## Getting the files

```
goodenough runs fetch                          # the small files, 9 MB
goodenough runs fetch rebench                  # 0.7 GB
goodenough runs fetch bfcl --day 2025-06-14    # up to 5 GB a day once unpacked
goodenough runs count                          # count again and compare with runs.lock.json
```

A file that isn't the pinned one is refused, and a download that stopped goes on where it was.
