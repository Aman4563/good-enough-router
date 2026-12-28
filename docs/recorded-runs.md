# Recorded runs made by others

This project also reads runs that other people made and published. We ran none of them and paid for none. We read them
on 2026-12-25. [`runs.lock.json`](../runs.lock.json) holds the revisions, hashes and counts, and [data and model
terms](DATA_TERMS.md) the licences and whom to credit. `goodenough runs fetch` gets the files, and `goodenough runs
count` counts again and compares. Below, a set-up is a model with its settings and, for issues, its agent program.

## Which runs

| Collection | Made by | What it holds | What is recorded | Size |
|---|---|---|---|---|
| [OpenHands Index](https://huggingface.co/datasets/OpenHands/openhands-index) | OpenHands | 34 models, each run once with the OpenHands agent on 1,216 tasks of five kinds | Whether each task was solved, and a cost in dollars | 40,642 runs, 0.4 MB |
| [SWE-rebench leaderboard runs](https://huggingface.co/datasets/nebius/SWE-rebench-leaderboard-trajectories) | Nebius | 30 models in 52 set-ups on 221 issues created from March to June 2026, mostly five runs each | Whether the issue was solved, how the run ended, tokens in 99.8% of runs, dollars in 45% | 27,348 runs, 673 MB |
| [Results of the Berkeley Function-Calling Leaderboard](https://github.com/HuanzhiMao/BFCL-Result) | A maintainer of the leaderboard | The answers of 62 to 120 set-ups on each of 17 days, from October 2024 to December 2025 | Each answer with its tokens and seconds, and which requests failed the leaderboard's own checker. No dollars | Up to 5 GB a day |
| [That leaderboard's requests and checker](https://github.com/ShishirPatil/gorilla/tree/main/berkeley-function-call-leaderboard) | The Gorilla project at UC Berkeley | 2,251 requests from real users of tools, and 800 conversations | The text of each, and which tools it may use. No runs. We don't fetch the checker | 8 MB |

## What was public, and what we have looked at

**All totals were public before we began.** Each collection has an open ranking, so we can't claim to know nothing about
how these models compare. What we kept apart is how each single task went. One task in five is used to plan: those whose
id has a SHA-256 that 5 divides, and exact repeats of them. The rest stays unread until the rules of the study are
written down. It is split into five parts by hash. Unread requests whose tools have the same names stay in one part, and
so do the unread conversations of a scenario. A tool that also stands in another set of names isn't kept apart: 1,256
unread requests share one with another part. The looked-at fifth was picked task by task, so many unread tasks have a
looked-at relative. Of the 1,791 requests 1,352 share the names of their tools with one, and 55 its exact words. Of the
562 conversations 258 share the scenario with one, and 108 its user's exact words.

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

For an unread task our programs keep only whether a mark, a cost or a token count is there, and whether the run ended in
a technical error. `goodenough runs count` adds these up per set-up over all runs, unread ones included, and refuses to
show anything else. Only our programs cover the marks: in `.cache/` all of them lie open.

Before this split existed we had worked out these totals over all tasks: how much each model solved of each kind of work
in the index, and other public runs of its 500 known issues, to check the published scores; how many new issues nobody
solved, which set-ups solved none, how the runs ended, and the average cost of a few; for up to 18 set-ups of the
leaderboard in December 2025 failed requests and why, empty answers, errors and usual token counts; for two of them
which requests failed only then or only in April. We also saw the ids of up to ten failed requests.

Until 28 December 2026 `runs.lock.json` also counted answers without an output count. One maker's program writes none
when the model says nothing. So on 26 August, 3 November and 16 December 2025 it showed 85, 46 and 55 answers to users'
requests, many unread, that called no tool, and 395, 582 and 568 runs of conversations with a silent step. It named one
set-up with 10 such answers and up to four a day with such conversations; our first count names all. Neither says which
unread tasks they were. Now a gap is a missing input count: on these days 0, 0 and 2 answers, and no conversation.

## What is missing or wrong

- **OpenHands Index.** Every model ran once, so chance can't be measured. Its costs are token counts times the model's
  prices, scaled to the average it publishes for that model and kind of work. 474 marks and 435 costs are missing. We
  count 500 costs of zero as missing too, and 16 that are one and the same average for all libraries of a model. The
  command shows these 16 both as `flat_cost` and within `no_cost`, which adds up to 451. One more row is a heading from
  a report, not a run. For writing tests one model has almost no marks, and one lacks 99 of the 433 tasks. The agent's
  version differs between models. For one model the output price is wrong, so its costs are split wrongly.
- **A missing cost there tells something.** Every looked-at run without one is unsolved on known issues (5 of 5), issues
  with pictures (18 of 18) and libraries (20 of 20, the 16 above aside). So an average over runs with a cost leaves
  failures out and flatters whoever has gaps. We compare a model by cost only where its cost is completely known.
- **Release dates there.** The day that counts is the one on which a model's maker first sold it, even if others offered
  it earlier, because we compare what makers sell. It stands in the maker's release notes, or in its announcement where
  they give no day. So 10 of the 34 dates are off: two by about a month, one by 17 days, the others by up to five.
- **SWE-rebench.** In one set-up the name and the recorded model disagree. One ended in a technical error in 510 of 546
  runs, and another in 129 of 547. Some agent programs count cached input as part of the input and some beside it. The
  effort level is mostly not stated, nor is the day of the run for the 110 Python issues.
- **Function-calling leaderboard.** The requests changed: 201 of the 800 conversations by August 2025 and all of them by
  November. Until 29 December 2024 the failed requests of users are listed by position, not by id, and our reader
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
