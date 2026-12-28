# Good for now

What does a cheap choice of model cost you, on tasks it wasn't chosen by, and as newer models come out?

Formerly good-enough-router.

> **Status:** early stage, nothing has been measured yet.

[How a cheap choice is judged](docs/method.md) gives the rule and what can't be claimed.

## The data

Runs that other people made and published: the OpenHands Index by OpenHands, the SWE-rebench
leaderboard runs by Nebius, and the results of the Berkeley Function-Calling Leaderboard, with the
requests from the Gorilla project at UC Berkeley. We ran none of them.
[Recorded runs](docs/recorded-runs.md) says what is in them and what is missing.

## Fetch and count them

With [uv](https://docs.astral.sh/uv/) installed, in a clone of this repository:

```
uv sync
uv run goodfornow runs fetch    # the small files, about 9 MB
uv run goodfornow runs count    # counts them and compares with runs.lock.json
```

The two large collections are fetched only by name. `uv run goodfornow runs fetch --help` gives their
sizes.

## Licence and credits

The code is under the [Apache License 2.0](LICENSE). The runs and requests keep their owners' licences,
listed with whom to credit in [data terms](docs/DATA_TERMS.md).

The graders and prompts made for runs of our own are on the branch
[own-runs](https://github.com/Aman4563/good-for-now/tree/own-runs).
