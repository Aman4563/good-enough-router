# Data terms

This page lists the licence and revision that each source stated when we read it, on **2026-12-25**.
One point could not be confirmed: which of two licences the OpenHands Index has. It is marked below.
The last column says what this project intends to publish.

## Recorded runs

Other people made these runs. [Recorded runs](recorded-runs.md) says what is in them. `runs.lock.json`
holds the SHA-256 of each file, and git's own hash of each day's folder for the leaderboard's results.

| Source | Licence | Pinned revision | Checked | What we publish from it |
|---|---|---|---|---|
| [OpenHands Index](https://huggingface.co/datasets/OpenHands/openhands-index) | Apache-2.0, stated in the card's metadata only. **Not confirmed**, see below | `db6504dfbb2ac2c905c71f73f430bf9cfdc55018` | 2026-12-25 | Task IDs, marks and costs, and what we work out from them, with credit to the OpenHands Index |
| [SWE-rebench leaderboard runs](https://huggingface.co/datasets/nebius/SWE-rebench-leaderboard-trajectories) | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), stated on the card and in its `LICENSE` and `LEGAL.md`. It covers the collection and Nebius's own material | `ed7fa382d5a6bbdd1524a0fde184f76fc88982e8` | 2026-12-25 | Issue IDs, marks, token counts and costs, with credit to Nebius, a link to the licence and a note of what we changed. No code and no answers, which keep their owners' terms |
| [Results of the Berkeley Function-Calling Leaderboard](https://github.com/HuanzhiMao/BFCL-Result) | [Apache-2.0](https://github.com/HuanzhiMao/BFCL-Result/blob/cadd76a8dc62984e7bf15ecaf358f070bae745cc/LICENSE) "unless otherwise noted", stated in the readme | `cadd76a8dc62984e7bf15ecaf358f070bae745cc` | 2026-12-25 | Request IDs, marks and token counts, with credit to the leaderboard. No answers |
| [That leaderboard's requests and checker](https://github.com/ShishirPatil/gorilla/tree/main/berkeley-function-call-leaderboard) | [Apache-2.0](https://github.com/ShishirPatil/gorilla/blob/aed2de1fd9a2cc3f510e928952e19242a088ce63/LICENSE) | Users' requests and checker `aed2de1fd9a2cc3f510e928952e19242a088ce63`, conversations `1bb65c95e6dd49286eb427b308e6c91001e98ae9` | 2026-12-25 | Request IDs, hashes and counts, with credit to the leaderboard. No text |

**Not confirmed: which licence the OpenHands Index has.** The card's metadata says Apache-2.0. The
[repository it is made from](https://github.com/OpenHands/openhands-index-results/tree/3015ac612e7196f428e6e8a3948965d32d9a3331)
says "MIT License - See repository for details." and has no licence file. By our reading, which isn't legal
advice, both allow what we publish as long as we give credit.

## Rules

- **The code licence covers the code only.** The [Apache License 2.0](../LICENSE) of this repository
  does not cover what comes from a source listed above.
- **Raw downloads are never committed.**
