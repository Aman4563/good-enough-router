# Data and model terms

This page lists the licence and revision that each source stated when we read it: the datasets and models
on **2026-12-22**, the recorded runs on **2026-12-25**. Three points could not be confirmed: the licence of
the contracts in CUAD, which card revision each local model was built from, and which of two licences the
OpenHands Index has. All are marked below. The last column says what this project intends to publish.

The datasets and the original embedder were downloaded on 2026-12-23, at the revisions below.
`data.lock.json` and `models.lock.json` hold the SHA-256 of each file. The three local models have not
been downloaded yet.

## Datasets

| Source | Licence | Pinned revision | Checked | What we publish from it |
|---|---|---|---|---|
| [HotpotQA](https://huggingface.co/datasets/hotpotqa/hotpot_qa), distractor validation set | [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/), stated on the card and on the [project site](https://hotpotqa.github.io/) | `1908d6afbbead072334abe2965f91bd2709910ab` | 2026-12-22 | Row IDs, the questions used, and model answers, in files of their own under CC BY-SA 4.0. Not the passages |
| [BigCodeBench](https://huggingface.co/datasets/bigcode/bigcodebench) v0.1.4 | Apache-2.0, stated on the card | `b74c0d0bf70d2c0bc459be537895cca163007f1a` | 2026-12-22 | Row IDs, the instructions used, and model answers. Not the reference solutions or tests |
| [CUAD](https://huggingface.co/datasets/theatticusproject/cuad) v1 | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), stated on the card, in the readme and on the [project site](https://www.atticusprojectai.org/cuad). The contracts' own licence is **not confirmed**, see below | `a3c393f5d103fd0c516374e4fdff676c8176dcb1` | 2026-12-22 | Counts, hashes, and row IDs (a contract's position in the file, the clause type and where the window starts), with credit to The Atticus Project. No contract text, and no model answers, because they quote it |
| [OASST2](https://huggingface.co/datasets/OpenAssistant/oasst2), validation set | Apache-2.0, stated in the card's metadata only | `179dd21fc55192153d94adb0e0ce8f69e222bf75` | 2026-12-22 | Counts, and one hash of the whole selection. No text |

**Not confirmed: the licence of the contracts in CUAD.** The dataset and its labels are CC BY 4.0, but
the contracts were written by the companies that filed them with the US Securities and Exchange
Commission. The dataset's [readme](https://huggingface.co/datasets/theatticusproject/cuad/blob/a3c393f5d103fd0c516374e4fdff676c8176dcb1/CUAD_v1/CUAD%20v1%20ReadMe%20_%20Datasheet/CUAD_v1_README.txt)
says: "We make no representations or warranties regarding the license status of the underlying
contracts, which are publicly available and downloadable from EDGAR." Until that is settled, we
publish no contract text. Use of CUAD is also subject to its [disclaimer](https://www.atticusprojectai.org/disclaimer).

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

## Models

The three local models run on one machine and are not redistributed. The planned site would serve the
text embedder to visitors' browsers.

| Source | Licence | Pinned revision | Checked | What we publish from it |
|---|---|---|---|---|
| [`qwen3.5:4b`](https://ollama.com/library/qwen3.5:4b), from [Qwen/Qwen3.5-4B](https://huggingface.co/Qwen/Qwen3.5-4B) | Apache-2.0: card, licence file and the licence text in the download | Card `851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a`. Download: see below | 2026-12-22 | Its token counts, and its answers except on CUAD |
| [`qwen3.5:9b`](https://ollama.com/library/qwen3.5:9b), from [Qwen/Qwen3.5-9B](https://huggingface.co/Qwen/Qwen3.5-9B) | Apache-2.0: card, licence file and the licence text in the download | Card `c202236235762e1c871ad0ccb60c8ee5ba337b9a`. Download: see below | 2026-12-22 | Its token counts, and its answers except on CUAD |
| [`gemma4:e4b`](https://ollama.com/library/gemma4:e4b), from [google/gemma-4-E4B-it](https://huggingface.co/google/gemma-4-E4B-it) | Apache-2.0: card, the [licence page](https://ai.google.dev/gemma/docs/gemma_4_license) it links to, and the licence text in the download | Card `4ecc2ba63bcac23ba4a767fc87025b1450f84c9c`. Download: see below | 2026-12-22 | Its token counts, and its answers except on CUAD |
| [BAAI/bge-small-en-v1.5](https://huggingface.co/BAAI/bge-small-en-v1.5), the text embedder | MIT, stated on the card, which links to the [licence file](https://github.com/FlagOpen/FlagEmbedding/blob/master/LICENSE) | `5c38ec7c405ec4b44b94cc5a9bb96e735b38267a` | 2026-12-22 | Vectors computed from the prompts, and our own ONNX export of the model, with its MIT notice |

The original repository also holds an ONNX file at full precision. We pin that file and its tokenizer, and
will make the smaller file that we serve from it. A ready-made conversion exists at
[Xenova/bge-small-en-v1.5](https://huggingface.co/Xenova/bge-small-en-v1.5), but it states no licence,
so we don't serve it.

### Which build of each model

A model tag can move, and each of these three offers two builds, `llamacpp` and `mlx`, with different
files. We will use the `llamacpp` builds and pin each one by its full digest when it is downloaded. On
2026-12-22 the public model pages listed them as follows. The longer tag had the same ID as the
`llamacpp` build and offered no other build, so the configurations use the longer tags.

| Tag | Longer tag | ID of the `llamacpp` build | Size |
|---|---|---|---|
| `qwen3.5:4b` | [`qwen3.5:4b-q4_K_M`](https://ollama.com/library/qwen3.5:4b-q4_K_M) | `d8b0f5e9760c` | 3.3 GB |
| `qwen3.5:9b` | [`qwen3.5:9b-q4_K_M`](https://ollama.com/library/qwen3.5:9b-q4_K_M) | `56671c2ab938` | 6.6 GB |
| `gemma4:e4b` | [`gemma4:e4b-it-q4_K_M`](https://ollama.com/library/gemma4:e4b-it-q4_K_M) | `dc35e8d9c606` | 6.6 GB |

**Not confirmed:** whether these builds were made from the card revisions above. The card revision
identifies the original weights, not the file that runs.

## Rules

- **The code licence covers the code only.** The [Apache License 2.0](../LICENSE) of this repository
  does not cover text that comes from a dataset.
- **Text derived from HotpotQA stays under CC BY-SA 4.0.** It is kept in its own files, each with
  that notice and credit to the HotpotQA authors, and is never mixed into files under another
  licence.
- **Raw downloads are never committed.**
- **No chat prompt is published.** OASST2 is used only to test how the router treats unfamiliar
  input.
