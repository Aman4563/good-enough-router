# Data and model terms

Every licence and revision below was checked at its source on **2026-12-22**, by reading the linked
page. No dataset or model had been downloaded at that point, so the last column says what this
project intends to publish.

## Datasets

| Source | Licence | Pinned revision | Checked | What we publish from it |
|---|---|---|---|---|
| [HotpotQA](https://huggingface.co/datasets/hotpotqa/hotpot_qa), distractor validation set | [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/), stated on the card and on the [project site](https://hotpotqa.github.io/) | `1908d6afbbead072334abe2965f91bd2709910ab` | 2026-12-22 | Row IDs, the questions used, and model answers, in files of their own under CC BY-SA 4.0. Not the passages |
| [BigCodeBench](https://huggingface.co/datasets/bigcode/bigcodebench) v0.1.4 | Apache-2.0, stated on the card | `b74c0d0bf70d2c0bc459be537895cca163007f1a` | 2026-12-22 | Row IDs, the instructions used, and model answers. Not the reference solutions or tests |
| [CUAD](https://huggingface.co/datasets/theatticusproject/cuad) v1 | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), stated on the card, in the readme and on the [project site](https://www.atticusprojectai.org/cuad). The contracts' own licence is **not confirmed**, see below | `a3c393f5d103fd0c516374e4fdff676c8176dcb1` | 2026-12-22 | Row IDs, the clause questions with the first words of each contract excerpt, and model answers, with credit to The Atticus Project |
| [OASST2](https://huggingface.co/datasets/OpenAssistant/oasst2), validation set | Apache-2.0, stated in the card's metadata only | `179dd21fc55192153d94adb0e0ce8f69e222bf75` | 2026-12-22 | Counts only. No text |

**Not confirmed: the licence of the contracts in CUAD.** The dataset and its labels are CC BY 4.0, but
the contracts were written by the companies that filed them with the US Securities and Exchange
Commission. The dataset's [readme](https://huggingface.co/datasets/theatticusproject/cuad/blob/a3c393f5d103fd0c516374e4fdff676c8176dcb1/CUAD_v1/CUAD%20v1%20ReadMe%20_%20Datasheet/CUAD_v1_README.txt)
says: "We make no representations or warranties regarding the license status of the underlying
contracts, which are publicly available and downloadable from EDGAR." So we publish only short
excerpts. Use of CUAD is also subject to its [disclaimer](https://www.atticusprojectai.org/disclaimer).

## Models

Models run on one machine and are not redistributed, except the text embedder, which the planned
site would serve to visitors' browsers.

| Source | Licence | Pinned revision | Checked | What we publish from it |
|---|---|---|---|---|
| [`qwen3.5:4b`](https://ollama.com/library/qwen3.5:4b), from [Qwen/Qwen3.5-4B](https://huggingface.co/Qwen/Qwen3.5-4B) | Apache-2.0: card, licence file and the licence text in the download | Card `851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a`. Download: see below | 2026-12-22 | Its answers and token counts |
| [`qwen3.5:9b`](https://ollama.com/library/qwen3.5:9b), from [Qwen/Qwen3.5-9B](https://huggingface.co/Qwen/Qwen3.5-9B) | Apache-2.0: card, licence file and the licence text in the download | Card `c202236235762e1c871ad0ccb60c8ee5ba337b9a`. Download: see below | 2026-12-22 | Its answers and token counts |
| [`gemma4:e4b`](https://ollama.com/library/gemma4:e4b), from [google/gemma-4-E4B-it](https://huggingface.co/google/gemma-4-E4B-it) | Apache-2.0: card, the [licence page](https://ai.google.dev/gemma/docs/gemma_4_license) it links to, and the licence text in the download | Card `4ecc2ba63bcac23ba4a767fc87025b1450f84c9c`. Download: see below | 2026-12-22 | Its answers and token counts |
| [Xenova/bge-small-en-v1.5](https://huggingface.co/Xenova/bge-small-en-v1.5), the text embedder | **Not confirmed for this copy.** It states no licence. The original it was converted from, [BAAI/bge-small-en-v1.5](https://huggingface.co/BAAI/bge-small-en-v1.5), is MIT | `ea104dacec62c0de699686887e3f920caeb4f3e3` (original: `5c38ec7c405ec4b44b94cc5a9bb96e735b38267a`) | 2026-12-22 | Vectors computed from the prompts. The site would also serve the model file, with the original's MIT notice |

### Which download of each model

A model tag can move, and each of these three tags offers two builds with different files. The card
revision identifies the original weights, not the file that runs. These are the builds the model
pages listed on 2026-12-22:

| Tag | `llamacpp` build | `mlx` build |
|---|---|---|
| `qwen3.5:4b` | `d8b0f5e9760c`, 3.3 GB | `7f3251fa6878`, 4.0 GB |
| `qwen3.5:9b` | `56671c2ab938`, 6.6 GB | `d63f830f28d5`, 7.6 GB |
| `gemma4:e4b` | `dc35e8d9c606`, 6.6 GB | `eb2177adf764`, 9.5 GB |

**Not confirmed:** which of the two builds the test machine will receive, and whether the card
revisions above are the ones the builds were made from. The full digest of the build that is used
will be recorded when it is downloaded.

## Rules

- **The code licence covers the code only.** The [Apache License 2.0](../LICENSE) of this repository
  does not cover text that comes from a dataset.
- **Text derived from HotpotQA stays under CC BY-SA 4.0.** It is kept in its own files, each with
  that notice and credit to the HotpotQA authors, and is never mixed into files under another
  licence.
- **Raw downloads are never committed.**
- **No chat prompt is published.** OASST2 is used only to test how the router treats unfamiliar
  input.
