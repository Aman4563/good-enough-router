# good-enough-router

Measure which cheaper LLM setup keeps quality, then route each prompt to it.

> **Status:** early stage. Nothing has been measured yet, so there are no results here.

## The idea

Teams often pick one large model with every setting turned up and use it for every request. Some of
those requests would get an equally good answer from a smaller or faster setup. This project aims to:

1. run the same prompts through several setups on one machine and grade the answers with fixed rules;
2. test whether a cheaper setup keeps quality within a margin fixed before the test data is used;
3. choose a setup for each prompt, and check whether that beats simply fixing one per kind of work.

A setup that can't be shown to keep quality will be reported as "not shown". If choosing per prompt
doesn't help, this page will say so.

[How prompts are chosen and answers are graded](docs/method.md) gives the rules, where they are strict,
and which ways of cheating still beat them.

## Licence

The code is under the [Apache License 2.0](LICENSE).
Datasets and models keep their own licences,
listed in [data and model terms](docs/DATA_TERMS.md).
