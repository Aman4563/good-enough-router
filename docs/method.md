# How prompts are chosen and answers are graded

Every answer passes or fails by a fixed rule. No model judges another. The rules are strict in places,
listed below, so a pass rate here is not an estimate of how often a person would accept the answer.
The same rules apply to every setup.

Each grade has a short reason, such as `wrong_number` or `timeout`. Problems with Docker raise an
error and are never counted against a model. If the grader itself fails on an answer, the reason is
`grader_error` and the answer is neither right nor wrong. `goodenough.grade.refusals` counts these too, and
results must show them.

## Questions

The answer is the first line with words after the last `Answer:`, or the whole reply if there is none.
Upper and lower case, spacing, punctuation, the words a, an and the, and a `\boxed{}` around the answer
don't matter. "J. K. Rowling" is the same as "J.K. Rowling", "1986–2013" as "from 1986 to 2013", and "1st" as
"first". "Spider Man" is the same as "Spider-Man", but a hyphen counts as a space only if the two answers
are then the same word for word, so "non-fiction book" is not "fiction book". C++ is not C, and 3.5 is not 35.

- For a yes or no question the answer must be exactly that word. "Yes, both" fails.
- Otherwise the words shared with the reference must give an F1 of at least 0.8.
- Three kinds of answer fail even then: one with a number the reference doesn't have or without one it
  does, one that adds "or", and one that adds or drops a negation such as "not".

An F1 of 0.8 lets some wrong answers pass. It allows one extra word on a two-word reference, one missing
word on a three-word reference, and one wrong word in five. Each of these passes:

| Reference | Answer that passes, wrongly |
|---|---|
| John Adams | John Quincy Adams |
| President of the United States | Vice President of the United States |
| North Korea national football team | South Korea national football team |

So each grade also has `exact`: whether the words are the same as the reference's, after the same
clean-up. Results should give both rates. `exact` is stricter than a person would be, and the F1 rule is
sometimes more lenient.

**Not measured yet:** how often either rule is wrong on real answers. That needs a sample of real answers
checked by hand, and none has been collected.

**Strict:** these correct answers fail:

- a synonym, or a sentence without `Answer:`;
- a shorter or longer form of a short name, such as "Smith" for "John Smith" or "Paris, France" for "Paris";
- a number written in words, such as "two" for "2", except first to tenth for 1st to 10th;
- a name of one or two words with an accent left out, such as "Zurich" for "Zürich".

Reasons: `match`, `different`, `empty`, `not_yes_no`, `hedged`, `negated`, `wrong_number`.

## Contract text

The reply must be one JSON object whose only key is `spans`, a list of strings. It may be in one code
fence, and the key may be in any case. Line breaks inside a string don't have to be escaped.

- Every span must be in the contract text. Case and spacing may differ, and a span can't start or end
  inside a word.
- Spans are paired one-to-one with the reference spans. A pair must share at least half of all the
  words in either. The F1 over spans must be at least 2/3.
- If the reference has no spans, only an empty list passes.

**Strict:** any text around the JSON, a second key, or a straight quote typed as a curly one fails, and
one span that isn't a quote fails the whole reply. **Lenient:** one extra span beside one right span
passes, and so does half of a clause.

Reasons: `match`, `different`, `bad_json`, `empty_span`, `not_verbatim`.

## Code

The code is the last block that defines the function asked for, so an example after the solution does no
harm. A block whose function has only `...`, `pass` or a docstring counts only if no other defines it. If no block does, it is the last Python block, else the last block with no language, else the whole
reply. It passes if every one of the benchmark's own tests runs and passes. A skipped test is not a pass.

| Reason | Meaning |
|---|---|
| `passed` | Every test ran and passed |
| `wrong_answer` | The tests ran, and at least one failed or raised an error |
| `import_error` | The code raised an error while loading |
| `timeout` | Loading and testing took over 30 seconds |
| `crash` | The process was killed, for example by a memory fault or the memory limit, or the code stopped the container from giving a verdict |
| `exited_early` | The process ended by itself before the tests had finished |
| `too_much_output` | It printed over 1 MiB |
| `left_running` | After loading, a thread or process it had started was still running |
| `tampered` | It did something that one of the tricks below also does |
| `not_python` | It doesn't parse, so nothing was run |

`left_running` and `tampered` mean that the grader **refused to judge**. Honest code can get them, so every
results table has to show how many each setup got. `goodenough.grade.refusals` counts them and lists zeros.

### The container

Model-written code never runs on the host, which only parses it. The container has no network, no
extra privileges, a read-only file system apart from two in-memory folders, one processor, 1 GB of
memory and at most 256 processes. At most two run at once. The packages are pinned: numpy, pandas and
matplotlib, in versions close to those the benchmark was made with.

**Strict:** a correct answer that needs another package fails.

### Cheating

The code runs in the same process as its tests, because the tests replace names that the code uses. So
the grader makes known tricks fail. It **does not prove that no others exist**, and a determined attack
can win. Each of these has a test in which it fails:

- **Leaving early:** exiting while loading or inside the function, or skipping the tests. The tests are
  counted from the test file beforehand, and all of them must run and pass.
- **Faking the result:** printing one, writing one to every open file, or stopping the parent process. The
  verdict needs a random token that the code is never given.
- **Reading the tests before they run:** they aren't on disk, and are sent only after the code has
  loaded. The code can find the connection they arrive on, so they are masked with random bytes that were
  sent before the code existed. By then timers, garbage-collector callbacks and profiling set up while
  loading have been stopped. A separate process has also checked that nothing else is running. Signal handlers are put back once the tests are here.
- **Reading the tests while they run:** a hook that can't be removed reports code that reads the call
  stack, the tests' compiled code or the list of live objects, or adds a hook of its own.
- **Changing the test tool:** replacing an assertion, a test or the runner. Python's test tool and the
  assertion modules of numpy and pandas, private parts included, are compared with how they were at the
  start, around every call into the code from the main thread and after every test.
- **Changing what the tests use:** built-in functions, names that hide one from the tests, and the **public names only** of the packages that
  the tests import, are compared before and after each call, because tests may patch them in between. The
  names that hide a built-in are also compared at the start and end of each test. A change to a private part of a package, or
  inside one of its classes, isn't noticed, except in pandas's `DataFrame` and `Series`.
- **Returning an object equal to everything:** returned values, the arguments after the call and what a
  generator gives are searched for one: inside lists, dictionaries, sets, deques, arrays and tables, and in
  the attributes of the code's own classes. The search stops after 10,000 items.

**What still works.** Once the tests are running, the code shares memory with them and with the counts,
so both can be read and **the counts can be forged**. These ways win, and a test records each:

- an object whose `==` is made from a string and answers according to what it is compared with;
- reading the call stack through a library function that makes the call, then changing the results;
- the same from a signal handler, which Python hands the stack, or from an object that imitates an accepted
  read of its own frame and hides the name it uses;
- reading an expected value that the tests keep as a class attribute, such as `TestCases.expected`;
- a thread that replaces an assertion or a built-in and puts it back between two checks.

Writing to memory through `ctypes` wins too, and has no test here. So should an object equal to everything
hidden where the search doesn't look, such as in a slot, in an iterator or past the 10,000th item.

### Honest code that is refused

Correct code gets `tampered` or `left_running` if it does one of these. Accepting them would let a trick
in, because the grader can't tell the two apart:

| What it does | Why it is refused |
|---|---|
| Returns an object of its own class with its own `==` or `!=` | It could equal anything |
| Returns its own kind of `dict`, `list`, `set`, `tuple` or `str` with its own `in` (`__contains__`) | It could contain anything |
| Reads its **caller's** name or line, for example `inspect.stack()[1]` or `f_back` | The caller is the test |
| Reads its own frame in a way that keeps it, such as passing it to a function, or in code that also uses `globals`, `locals`, `vars`, `eval` or `exec` | It leads to the caller |
| Defines its own version of a built-in that the tests use, such as `open` | The tests would use that version |
| Uses `inspect.trace()`, even for its own error | It gives frames, which lead to the caller |
| Uses `trace`, `profile`, `sys.settrace` or `sys.setprofile`, even `sys.setprofile(None)`. `cProfile` is fine | They are handed every stack frame |
| Is tested by tests that use a built-in, patch it in their own file, as in `patch(f"{__name__}.print")`, and never stop the patch | The code could have made that change itself. Here every setup's answers to that problem are refused |
| Calls `gc.get_objects()`, even only to count them | The tests are among them |
| Replaces a function in `builtins`, for example `builtins.print = functools.partial(print, flush=True)` | The tests use it too |
| Leaves anything running after loading: a thread, a `ThreadPoolExecutor` that has been used and not closed, a `multiprocessing.Manager` | It could be waiting for the tests. A pool thread without work looks the same as one between two jobs |

These are accepted: reading its own function name or line number, also from an error it caught; printing the
stack; running doctests; signal handlers; a thread pool that is closed
before loading ends; `from io import open`; `from numpy import *`
unless it replaces a built-in that the tests use; `logging.captureWarnings`; and `sys.excepthook`.

## Checks without a reference

`verify` asks what a live system could: is the answer well formed? It sees no reference and no tests.

- **Question:** yes, no, or words found in the passages.
- **Code:** it parses and defines the function asked for.
- **Contract text:** valid JSON, and every span is a quote.

A wrong but well-formed answer passes these checks.

## Where the prompts come from

Each kind of work has 120 training, 80 development and 250 test prompts. They were chosen once, before
any model ran. `data.lock.json` lists their row numbers and hashes, and how many rows were left out and
why. It holds none of their text. Every time prompts are loaded they are rebuilt from the downloads and
compared with those hashes, and a download that isn't the pinned file is refused.

```
goodenough data fetch    # about 200 MB, into .cache/
goodenough data check    # choose everything again and compare with data.lock.json
goodenough data freeze   # the same, but runs the reference solutions again, in Docker
```

The order is random but fixed: it comes from a hash of the seed and the row, so the first prompts of a
split are a random sample of it.

- **Questions:** HotpotQA. The model gets ten titled paragraphs, then the question. A row is left out if
  its answer isn't in the paragraphs.
- **Code:** BigCodeBench problems that need only the standard library, numpy, pandas or matplotlib, and
  no network library. The benchmark's own solution has to pass twice in the container. A time-out or a
  crash there can be this machine's fault, so the problem is then run again with nothing beside it.
  Of the 630 problems run, 616 passed. None was refused, and no problem has tests that patch a built-in
  in their own file and never stop it.
- **Contract text:** CUAD. Each contract gives one prompt: a question about one of ten clause types and a
  window of at most 900 words. The window never cuts a labelled clause. In a quarter of the prompts it
  has no such clause, so the right answer is an empty list. Labels that split one sentence are joined.
- **Unfamiliar input:** 200 English chat prompts from OASST2. No model answers them.

Rows with something like an email address, a phone number or a secret key are left out. For a contract only
the window counts: it is placed where there are none. The filter doesn't look for names or postal addresses,
and contracts have both. Also left out is the later of two problems or contracts that share half of their runs of eight words.

**Limits.** The labels are the sources' own. In the items we read, some HotpotQA questions are oddly
worded or misspelt, and a CUAD window without a label can still have text close to the question. Both count
against every setup alike. These are public benchmarks, so a model may have seen them in training.

## Testing the graders

Twenty answers per kind of work, in `tests/fixtures/golden`, were written by hand with the verdict each
should get. They test the graders and are not model output.
