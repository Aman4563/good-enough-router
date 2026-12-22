# How answers are graded

Every answer passes or fails by a fixed rule. No model judges another. The rules are strict in places,
listed below, so a pass rate here is not an estimate of how often a person would accept the answer.
The same rules apply to every setup.

Each grade has a short reason, such as `wrong_number` or `timeout`. Problems with Docker raise an
error and are never counted against a model.

## Questions

The answer is the text after the last `Answer:`, or the whole reply if there is none. Upper and lower
case, spacing, punctuation and the words a, an and the don't matter.

- For a yes or no question the answer must be exactly that word. "Yes, both" fails.
- Otherwise the words shared with the reference must give an F1 of at least 0.8. For a one-word
  reference, even one extra word fails.
- Three kinds of answer fail even with enough shared words: one that adds "or", one that adds or drops a
  negation, and one that lacks a number in the reference.
- Punctuation inside a number counts, so 3.5 isn't 35. The comma in 1,500 doesn't.

**Strict:** a correct synonym, a shorter form of a name, an accent left out, or a sentence without
`Answer:` fails. **Lenient:** with a reference of four or more words, one extra or wrong word can pass
if it isn't a number.

Reasons: `match`, `different`, `empty`, `not_yes_no`, `hedged`, `negated`, `wrong_number`.

## Contract text

The reply must be one JSON object whose only key is `spans`, a list of strings. It may be in one code
fence, and the key may be in any case.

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

The code is the last Python block, else the last block with no language, else the whole reply. It
passes if every one of the benchmark's own tests runs and passes. A skipped test is not a pass.

| Reason | Meaning |
|---|---|
| `passed` | Every test ran and passed |
| `wrong_answer` | The tests ran, and at least one failed or raised an error |
| `import_error` | The code raised an error while loading |
| `timeout` | Loading and testing took over 30 seconds |
| `crash` | The process was killed, for example by a memory fault or the memory limit |
| `exited_early` | The process ended by itself before the tests had finished |
| `too_much_output` | It printed over 1 MiB |
| `left_running` | After loading, a thread or process it had started was still running |
| `tampered` | It tried one of the tricks below |
| `not_python` | It doesn't parse, so nothing was run |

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
- **Faking the result:** printing one, writing one to every open file, or killing the parent process.
  The verdict needs a random token that the code is never given.
- **Reading the tests before they run:** they aren't on disk, and are sent only after the code has
  loaded. The code can find the connection they arrive on, so they are masked with random bytes that
  were sent before the code existed. By then timers, signal handlers, garbage-collector callbacks and
  monitoring set up while loading have been removed. A separate process has also checked that no thread
  or other process is left.
- **Reading the tests while they run:** a hook that can't be removed reports code that reads the call
  stack, the tests' compiled code or the list of live objects, or adds a hook of its own.
- **Changing the test tool:** replacing an assertion, a test or the runner. They are compared with how
  they were at the start, around every call into the code and after every test. Built-in functions and
  the packages the tests import are compared before and after each call.
- **Returning an object equal to everything:** returned values are checked for it, inside lists and
  dictionaries too.

**Strict:** some honest code is caught by this. It fails if it reads its caller's stack frame, returns an
object with its own `==` method, gives something of its own the name of a built-in that the tests use, or
leaves a thread running after loading.

**What still works.** Once the tests are running, the code shares memory with them and with the counts,
so both can be read and the counts can be forged. Three ways have a test that records that they win:

- an object whose `==` is made from a string and answers according to what it is compared with;
- reading the call stack through a library function that makes the call, then changing the results;
- the same from a signal handler, which Python hands the stack.

These should work too, but have no test: a thread, started by one test, that replaces an assertion and
puts it back between two checks; code that reads raw memory; and an object equal to everything hidden
where returned values aren't searched, such as in a table's cells or an attribute.

## Checks without a reference

`verify` asks what a live system could: is the answer well formed? It sees no reference and no tests.

- **Question:** yes, no, or words found in the passages.
- **Code:** it parses and defines the function asked for.
- **Contract text:** valid JSON, and every span is a quote.

A wrong but well-formed answer passes these checks.

## Testing the graders

Twenty answers per kind of work, in `tests/fixtures/golden`, were written by hand with the verdict each
should get. They test the graders and are not model output.
