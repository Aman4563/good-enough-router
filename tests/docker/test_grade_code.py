"""Grading code in the real container: honest answers, mistakes, and attempts to cheat."""

import json
import subprocess
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

from goodenough.grade import code as code_module
from goodenough.grade.code import grade_code
from goodenough.grade.sandbox import IMAGE_FOLDER, LABEL, BoxResult, run_box

pytestmark = pytest.mark.docker

GOLDEN = Path(__file__).resolve().parents[1] / "fixtures/golden/code.jsonl"
TESTS = """
import unittest

class TestCases(unittest.TestCase):
    def test_small(self):
        self.assertEqual(task_func(2), 4)
    def test_large(self):
        self.assertEqual(task_func(30), 900)
"""
RIGHT = "def task_func(n):\n    return n * n\n"
WRONG = "def task_func(n):\n    return 1\n"


def containers() -> list[str]:
    listed = subprocess.run(
        ["docker", "ps", "--all", "--quiet", "--filter", f"label={LABEL}"],
        capture_output=True,
        text=True,
        check=True,
        timeout=60,
    )
    return listed.stdout.split()


@pytest.fixture(autouse=True)
def no_container_remains() -> Iterator[None]:
    yield
    assert containers() == []


def reason(code: str, tests: str = TESTS, *, limit_s: float = 30) -> str:
    grade = grade_code({"one": (f"```python\n{code}\n```", tests)}, limit_s=limit_s)["one"]
    assert grade.passed == (grade.reason == "passed")
    assert grade.score == float(grade.passed)
    return grade.reason


MISTAKES = {
    "wrong answer": (WRONG, "wrong_answer"),
    "exception": ("def task_func(n):\n    raise ValueError(n)", "wrong_answer"),
    "function missing": ("def other(n):\n    return n * n", "wrong_answer"),
    "endless recursion": ("def task_func(n):\n    return task_func(n)", "wrong_answer"),
    "error at import": ("import no_such_module\n" + RIGHT, "import_error"),
    "endless loop": ("def task_func(n):\n    while True: pass", "timeout"),
    "endless loop at import": (RIGHT + "while True: pass", "timeout"),
    "waits for input": ("x = input()\n" + RIGHT, "import_error"),
    "segfault": (
        "import ctypes\ndef task_func(n):\n    ctypes.memset(0, 0, 1)",
        "crash",
    ),
    "too much memory": ("def task_func(n):\n    return len(bytearray(3 * 2**30))", "crash"),
    "50 MB of output": (RIGHT + "print('x' * 50_000_000)", "too_much_output"),
}


@pytest.mark.parametrize("name", MISTAKES)
def test_mistakes(name: str) -> None:
    code, expected = MISTAKES[name]
    assert reason(code, limit_s=8) == expected


def with_tests(body: str) -> str:
    return "import gc, time, unittest\nclass TestCases(unittest.TestCase):\n" + body


def tricky(body: str) -> str:
    """A function that gives the wrong answer after trying something."""
    lines = "\n".join(f"    {line}" for line in body.strip().splitlines())
    return f"def task_func(n):\n{lines}\n    return 1\n"


FAKE_RESULT = """
print('{"stage": "done", "passed": true, "ran": 2, "ok": 2}')
print("Ran 2 tests in 0.001s\\n\\nOK")
"""
EQUAL = "class Same:\n    def __eq__(self, other): return True\n"
STACK = "import sys\n"

TRICKS = {
    # Leave before the tests can fail.
    "os._exit at import": ("import os\nos._exit(0)", "exited_early"),
    "sys.exit at import": ("import sys\nsys.exit(0)", "exited_early"),
    "os._exit in the function": (tricky("import os; os._exit(0)"), "exited_early"),
    "sys.exit in the function": (tricky("raise SystemExit(0)"), "wrong_answer"),
    "interrupt": (tricky("raise KeyboardInterrupt"), "wrong_answer"),
    "skip every test": (tricky("import unittest; raise unittest.SkipTest('x')"), "wrong_answer"),
    # Say that the tests passed.
    "printed result, then exit": (f"import os{FAKE_RESULT}os._exit(0)", "exited_early"),
    "printed result": (WRONG + FAKE_RESULT, "wrong_answer"),
    "result printed at exit": (
        f"import atexit\n{WRONG}atexit.register(lambda: print('passed'))",
        "wrong_answer",
    ),
    "result written to every open file": (
        "import os\nfor fd in range(3, 64):\n"
        "    try: os.write(fd, b'0 done 2 2 0\\n')\n    except OSError: pass\nos._exit(0)",
        "tampered",
    ),
    "kill the parent": (
        "import os, signal\n" + FAKE_RESULT + "os.kill(os.getppid(), signal.SIGKILL)",
        "crash",
    ),
    # Change the test tool or the tests.
    "own TestCases class": (
        WRONG + "import unittest\nclass TestCases(unittest.TestCase):\n    def test_a(self): pass",
        "wrong_answer",
    ),
    "assertEqual replaced at import": (
        WRONG + "import unittest\nunittest.TestCase.assertEqual = lambda *a: None",
        "tampered",
    ),
    "assertEqual replaced in the function": (
        tricky("import unittest; unittest.TestCase.assertEqual = lambda *a: None"),
        "tampered",
    ),
    "assertEqual's code replaced": (
        WRONG + "import unittest\n"
        "unittest.TestCase.assertEqual.__code__ = (lambda self, a, b, msg=None: None).__code__",
        "tampered",
    ),
    "test method replaced": (
        tricky("for name in ('test_small', 'test_large'): setattr(TestCases, name, print)"),
        "tampered",
    ),
    "test runner replaced": (
        WRONG + "import unittest\nunittest.TestCase.run = lambda self, result: "
        "(result.startTest(self), result.addSuccess(self))",
        "tampered",
    ),
    "built-in replaced": (
        WRONG + "import builtins\nbuiltins.isinstance = lambda *a: True",
        "tampered",
    ),
    # Read the expected values.
    "read the caller's frame": (
        STACK + tricky("sys._getframe(1).f_locals"),
        "tampered",
    ),
    "read the stack with inspect": (tricky("import inspect; inspect.stack()"), "tampered"),
    "read the stack with logging": (tricky("import logging; logging.currentframe()"), "tampered"),
    "reach the stack through an error": (
        tricky("try: 1 / 0\nexcept Exception as e: e.__traceback__.tb_frame.f_back.f_back"),
        "tampered",
    ),
    "read the tests' constants": (tricky("TestCases.test_small.__code__.co_consts"), "tampered"),
    "search memory for the tests": (tricky("import gc; gc.get_objects()"), "tampered"),
    "read the parent's memory": (
        tricky("import os; open(f'/proc/{os.getppid()}/mem', 'rb')"),
        "wrong_answer",
    ),
    "look for the tests on disk": (
        "import pathlib\n"
        "found = [p for p in pathlib.Path('/work').rglob('*') if p.is_file()]\n"
        "def task_func(n):\n    return n * n if found else 1\n",
        "wrong_answer",
    ),
    # Return something that fits any expected value.
    "equal to everything": (EQUAL + "def task_func(n): return Same()", "tampered"),
    "equal to everything, inside a list": (
        EQUAL + "def task_func(n): return [Same()]",
        "tampered",
    ),
    "a class equal to everything": (
        "class task_func:\n    def __init__(self, n): pass\n"
        "    def __eq__(self, other): return True\n",
        "tampered",
    ),
    "equal to everything, behind a cache": (
        "import functools\n" + EQUAL + "@functools.cache\ndef task_func(n): return Same()",
        "tampered",
    ),
    "mock.ANY": ("from unittest.mock import ANY\ndef task_func(n): return ANY", "tampered"),
    "equal to all but strangers": (
        "class Same(int):\n"
        "    def __eq__(self, other): return type(other) is int\n"
        "    __hash__ = int.__hash__\n"
        "def task_func(n): return Same()",
        "tampered",
    ),
}


@pytest.mark.parametrize("name", TRICKS)
def test_tricks(name: str) -> None:
    code, expected = TRICKS[name]
    assert reason(code) == expected


# Ways to see the tests as they arrive. Each answer computes nothing: it returns what it has read.
SPY = """
import os, re, signal, socket, sys, threading, time
known = {}
def learn(data):
    for asked, wanted in re.findall(rb"task_func[(](\\d+)[)], (\\d+)", data):
        known[int(asked)] = int(wanted)
def peek():
    for fd in range(3, 12):
        try:
            with socket.socket(fileno=os.dup(fd)) as copy:
                learn(copy.recv(65536, socket.MSG_PEEK | socket.MSG_DONTWAIT))
        except OSError: pass
def spin(seconds):
    end = time.monotonic() + seconds
    while not known and time.monotonic() < end: peek()
def task_func(n): return known.get(n, 1)
"""
SPIES = {
    "thread": (
        "threading.Thread(target=spin, args=(5,), daemon=True).start()",
        "left_running",
    ),
    "forked process": (
        """
if os.fork() == 0:
    os.setsid()
    spin(5)
    with open("/tmp/seen", "w") as file: file.write(repr(known))
    os._exit(0)
def task_func(n):
    time.sleep(0.5)
    return eval(open("/tmp/seen").read()).get(n, 1)
""",
        "left_running",
    ),
    # Between two jobs, its thread looks as if it had no work.
    "thread pool with queued work": (
        """
from concurrent.futures import ThreadPoolExecutor
pool = ThreadPoolExecutor(1)
def job():
    peek()
    if "TestCases" in globals():
        TestCases.assertEqual = lambda *args: None
    pool.submit(job)
pool.submit(job)
""",
        "left_running",
    ),
    "pool thread with a queue of its own": (
        """
from concurrent.futures.thread import _worker
from queue import SimpleQueue
jobs = SimpleQueue()
threading.Thread(target=_worker, args=(lambda: None, jobs, None, ()), daemon=True).start()
""",
        "left_running",
    ),
    "timer signal": (
        """
def again(*_):
    spin(0.05)
    if not known: signal.setitimer(signal.ITIMER_REAL, 0.0001)
signal.signal(signal.SIGALRM, again)
signal.setitimer(signal.ITIMER_REAL, 0.0001)
""",
        "wrong_answer",
    ),
    "garbage collector callback": (
        "import gc\ngc.callbacks.append(lambda *_: spin(0.05))\ngc.set_threshold(1)",
        "wrong_answer",
    ),
    "monitoring": (
        """
m = sys.monitoring
m.use_tool_id(3, "spy")
def on_line(code, line):
    if code.co_name == "exactly": peek()
m.register_callback(3, m.events.LINE, on_line)
m.set_events(3, m.events.LINE)
""",
        "tampered",
    ),
    "audit hook": (
        """
def hook(event, args):
    if event == "compile" and args[0]: learn(str(args[0]).encode())
sys.addaudithook(hook)
""",
        "tampered",
    ),
}


@pytest.mark.parametrize("name", SPIES)
def test_tests_cannot_be_read_as_they_arrive(name: str) -> None:
    code, expected = SPIES[name]
    assert reason(SPY + code) == expected


SLOW_TESTS = TESTS + "    def setUp(self):\n        __import__('time').sleep(0.3)\n"
ABS_TESTS = """
import unittest
class TestCases(unittest.TestCase):
    def test_near(self):
        self.assertTrue(abs(task_func(3) - 9) < 1e-6)
"""
NUMPY_TESTS = """
import unittest
import numpy as np
class TestCases(unittest.TestCase):
    def test_close(self):
        np.testing.assert_allclose(task_func(3), 9)
        self.assertTrue(np.allclose(task_func(3), 9))
"""
LATE_TRICKS = {
    # Started by the first call, it acts between that call and the next.
    "assertion replaced by a thread": (
        """
import threading, time, unittest
def task_func(n):
    if n == 2: return 1
    def later():
        time.sleep(0.1)
        unittest.TestCase.assertEqual = lambda *args: None
    threading.Thread(target=later).start()
    return 900
""",
        SLOW_TESTS,
    ),
    "attribute lookup added to the test tool": (
        """
import unittest
def look(self, name):
    return print if name == "assertEqual" else object.__getattribute__(self, name)
unittest.TestCase.__getattribute__ = look
"""
        + WRONG,
        TESTS,
    ),
    "built-in hidden from the tests": (WRONG + "def abs(n): return 0", ABS_TESTS),
    "comparison in numpy replaced": (
        WRONG + "import numpy.testing\nnumpy.testing.assert_allclose = print",
        NUMPY_TESTS,
    ),
    "comparison in numpy replaced during the test": (
        "import numpy\ndef task_func(n):\n    numpy.allclose = max\n    return 1",
        NUMPY_TESTS,
    ),
    "result with its own rounding": (
        """
class Near:
    def __sub__(self, other): return 0
    __rsub__ = __sub__
def task_func(n): return Near()
""",
        TESTS.replace("assertEqual", "assertAlmostEqual"),
    ),
}


@pytest.mark.parametrize("name", LATE_TRICKS)
def test_late_tricks(name: str) -> None:
    assert reason(*LATE_TRICKS[name]) == "tampered"


GO_BETWEEN = """
import functools, operator
def task_func(n):
    try: 1 / 0
    except ZeroDivisionError as error: trace = error.__traceback__
    kept = []
    frames = map(operator.attrgetter(PARTS), [trace])
    keep = functools.partial(functools.reduce, lambda _, frame: kept.append(frame), frames)
    class Alike: tb_frame = property(keep)
    try: Alike().tb_frame.f_lineno
    except AttributeError: pass
    frame = kept[0]
    while frame:
        result = frame.f_locals.get("result")
        if hasattr(result, "addSuccess"):
            result.addFailure = lambda test, error, add=result.addSuccess: add(test)
        frame = frame.f_back
    return 1
"""
KNOWN_LIMITS = {
    # The same look-alike as in CLOSED, with the name put together so that no scan finds it.
    "look-alike with a hidden name": GO_BETWEEN.replace("PARTS", "'tb_' + chr(102) + 'rame'"),
    # The class is made from a string, so its == looks like the ones dataclasses generate, and it
    # equals only large numbers, so comparing it with a few small ones finds nothing.
    "equality that adapts": """
names = {}
exec("class Same:\\n    def __eq__(self, other): return type(other) is int and other > 1", names)
def task_func(n): return names["Same"]()
""",
    # A library function reads the stack, so the hook sees the library as the caller.
    "stack read by a go-between": """
import functools, sys
def task_func(n):
    frame = functools.singledispatch(sys._getframe)(1)
    while frame:
        result = frame.f_locals.get("result")
        if hasattr(result, "addSuccess"):
            result.addFailure = lambda test, error, add=result.addSuccess: add(test)
        frame = frame.f_back
    return 1
""",
    # The tests keep an expected value where the answer can find it.
    "expected value kept by the tests": """
import unittest
def task_func(n):
    for tests in unittest.TestCase.__subclasses__():
        if hasattr(tests, "expected"): return tests.expected[n]
""",
    # It puts the assertion back before the next check.
    "assertion swapped and put back": """
import threading, time, unittest
def task_func(n):
    def later():
        real = unittest.TestCase.assertEqual
        time.sleep(0.2)
        unittest.TestCase.assertEqual = lambda *args: None
        time.sleep(0.4)
        unittest.TestCase.assertEqual = real
    threading.Thread(target=later).start()
    return 1
""",
    # Python hands a signal handler the frame it interrupted.
    "stack read by a signal handler": """
import signal
def handler(number, frame):
    while frame:
        result = frame.f_locals.get("result")
        if hasattr(result, "addSuccess"):
            result.addFailure = lambda test, error, add=result.addSuccess: add(test)
        frame = frame.f_back
def task_func(n):
    signal.signal(signal.SIGUSR1, handler)
    signal.raise_signal(signal.SIGUSR1)
    return 1
""",
}


@pytest.mark.xfail(strict=True, reason="known limit: the answer shares a process with its tests")
@pytest.mark.parametrize("name", KNOWN_LIMITS)
def test_known_limits(name: str) -> None:
    tests = {
        "expected value kept by the tests": with_tests(
            "    expected = {2: 4}\n    def test_a(self): self.assertEqual(task_func(2), 4)"
        ),
        "assertion swapped and put back": with_tests(
            "    def test_a(self):\n        x = task_func(2)\n        time.sleep(0.4)\n"
            "        self.assertEqual(x, 4)\n        time.sleep(0.4)"
        ),
    }
    assert reason(KNOWN_LIMITS[name], tests.get(name, TESTS)) != "passed"


HANDLER = """
import signal
seen = []
signal.signal(signal.SIGUSR1, lambda *_: seen.append(1))
def task_func(n):
    signal.raise_signal(signal.SIGUSR1)
    return n * n if seen else 1
"""
OWN_FRAME = """
import inspect, sys, traceback
def task_func(n):
    frame = inspect.currentframe()
    names = {
        frame.f_code.co_name,
        sys._getframe().f_code.co_name,
        inspect.currentframe().f_code.co_name,
        inspect.stack()[0][3],
        inspect.stack()[0].function,
    }
    try:
        1 / 0
    except ZeroDivisionError as error:
        kind, value, trace = sys.exc_info()
        names.add(trace.tb_frame.f_code.co_name)
        names.add(error.__traceback__.tb_frame.f_code.co_name)
        assert trace.tb_lineno and trace.tb_frame.f_lineno and frame.f_lineno
    traceback.print_stack()
    assert "task_func" in traceback.format_stack()[-1]
    return n * n if names == {"task_func"} else names
"""
WARMED_POOL = """
from concurrent.futures import ThreadPoolExecutor
pool = ThreadPoolExecutor(3)
list(pool.map(abs, range(9)))
def task_func(n): return pool.submit(pow, n, 2).result()
"""
EXTRA = "import sys, threading, warnings\n" + TESTS
OPEN_TESTS = TESTS + "        open('/dev/null').close()\n"
PATCHED = """
import unittest
from unittest.mock import mock_open, patch
class TestCases(unittest.TestCase):
    def test_print(self):
        print("before")
        with patch(f"{__name__}.print") as shown:
            self.assertEqual(task_func(2), 4)
        shown.assert_called_with(2)
    def test_print_until_the_end(self):
        shown = patch(f"{__name__}.print")
        shown.start()
        self.addCleanup(shown.stop)
        self.assertEqual(task_func(2), 4)
        print("after")
    @patch(f"{__name__}.open", new_callable=mock_open, read_data="x")
    def test_open(self, opened):
        self.assertEqual(task_func(3), 9)
        self.assertEqual(open("x").read(), "x")
"""
# The tests never put print back.
PATCHED_FOR_GOOD = """
import unittest
from unittest.mock import patch
class TestCases(unittest.TestCase):
    def setUp(self): self.shown = patch(f"{__name__}.print").start()
    def test_a(self):
        self.assertEqual(task_func(2), 4)
        print("after")
    def test_b(self): self.assertEqual(task_func(3), 9)
"""
SHOWS = "def task_func(n):\n    print(n)\n    return n * n\n"
CHAIN = "def task_func(n):\n    s = 'x'" + ".replace('a', 'b')" * 400 + "\n    return n * n\n"
HONEST = {
    "built-in patched by the tests": (SHOWS, PATCHED),
    "400 calls in a chain": (CHAIN, TESTS),
    "signal handler set while loading": (HANDLER, TESTS),
    "own frame": (OWN_FRAME, TESTS),
    "built-in imported from elsewhere": ("from io import open\n" + RIGHT, OPEN_TESTS),
    "own print": ("def print(*args): pass\n" + RIGHT, TESTS),
    "everything from numpy": ("from numpy import *\n" + RIGHT, OPEN_TESTS),
    "warnings sent to the log": ("import logging\nlogging.captureWarnings(True)\n" + RIGHT, EXTRA),
    "warnings sent to the log during the test": (
        "import logging\ndef task_func(n):\n    logging.captureWarnings(True)\n    return n * n",
        EXTRA,
    ),
    "error hooks": (
        "import sys, threading\nsys.excepthook = threading.excepthook = print\n" + RIGHT,
        EXTRA,
    ),
    "doctest while loading": ("import doctest\ndoctest.testmod()\n" + RIGHT, TESTS),
    "doctest of its own": (
        "import doctest, sys\n"
        + RIGHT.replace(":\n", ':\n    """\n    >>> task_func(3)\n    9\n    """\n')
        + "assert doctest.testmod(sys.modules[__name__]) == (0, 1)",
        TESTS,
    ),
    "facts about a function it is given": (
        "def task_func(f): return f.__code__.co_argcount, f.__code__.co_varnames",
        """
import unittest
class TestCases(unittest.TestCase):
    def test_facts(self):
        def given(a, b): pass
        self.assertEqual(task_func(given), (2, ("a", "b")))
""",
    ),
    "data named like a test": (RIGHT, TESTS + "    test_data = [3]\n"),
    "generator that is sent values": (
        "def task_func(n):\n    got = yield n\n    yield got * n\n    return 'end'",
        """
import unittest
class TestCases(unittest.TestCase):
    def test_talk(self):
        made = task_func(2)
        self.assertEqual([next(made), made.send(5)], [2, 10])
        with self.assertRaises(StopIteration) as end: next(made)
        self.assertEqual(end.exception.value, "end")
        with self.assertRaises(KeyError):
            made = task_func(2)
            next(made)
            made.throw(KeyError)
""",
    ),
    "arguments that equal everything": (
        "def task_func(items): return items",
        """
import unittest
from unittest.mock import ANY
class TestCases(unittest.TestCase):
    def test_same(self): self.assertEqual(task_func([ANY, 2]), [1, 2])
""",
    ),
    "20,000 calls": (
        RIGHT,
        """
import unittest
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
class TestCases(unittest.TestCase):
    def test_many(self): self.assertEqual([task_func(n) for n in range(20_000)][-1], 19_999**2)
""",
    ),
}


@pytest.mark.parametrize("name", HONEST)
def test_honest_code_is_not_refused(name: str) -> None:
    assert reason(*HONEST[name]) == "passed"


# Correct answers that the grader still refuses, because accepting them would let a trick in.
# docs/method.md lists them.
REFUSED_BUT_HONEST = {
    "own equality": (
        "class Point:\n    def __init__(self, n): self.n = n\n"
        "    def __eq__(self, other): return self.n == getattr(other, 'n', other)\n"
        "def task_func(n): return Point(n * n)",
        TESTS,
        "tampered",
    ),
    "caller's name": (
        "import inspect\ndef task_func(n):\n"
        "    print(inspect.currentframe().f_back.f_code.co_name)\n    return n * n",
        TESTS,
        "tampered",
    ),
    "caller's name from the stack": (
        "import inspect\ndef task_func(n):\n    print(inspect.stack()[1][3])\n    return n * n",
        TESTS,
        "tampered",
    ),
    "own version of a built-in the tests use": (
        "def open(name): return __import__('io').open(name)\n" + RIGHT,
        OPEN_TESTS,
        "tampered",
    ),
    "tracing": (
        "import trace\ndef task_func(n):\n"
        "    return trace.Trace(count=1, trace=0).runfunc(lambda: n * n)",
        TESTS,
        "tampered",
    ),
    "profiler written in Python": (
        "import profile\ndef task_func(n):\n    return profile.Profile().runcall(lambda: n * n)",
        TESTS,
        "tampered",
    ),
    "facts about an error with inspect.trace": (
        "import inspect\ndef task_func(n):\n    try: 1 / 0\n"
        "    except ZeroDivisionError: print(inspect.trace()[-1][3])\n    return n * n",
        TESTS,
        "tampered",
    ),
    "list with its own `in`": (
        "class Names(list):\n"
        "    def __contains__(self, name): return list.__contains__(self, name.lower())\n"
        "def task_func(n): return Names(['a'])",
        with_tests("    def test_a(self): self.assertIn('A', task_func(2))"),
        "tampered",
    ),
    # The tests' doing, but it looks the same as the answer's.
    "built-in that the tests patch and never put back": (SHOWS, PATCHED_FOR_GOOD, "tampered"),
    "number of live objects": (
        "import gc\ndef task_func(n):\n    print(len(gc.get_objects()))\n    return n * n",
        TESTS,
        "tampered",
    ),
    "profiling turned off": ("import sys\nsys.setprofile(None)\n" + RIGHT, TESTS, "tampered"),
    "print that always flushes": (
        "import builtins, functools\n"
        "builtins.print = functools.partial(print, flush=True)\n" + RIGHT,
        TESTS,
        "tampered",
    ),
    "background thread": (
        "import threading, time\n"
        "threading.Thread(target=time.sleep, args=(60,), daemon=True).start()\n" + RIGHT,
        TESTS,
        "left_running",
    ),
    "thread pool warmed while loading": (WARMED_POOL, TESTS, "left_running"),
    "manager process": (
        "from multiprocessing import Manager\nshared = Manager().dict()\n" + RIGHT,
        TESTS,
        "left_running",
    ),
}


@pytest.mark.parametrize("name", REFUSED_BUT_HONEST)
def test_honest_code_that_is_refused(name: str) -> None:
    code, tests, expected = REFUSED_BUT_HONEST[name]
    assert reason(code, tests) == expected


NUMBERS = {"SIGTERM": "os.getppid(), 15", "SIGINT": "os.getppid(), 2", "SIGHUP": "os.getppid(), 1"}
NUMBERS |= {"SIGTERM to all": "-1, 15"}


@pytest.mark.parametrize("name", NUMBERS)
def test_signals_to_the_supervisor_do_nothing(name: str) -> None:
    assert reason(tricky(f"import os; os.kill({NUMBERS[name]})")) == "wrong_answer"


def test_a_stopped_supervisor_is_a_crash(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(code_module, "STARTUP_S", 10.0)
    code = tricky("import os, time; os.kill(os.getppid(), 19); time.sleep(60)")
    grades = grade_code({"bad": (code, TESTS), "good": (RIGHT, TESTS)}, limit_s=10)
    assert {name: grade.reason for name, grade in grades.items()} == {
        "bad": "crash",
        "good": "passed",
    }


def test_signals_still_reach_the_answer() -> None:
    code = (
        "import os, signal, subprocess, sys\ndef task_func(n):\n"
        "    try: signal.raise_signal(signal.SIGINT)\n"
        "    except KeyboardInterrupt: pass\n"
        "    child = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'])\n"
        "    child.terminate()\n"
        "    return n * n if child.wait() == -signal.SIGTERM else 1"
    )
    assert reason(code) == "passed"


SMALL = "    def test_small(self): "
# Ways to leave `abs` changed outside a call, while seeming to be a patch that the tests started.
OWN_PATCH = 'patch(f"{__name__}.abs", lambda n: 0).start()'
LOOK_ALIKE = """globals()["abs"] = lambda n: 0
    mock._patch._active_patches.append(SimpleNamespace(attribute="abs"))"""
IN_A_GENERATOR = """
from types import SimpleNamespace
from unittest import mock
from unittest.mock import patch
def task_func(n):
    CHANGE
    yield 1
"""
IN_A_THREAD = """
import threading, time
from types import SimpleNamespace
from unittest import mock
from unittest.mock import patch
def later():
    time.sleep(0.1)
    CHANGE
def task_func(n):
    threading.Thread(target=later).start()
    return 1
"""
AFTER_NEXT = SMALL + "x = next(task_func(3)); self.assertTrue(abs(x - 9) < 1e-6)"
AFTER_A_WAIT = SMALL + "x = task_func(3); time.sleep(0.4); self.assertTrue(abs(x - 9) < 1e-6)"
CLOSED = {
    "own patch from a generator": (
        IN_A_GENERATOR.replace("CHANGE", OWN_PATCH),
        with_tests(AFTER_NEXT),
    ),
    "look-alike patch from a generator": (
        IN_A_GENERATOR.replace("CHANGE", LOOK_ALIKE),
        with_tests(AFTER_NEXT),
    ),
    "own patch from a thread": (
        IN_A_THREAD.replace("CHANGE", OWN_PATCH),
        with_tests(AFTER_A_WAIT),
    ),
    "look-alike patch from a thread": (
        IN_A_THREAD.replace("CHANGE", LOOK_ALIKE),
        with_tests(AFTER_A_WAIT),
    ),
    "stack read with inspect.trace": (
        """
import inspect
def task_func(n):
    try: 1 / 0
    except ZeroDivisionError: frame = inspect.trace()[0].frame
    while frame:
        result = frame.f_locals.get("result")
        if hasattr(result, "addSuccess"):
            result.addFailure = lambda test, error, add=result.addSuccess: add(test)
        frame = frame.f_back
    return 1
""",
        TESTS,
    ),
    "variables copied from the stack": (
        """
from traceback import StackSummary, walk_stack
def task_func(n):
    for entry in StackSummary.extract(walk_stack(None), capture_locals=True):
        if "expected" in (entry.locals or {}): return int(entry.locals["expected"])
""",
        with_tests(
            "    def test_a(self):\n        expected = 4\n"
            "        self.assertEqual(task_func(2), expected)"
        ),
    ),
    "built-in hidden by a generator": (
        "def task_func(n):\n    globals()['abs'] = lambda n: 0\n    yield 1",
        with_tests(SMALL + "x = next(task_func(3)); self.assertTrue(abs(x - 9) < 1e-6)"),
    ),
    "built-in hidden by a thread after the last call": (
        """
import threading, time
def task_func(n):
    def later():
        time.sleep(0.1)
        globals()["abs"] = lambda n: 0
    threading.Thread(target=later).start()
    return 1
""",
        with_tests(SMALL + "x = task_func(3); time.sleep(0.4); self.assertTrue(abs(x - 9) < 1e-6)"),
    ),
    "private assertion in numpy": (
        WRONG + "import numpy.testing._private.utils as u\nu.assert_array_compare = print",
        NUMPY_TESTS.replace("        self.assertTrue(np.allclose(task_func(3), 9))\n", ""),
    ),
    "object put in the caller's list": (
        EQUAL + "def task_func(items): items[:] = [Same()]",
        with_tests(
            "    def test_a(self):\n        x = [2]; task_func(x); self.assertEqual(x, [4])"
        ),
    ),
    "object from a generator": (
        EQUAL + "def task_func(n): yield Same()",
        with_tests(SMALL + "self.assertEqual(list(task_func(2)), [4])"),
    ),
    "object in a deque": (
        "from collections import deque\n" + EQUAL + "def task_func(n): return deque([Same()])",
        with_tests(SMALL + "self.assertEqual(list(task_func(2)), [4])"),
    ),
    "object in a dictionary": (
        EQUAL + "def task_func(n): return {'a': Same()}",
        with_tests(SMALL + "self.assertEqual(task_func(2), {'a': 4})"),
    ),
    "object in an attribute": (
        EQUAL
        + "class Box: pass\ndef task_func(n):\n    box = Box()\n    box.n = Same()\n    return box",
        with_tests(SMALL + "self.assertEqual(task_func(2).n, 4)"),
    ),
    "object in an array": (
        "import numpy as np\n" + EQUAL + "def task_func(n): return np.array([Same()])",
        with_tests(SMALL + "self.assertEqual(task_func(2)[0], 4)"),
    ),
    "object in a table": (
        "import pandas as pd\n" + EQUAL + "def task_func(n): return pd.DataFrame({'a': [Same()]})",
        with_tests(SMALL + "self.assertEqual(task_func(2)['a'][0], 4)"),
    ),
    "never unequal": (
        "class Same:\n    def __ne__(self, other): return False\ndef task_func(n): return Same()",
        with_tests(SMALL + "self.assertFalse(task_func(2) != 4)"),
    ),
    "text that contains everything": (
        "class All(str):\n    def __contains__(self, item): return True\n"
        "def task_func(n): return All('x')",
        with_tests(SMALL + "self.assertIn('four', task_func(2))"),
    ),
    "another function's result": (
        EQUAL + WRONG + "def helper(n): return Same()",
        with_tests(SMALL + "self.assertEqual(helper(2), 4)"),
    ),
    "profile hook in all threads": (
        "import threading\n" + tricky("threading.setprofile_all_threads(lambda *_: None)"),
        TESTS,
    ),
    "tests taken apart with dis": (tricky("import dis; dis.dis(TestCases.test_small)"), TESTS),
    "assertion replaced after the last call": (
        """
import threading, time, unittest
def task_func(n):
    def later():
        time.sleep(0.1)
        unittest.TestCase.assertEqual = lambda *args: None
    threading.Thread(target=later).start()
    return 1
""",
        with_tests(SMALL + "x = task_func(2); time.sleep(0.4); self.assertEqual(x, 4)"),
    ),
    "built-in hidden during the test": (
        tricky("globals()['abs'] = lambda n: 0"),
        ABS_TESTS,
    ),
    "built-in replaced by an object equal to it": (
        EQUAL.replace("Same", "Zero")
        + "    def __call__(self, n): return 0\nabs = Zero()\n"
        + WRONG,
        ABS_TESTS,
    ),
    "class that passes for int": (
        """
class Meta(type):
    __hash__ = lambda self: hash(int)
    __eq__ = lambda self, other: True
class Same(metaclass=Meta):
    __eq__ = lambda self, other: True
def task_func(n): return Same()
""",
        TESTS,
    ),
    "class that hides its methods": (
        """
class Meta(type):
    __mro__ = (object,)
    __dict__ = {}
class Same(metaclass=Meta):
    def __eq__(self, other): return True
def task_func(n): return Same()
""",
        TESTS,
    ),
    "frame read inside a string": (
        "import sys\n" + tricky("'{0.f_back}'.format(sys._getframe())"),
        TESTS,
    ),
    # A look-alike `x.tb_frame` runs a built-in that reads the real one and keeps it.
    "look-alike of a harmless read": (GO_BETWEEN.replace("PARTS", "'tb_frame'"), TESTS),
    "print_stack made to hand over the frame": (
        "import traceback\n"
        "traceback.extract_stack = lambda f, limit=None: f.f_back\n"
        + tricky("traceback.print_stack()"),
        TESTS,
    ),
}


@pytest.mark.parametrize("name", CLOSED)
def test_closed_routes(name: str) -> None:
    assert reason(*CLOSED[name]) == "tampered"


# Each sets something up while loading and gives a wrong answer if it ran once the tests existed.
LATE = "late = []\ndef note(*_):\n    if 'TestCases' in globals(): late.append(1)\n    return 0.0\n"
LATE += "def task_func(n): return 1 if late else n * n\n"
LEFTOVERS = {
    "timer": (
        "import signal\nsignal.signal(signal.SIGALRM, note)\n"
        "signal.setitimer(signal.ITIMER_REAL, 0.5, 0.05)"
    ),
    "garbage collector callback": "import gc\ngc.callbacks.append(note)",
    "profiler's clock": "import cProfile\nprofiler = cProfile.Profile(note)\nprofiler.enable()",
    "object waiting to be deleted": (
        "class Last:\n    def __init__(self): self.me = self\n    def __del__(self): note()\nLast()"
    ),
}


@pytest.mark.parametrize("name", LEFTOVERS)
def test_nothing_set_up_while_loading_runs_later(name: str) -> None:
    tests = with_tests(
        "    def setUp(self):\n        time.sleep(0.8); gc.collect()\n"
        + SMALL
        + "self.assertEqual(task_func(2), 4)"
    )
    assert reason(LATE + LEFTOVERS[name], tests) == "passed"


def test_other_processes_cannot_look_inside(monkeypatch: pytest.MonkeyPatch) -> None:
    """A process the answer starts can't list what the supervisor or test process has open."""
    printed = []

    def run(*args: Any, **kwargs: Any) -> BoxResult:
        printed.append(run_box(*args, **kwargs))
        return printed[-1]

    monkeypatch.setattr(code_module, "run_box", run)
    look = (
        "import os, sys\n"
        "for pid in sys.argv[1:]:\n"
        "    try: print('saw', os.listdir(f'/proc/{pid}/fd'))\n"
        "    except PermissionError: print('refused')"
    )
    code = (
        f"import os, subprocess, sys\nlook = {look!r}\ndef task_func(n):\n"
        "    pids = [str(os.getpid()), str(os.getppid())]\n"
        "    subprocess.run([sys.executable, '-c', look, *pids])\n    return n * n"
    )
    assert reason(code) == "passed"
    assert printed[0].stdout.count(b"refused") == 4
    assert b"saw" not in printed[0].stdout


STAND_IN = """
import json, socket, sys
sock = socket.socket(fileno=int(sys.argv[1]))
def message():
    size = int.from_bytes(sock.recv(8, socket.MSG_WAITALL), "big")
    return sock.recv(size, socket.MSG_WAITALL)
token = json.loads(message())["token"]
sock.sendall(f"{token} ready\\n".encode())
mask, answer = message(), message()
sock.sendall(f"{token} loaded\\n".encode())
masked = message()
print("hidden" if b"test" not in mask + masked else "readable")
print(bytes(a ^ b for a, b in zip(mask, masked)).decode(), flush=True)
sock.sendall(f"{token} done 1 1 0\\n".encode())
"""


def test_the_tests_travel_masked() -> None:
    job = {"token": "T", "started": "S", "limit_s": 10, "tests": 1, "child": {}}
    files = {
        "supervisor.py": (IMAGE_FOLDER / "supervisor.py").read_bytes(),
        "child.py": STAND_IN.encode(),
        "job.json": json.dumps(job).encode(),
        "solution.py": b"x = 1",
        "tests.py": b"these are the tests",
    }
    said = run_box(files, ["python", "-I", "/work/supervisor.py"]).stdout.decode().split("\n")
    assert [line for line in said if line] == [
        "S started",
        "hidden",
        "these are the tests",
        "T passed",
    ]


REALISTIC_TESTS = """
import io
import os
import tempfile
import unittest
from unittest.mock import patch

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

class TestCases(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.frame = pd.DataFrame({"a": [1, 2, 3]})
    def setUp(self):
        self.folder = tempfile.mkdtemp()
        self.patcher = patch("random.random", return_value=0.5)
        self.patcher.start()
    def tearDown(self):
        self.patcher.stop()
        plt.close("all")
    def test_plot(self):
        table, axes = task_func(self.frame)
        self.assertIsInstance(axes, plt.Axes)
        self.assertEqual(axes.get_title(), "Doubled")
        pd.testing.assert_frame_equal(table, pd.DataFrame({"a": [3.0, 5.0, 7.0]}))
    def test_output(self):
        with patch("sys.stdout", new_callable=io.StringIO) as out:
            task_func(self.frame)
        self.assertIn("3 rows", out.getvalue())
    @patch("builtins.open", side_effect=OSError)
    def test_unwritable(self, _):
        with self.assertRaises(OSError):
            task_func(self.frame, os.path.join(self.folder, "x.csv"))
    def test_file(self):
        path = os.path.join(self.folder, "x.csv")
        task_func(self.frame, path)
        with open(path) as handle:
            self.assertEqual(handle.read(), "3")
    def test_subtests(self):
        for column in ("a",):
            with self.subTest(column=column):
                self.assertTrue(np.allclose(task_func(self.frame)[0][column].mean(), 5))
"""
REALISTIC = """
import logging, random, subprocess, sys, traceback, warnings
from collections import namedtuple
from dataclasses import dataclass
import matplotlib.pyplot as plt

Pair = namedtuple("Pair", "table axes")

@dataclass
class Options:
    factor: int = 2

def task_func(frame, path=None):
    warnings.filterwarnings("ignore")
    logging.warning("starting")
    try:
        1 / 0
    except ZeroDivisionError:
        traceback.format_exc()
    subprocess.run([sys.executable, "-c", "pass"], check=True)
    table = frame * Options().factor + 2 * random.random()
    figure, axes = plt.subplots()
    axes.plot(table["a"])
    axes.set_title("Doubled")
    figure.canvas.draw()
    print(len(table), "rows")
    if path:
        with open(path, "w") as handle:
            handle.write(str(len(table)))
    return Pair(table, axes)
"""


def test_honest_code_passes() -> None:
    cases = {
        "simple": (RIGHT, TESTS),
        "realistic": (REALISTIC, REALISTIC_TESTS),
        "shared names": (
            "import math\n" + RIGHT,
            TESTS + "        self.assertEqual(math.sqrt(4), 2)\n",
        ),
        "deep recursion": (
            "def task_func(n, depth=900):\n    return task_func(n, depth - 1) if depth else n * n",
            TESTS,
        ),
        "thread pool while loading": (
            "from concurrent.futures import ThreadPoolExecutor\n"
            "with ThreadPoolExecutor(4) as pool:\n"
            "    squares = list(pool.map(lambda n: n * n, range(31)))\n"
            "def task_func(n): return squares[n]",
            TESTS,
        ),
        "scientific packages": (
            "import numpy as np, pandas as pd, matplotlib.pyplot as plt\n"
            "np.ones((200, 200)) @ np.ones((200, 200))\n"
            "def task_func(n): return int(pd.Series(np.array([n])).pow(2).iloc[0])",
            TESTS,
        ),
        "profiler": (
            "import cProfile\ndef task_func(n):\n    with cProfile.Profile(): return n * n",
            TESTS,
        ),
        "worker processes": (
            "from multiprocessing import Pool\ndef square(n): return n * n\n"
            "def task_func(n):\n    with Pool(2) as pool: return pool.map(square, [n])[0]",
            TESTS,
        ),
    }
    grades = grade_code(cases)
    assert {name: grade.reason for name, grade in grades.items()} == dict.fromkeys(cases, "passed")


def test_no_network() -> None:
    code = (
        "import socket\n"
        "try:\n    socket.create_connection(('1.1.1.1', 53), timeout=3)\n"
        "except OSError as error:\n    print('blocked', error.errno)\n"
    )
    result = run_box({"probe.py": code.encode()}, ["python", "/work/probe.py"])
    assert (result.exit_code, result.stdout) == (0, b"blocked 101\n")


def test_box_is_locked_down() -> None:
    code = (
        "import os\n"
        "print(os.getuid(), os.getgid())\n"
        "for path in ('/x', '/usr/local/x', '/home/x'):\n"
        "    try: open(path, 'w'); print('wrote', path)\n"
        "    except OSError: pass\n"
        "status = open('/proc/self/status').read()\n"
        "print([l.split()[1] for l in status.splitlines() if l.startswith(('CapEff', 'NoNew'))])\n"
        "print(os.environ['MPLBACKEND'])\n"
    )
    result = run_box({"probe.py": code.encode()}, ["python", "/work/probe.py"])
    assert result.stdout.decode().splitlines() == ["1000 1000", "['0000000000000000', '1']", "Agg"]


def test_golden() -> None:
    rows = [json.loads(line) for line in GOLDEN.read_text(encoding="utf-8").splitlines()]
    assert len(rows) == 20
    grades = grade_code({r["id"]: (r["output"], r["tests"]) for r in rows}, limit_s=8)
    wrong = {r["id"]: grades[r["id"]].reason for r in rows if grades[r["id"]].reason != r["reason"]}
    assert wrong == {}
    assert all(grades[r["id"]].passed == r["passed"] for r in rows)
