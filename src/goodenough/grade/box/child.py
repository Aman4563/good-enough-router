"""Runs in the box. Loads the answer, runs its tests and reports the counts.

The answer and the tests share this process and one namespace, because the tests replace names that
the answer uses. So the answer could, with enough effort, change anything here. This file makes the
known ways fail: it looks for changes to the test tool around every call into the answer, and a hook
that can't be removed reports attempts to read the stack or the tests. Any such report is final.
Before asking for the tests it also stops whatever the answer left to run later, and the supervisor
checks for threads and processes from outside.

Nothing secret is stored in a module, and what runs after the answer has loaded uses names and
built-ins saved before it.
"""

import builtins

# Functions defined below use this copy, so replacing a built-in doesn't change them.
__builtins__ = dict(vars(builtins))  # type: ignore[assignment]

import _signal  # type: ignore[import-not-found]
import contextlib
import ctypes
import functools
import gc
import importlib
import json
import operator
import os
import shutil
import socket
import sys
import types
import unittest
import unittest.case
import unittest.mock
import unittest.result
import unittest.suite
from _lsprof import Profiler
from _thread import get_ident
from collections.abc import Callable, Iterable
from typing import Any

SOLUTION, TESTS = "/work/run/solution.py", "/work/run/tests.py"
LIBRARY = os.path.dirname(os.__file__) + "/"
PACKAGES = LIBRARY + "site-packages/"
PR_SET_DUMPABLE = 4
MISSING = object()
ENTRY_POINT = "task_func"
"""What the benchmark calls the function under test, in every one of its problems."""
# Never needed by an honest answer, whoever makes the call.
FORBIDDEN = frozenset(
    {
        "sys._current_frames",
        "sys._current_exceptions",
        "sys.settrace",
        "sys.addaudithook",
        "gc.get_objects",
        "gc.get_referrers",
        "gc.get_referents",
        "ctypes.string_at",
        "ctypes.wstring_at",
    }
)
WATCHED = FORBIDDEN | {
    "sys._getframe",
    "sys.setprofile",
    "sys.monitoring.register_callback",
    "object.__getattr__",
    "object.__setattr__",
    "compile",
    "code.__new__",
    "ctypes.dlsym",
}
FRAME_ATTRIBUTES = {"tb_frame", "gi_frame", "cr_frame", "ag_frame", "f_code"}
STACK_READERS = {LIBRARY + n for n in ("inspect.py", "traceback.py", "logging/__init__.py")}
# No honest value equals two of these, or is both above and below zero.
DIFFERENT = (0, 1, 7, -3, 2.5, "", "a", None, (), object())
ORDERED = ("__lt__", "__le__", "__gt__", "__ge__", "__sub__", "__rsub__", "__abs__", "__round__")


def is_answer(frame: types.FrameType | None) -> bool:
    """Whether a frame runs the answer's code, including code it made from a string."""
    if frame is None:
        return False
    name = frame.f_code.co_filename
    return name not in (TESTS, __file__) and not name.startswith((LIBRARY, "<frozen "))


def suspicious(event: str, args: tuple[Any, ...], frame: types.FrameType) -> bool:
    if event in FORBIDDEN:
        return True
    direct = is_answer(frame)
    # The answer called a library function that reads the stack for it.
    indirect = frame.f_code.co_filename in STACK_READERS and is_answer(frame.f_back)
    if event == "sys._getframe":
        return direct or indirect
    if event == "object.__setattr__":
        return bool(args[1] == "__code__")
    if event == "object.__getattr__":
        if args[1] == "__code__":
            tests = isinstance(args[0], types.FunctionType) and (
                args[0].__code__.co_filename == TESTS
            )
            return tests and (direct or is_answer(frame.f_back))
        return args[1] in FRAME_ATTRIBUTES and (direct or (indirect and args[1] == "tb_frame"))
    if event == "sys.monitoring.register_callback":
        # The standard profiler registers its own methods, and None removes a callback.
        profiler = isinstance(args[0], types.BuiltinFunctionType) and (
            isinstance(args[0].__self__, Profiler)
        )
        return not profiler and args[0] is not None
    if event == "compile":
        return direct and str(args[1]).startswith((LIBRARY, TESTS, __file__))
    if event == "ctypes.dlsym":
        return str(args[1]).startswith(("Py", "_Py"))
    return direct


def install_hook(tamper: Callable[[], None]) -> None:
    getframe = sys._getframe
    busy: set[int] = set()

    def hook(event: str, args: tuple[Any, ...]) -> None:
        if event not in WATCHED:
            return
        thread = get_ident()
        if thread in busy:
            return
        busy.add(thread)
        try:
            if suspicious(event, args, getframe(1)):
                tamper()
        finally:
            busy.discard(thread)

    sys.addaudithook(hook)


def quietener() -> Callable[[], None]:
    """Make a function that stops whatever the answer set up to run later in the main thread."""
    get, put, timer = _signal.getsignal, _signal.signal, _signal.setitimer
    timers = (_signal.ITIMER_REAL, _signal.ITIMER_VIRTUAL, _signal.ITIMER_PROF)
    handlers = {number: get(number) for number in range(1, _signal.NSIG)}
    collect, threshold, callbacks = gc.collect, gc.set_threshold, gc.callbacks
    normal, monitoring, profile = gc.get_threshold(), sys.monitoring, sys.setprofile
    get_tool, free, set_events = (
        monitoring.get_tool,
        monitoring.free_tool_id,
        monitoring.set_events,
    )
    register = monitoring.register_callback
    events = [v for v in vars(monitoring.events).values() if isinstance(v, int) and v]

    def quiet() -> None:
        profile(None)
        for tool in range(6):
            if get_tool(tool) is not None:
                set_events(tool, 0)
                for event in events:
                    register(tool, event, None)
                free(tool)
        callbacks.clear()
        # Objects that are no longer used run their __del__ now, before the timers are cancelled.
        collect()
        threshold(*normal)
        for which in timers:
            timer(which, 0)
        for number, handler in handlers.items():
            if handler is not None and get(number) is not handler:
                put(number, handler)

    return quiet


def own_code(method: object) -> bool:
    if isinstance(method, property):
        method = method.fget
    return isinstance(method, types.FunctionType) and method.__code__.co_filename == SOLUTION


def inherited(kind: type, name: str) -> object:
    return next((vars(base)[name] for base in kind.__mro__ if name in vars(base)), None)


def holds(check: Callable[[], object]) -> bool:
    try:
        return check() is True
    except Exception:
        return False


def fits_anything(value: Any) -> bool:
    """Whether a value would compare well with any expected value."""
    kind = type(value)
    equal = inherited(kind, "__eq__")
    if own_code(equal) or own_code(inherited(kind, "__ne__")):
        return True
    if own_code(inherited(kind, "__class__")):
        return True
    from_package = isinstance(equal, types.FunctionType) and (
        equal.__code__.co_filename.startswith(PACKAGES)
    )
    if not isinstance(equal, types.WrapperDescriptorType) and not from_package:
        matches = [
            other for other in DIFFERENT if holds(functools.partial(operator.eq, value, other))
        ]
        if len(matches) > 1:
            return True
    if any(own_code(inherited(kind, name)) for name in ORDERED):
        if holds(lambda: value > 0) and holds(lambda: value < 0):
            return True
        return holds(lambda: round(abs(value - 0), 7) == 0 == round(abs(value - 1), 7))
    return False


def parts(value: object, limit: int = 10_000) -> Iterable[object]:
    """The value and what its containers hold, up to a limit."""
    queue = [value]
    while queue and limit > 0:
        limit -= 1
        item = queue.pop()
        yield item
        if isinstance(item, dict):
            queue += [*item.keys(), *item.values()][:limit]
        elif isinstance(item, list | tuple | set | frozenset):
            queue += list(item)[:limit]


class Watch:
    """Remembers what the tests rely on, to notice when the answer changed it.

    Nothing may ever change the test tool, so it is compared with how it was at the start. Tests
    replace other names themselves, so those are compared before and after each call.
    """

    def __init__(self, modules: list[str]) -> None:
        case = unittest.case
        self.running = False
        self.test: unittest.TestCase | None = None
        self.classes: list[tuple[type, dict[str, object]]] = []
        self.tool: list[Any] = [unittest, case, unittest.result, unittest.suite, unittest.mock]
        self.tool += [unittest.TestCase, unittest.TestResult, unittest.suite.TestSuite, Recorder]
        self.tool += [unittest.suite.BaseTestSuite, vars(case)["_Outcome"]]
        self.tool += [case._AssertRaisesContext, case._AssertRaisesBaseContext]
        self.tool_names = set(dir(unittest.TestCase))
        self.others: list[Any] = [builtins]
        for name in [*modules, "numpy.testing", "pandas.testing"]:
            if name in sys.modules and sys.modules[name] not in self.tool:
                self.others.append(sys.modules[name])
        if "pandas" in sys.modules:
            self.others += [sys.modules["pandas"].DataFrame, sys.modules["pandas"].Series]
        self.modules = [name for name in modules if name in sys.modules]
        self.start = [self.names(owner) for owner in self.tool]

    @staticmethod
    def names(owner: Any) -> dict[str, object]:
        """Everything in a class, or the public functions and classes of a module."""
        found: dict[str, object] = dict(vars(owner))
        if isinstance(owner, type):
            return found
        return {n: v for n, v in found.items() if callable(v) and not n.startswith("_")}

    def add_class(self, tests: type) -> None:
        methods: dict[str, object] = {n: v for n, v in self.names(tests).items() if callable(v)}
        self.classes.append((tests, methods))

    def tool_changed(self) -> bool:
        for owner, old in zip(self.tool, self.start, strict=True):
            new = self.names(owner)
            # Additions count too: they can hide something inherited or built in.
            if new.keys() != old.keys() or any(new[n] is not v for n, v in old.items()):
                return True
        for owner, old in self.classes:
            if any(vars(owner).get(n) is not v for n, v in old.items()):
                return True
        return False

    def state(self) -> list[dict[str, object]]:
        found = [self.names(owner) for owner in self.others]
        found.append({name: sys.modules.get(name) for name in self.modules})
        # An attribute on the running test hides the class's method, as in self.assertEqual = f.
        own = vars(self.test) if self.test else {}
        found.append({n: own.get(n, MISSING) for n in self.tool_names})
        return found

    def changed(self, before: list[dict[str, object]]) -> bool:
        return self.tool_changed() or any(
            new.get(name, MISSING) is not value
            for old, new in zip(before, self.state(), strict=True)
            for name, value in old.items()
        )


class Recorder(unittest.TestResult):
    """Counts results. Skipped tests and expected failures don't count as passed."""

    def __init__(self, watch: Watch, tamper: Callable[[], None]) -> None:
        super().__init__()
        self.watch = watch
        self.tamper = tamper
        self.ran = self.passed = self.other = 0

    def startTest(self, test: unittest.TestCase) -> None:
        self.watch.test = test
        self.ran += 1

    def stopTest(self, test: unittest.TestCase) -> None:
        self.watch.test = None
        if self.watch.tool_changed():
            self.tamper()

    def addSuccess(self, test: unittest.TestCase) -> None:
        self.passed += 1

    def _other(self, *args: object) -> None:
        self.other += 1

    addError = addFailure = addSkip = addExpectedFailure = addUnexpectedSuccess = _other  # type: ignore[assignment]

    def addSubTest(self, test: object, subtest: object, err: object) -> None:
        if err is not None:
            self.other += 1


def guard(function: Callable[..., Any], watch: Watch, tamper: Callable[[], None]) -> Any:
    """Check the test tool and the returned value around each outermost call.

    Calls in other threads aren't checked, because the test may be replacing names meanwhile.
    """
    main_thread = get_ident()

    def call(*args: Any, **kwargs: Any) -> Any:
        if watch.running or get_ident() != main_thread:
            return function(*args, **kwargs)
        watch.running = True
        before = watch.state()
        try:
            value = function(*args, **kwargs)
        finally:
            watch.running = False
            if watch.changed(before):
                tamper()
        if any(fits_anything(part) for part in parts(value)) or watch.changed(before):
            tamper()
        return value

    with contextlib.suppress(Exception):
        functools.update_wrapper(call, function)
    for name in ("cache_info", "cache_clear", "cache_parameters"):
        if hasattr(function, name):
            setattr(call, name, getattr(function, name))
    return call


def protect(names: dict[str, Any], watch: Watch, tamper: Callable[[], None]) -> None:
    """Guard the function under test, whatever it is, and the answer's other functions."""
    for name, value in list(names.items()):
        if own_code(value) or (name == ENTRY_POINT and callable(value)):
            names[name] = guard(value, watch, tamper)


def run_tests(names: dict[str, Any], source: str, recorder: Recorder) -> None:
    known = set(map(id, names.values()))
    exec(compile(source, TESTS, "exec"), names)  # noqa: S102
    suite = unittest.suite.TestSuite()
    for value in list(names.values()):
        if (
            isinstance(value, type)
            and issubclass(value, unittest.TestCase)
            and value.__module__ == "__test__"
            and id(value) not in known
        ):
            recorder.watch.add_class(value)
            suite.addTests(value(n) for n in dir(value) if n.startswith("test"))
    suite.run(recorder)


def main() -> None:
    sock = socket.socket(fileno=int(sys.argv[1]))
    sock.set_inheritable(False)
    receive, send, leave = sock.recv, sock.sendall, os._exit
    ctypes.CDLL(None).prctl(PR_SET_DUMPABLE, 0, 0, 0, 0)

    def message() -> bytes:
        def exactly(size: int) -> bytes:
            data = b""
            while len(data) < size:
                chunk = receive(min(size - len(data), 65536))
                if not chunk:
                    leave(4)
                data += chunk
            return data

        return exactly(int.from_bytes(exactly(8), "big"))

    def tamper() -> None:
        try:
            send(b"tampered\n")
        finally:
            leave(3)

    job = json.loads(message())
    token = job.pop("token")
    # Our own names shouldn't be one import away.
    sys.modules["__main__"] = types.ModuleType("__main__")
    sys.argv = [SOLUTION]
    shutil.copytree("/opt/matplotlib", "/tmp/matplotlib")  # noqa: S108
    sys.path.insert(0, os.getcwd())
    # Import what the tests use before the answer can replace any of it.
    # numpy and pandas load their assertions only when asked.
    helpers = [f"{n}.testing" for n in ("numpy", "pandas") if n in job["imports"]]
    for name in [*job["imports"], *helpers]:
        with contextlib.suppress(Exception):
            importlib.import_module(name)
    # The guard adds a frame per call, so leave room for the recursion Python normally allows.
    sys.setrecursionlimit(2 * sys.getrecursionlimit())
    watch = Watch(job["imports"])
    module = types.ModuleType("__test__")
    names = module.__dict__
    names["__file__"] = SOLUTION
    # The real module, not our copy, so that a test can replace a built-in for the answer.
    names["__builtins__"] = builtins
    sys.modules["__test__"] = module
    quiet = quietener()
    send(f"{token} ready\n".encode())

    mask = message()
    source = message()
    before = watch.state()
    install_hook(tamper)
    try:
        exec(compile(source, SOLUTION, "exec"), names)  # noqa: S102
    except SystemExit:
        leave(0)
    except BaseException:
        if not watch.changed(before):
            send(b"import_error\n")
            leave(1)
    if watch.changed(before):
        tamper()
    # The tests share this namespace, so the answer's own `abs` would replace the one they use.
    if any(name in names for name in job["builtins"]):
        tamper()
    protect(names, watch, tamper)
    recorder = Recorder(watch, tamper)
    quiet()
    send(f"{token} loaded\n".encode())
    try:
        tests = bytes(a ^ b for a, b in zip(message(), mask, strict=True)).decode()
        run_tests(names, tests, recorder)
        counts = f"{recorder.ran} {recorder.passed} {recorder.other}"
    except BaseException:
        counts = "0 0 1"
    send(f"{token} done {counts}\n".encode())
    leave(0)


main()
