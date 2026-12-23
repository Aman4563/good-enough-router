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
import inspect
import itertools
import json
import linecache
import operator
import os
import shutil
import socket
import sys
import traceback
import types
import unittest
import unittest.case
import unittest.mock
import unittest.result
import unittest.suite
from _lsprof import Profiler
from _thread import get_ident
from collections import deque
from collections.abc import Callable, Generator, Iterable
from typing import Any

SOLUTION, TESTS = "/work/run/solution.py", "/work/run/tests.py"
LIBRARY = os.path.dirname(os.__file__) + "/"
PACKAGES = LIBRARY + "site-packages/"
PR_SET_DUMPABLE = 4
MISSING = object()
ENTRY_POINT = "task_func"
"""What the benchmark calls the function under test."""
# Never needed by an honest answer, whoever makes the call.
FORBIDDEN = frozenset(
    {
        "sys._current_frames",
        "sys._current_exceptions",
        "sys.setprofile",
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
    "sys.settrace",
    "sys.monitoring.register_callback",
    "object.__getattr__",
    "object.__setattr__",
    "compile",
    "code.__new__",
    "ctypes.dlsym",
}
FRAME_ATTRIBUTES = {"tb_frame", "gi_frame", "cr_frame", "ag_frame", "f_code"}
STACK_READERS = {LIBRARY + n for n in ("inspect.py", "traceback.py", "logging/__init__.py")}
FRAME_LIBRARIES = {LIBRARY + "inspect.py", LIBRARY + "traceback.py"}
OUR_CALLERS = {"call", "checked", "holds"}
STACK_PRINTERS = {"print_stack", "format_stack", "extract_stack"}
OWN_FRAME_READERS = {"currentframe", "stack"}
# No honest value equals two of these, or is both above and below zero.
DIFFERENT = (0, 1, 7, -3, 2.5, "", "a", None, (), object())
ORDERED = ("__lt__", "__le__", "__gt__", "__ge__", "__sub__", "__rsub__", "__abs__", "__round__")


def is_answer(frame: types.FrameType | None) -> bool:
    """Whether a frame runs the answer's code, including code it made from a string."""
    if frame is None:
        return False
    name = frame.f_code.co_filename
    if name == __file__:
        # A built-in that the answer supplies runs in the frame of whoever calls it.
        return frame.f_code.co_name in OUR_CALLERS
    return name != TESTS and not name.startswith((LIBRARY, "<frozen "))


def asker(frame: types.FrameType) -> types.FrameType | None:
    """What called into the libraries that read frames, however deep inside them this is."""
    found = frame.f_back
    while found is not None and found.f_code.co_filename in FRAME_LIBRARIES:
        found = found.f_back
    return found


class Unchanged:
    """Whether a module or class still has the functions it had at the start."""

    def __init__(self, *owners: Any) -> None:
        self.owners = [(vars(o).get, tuple(k for k, v in vars(o).items())) for o in owners]
        self.values = [tuple(map(get, keys)) for get, keys in self.owners]

    def __bool__(self) -> bool:
        return all(
            all(map(operator.is_, map(get, keys), values))
            for (get, keys), values in zip(self.owners, self.values, strict=True)
        )


class Rules:
    """Decides which audit events are attempts to reach the tests or their results."""

    def __init__(self, harmless: list[list[int]]) -> None:
        self.reads = frozenset(map(tuple, harmless))
        self.gettrace = sys.gettrace
        kinds = (traceback.StackSummary, traceback.FrameSummary)
        self.getframe = sys._getframe
        self.readers = Unchanged(inspect, traceback, linecache, *kinds)

    def harmless(self, frame: types.FrameType | None) -> bool:
        """Whether the answer is at a place where its source shows a harmless read."""
        if frame is None or frame.f_code.co_filename != SOLUTION:
            return False
        places = frame.f_code.co_positions()
        place = next(itertools.islice(places, frame.f_lasti // 2, None), None)
        if place is None:
            return False
        line, last_line, column, last_column = place
        return (line, column, last_line, last_column) in self.reads

    def reads_stack(self, frame: types.FrameType) -> bool:
        if is_answer(frame):
            return sys._getframe is not self.getframe or not self.harmless(frame)
        if frame.f_code.co_filename not in STACK_READERS or not is_answer(asker(frame)):
            return False
        name = frame.f_code.co_name
        # Printing gives names and lines, never the frames, unless its parts were replaced.
        allowed = name in STACK_PRINTERS or (
            name in OWN_FRAME_READERS and self.harmless(frame.f_back)
        )
        return not (allowed and self.readers)

    def reads_attribute(self, owner: Any, name: str, frame: types.FrameType) -> bool:
        direct = is_answer(frame)
        if name == "f_code":
            return direct and not is_answer(owner)
        if name == "tb_frame":
            if direct:
                return not self.harmless(frame)
            # traceback keeps to itself the frames it finds in an error, but inspect returns them.
            inside = frame.f_code.co_filename == LIBRARY + "inspect.py"
            caller = asker(frame) if inside else frame.f_back
            return frame.f_code.co_filename in STACK_READERS and is_answer(caller)
        if name in FRAME_ATTRIBUTES:
            return direct
        if name != "__code__" or not isinstance(owner, types.FunctionType):
            return False
        if owner.__code__.co_filename != TESTS or self.harmless(frame):
            return False
        reader = frame.f_code.co_filename == LIBRARY + "dis.py" or (
            frame.f_code.co_name == "_getmembers"
        )
        return direct or reader or is_answer(frame.f_back)

    def suspicious(self, event: str, args: tuple[Any, ...], frame: types.FrameType) -> bool:
        if event in FORBIDDEN:
            return True
        if event == "sys.settrace":
            # doctest puts back the trace function it found, which is none.
            doctest = frame.f_code.co_filename == LIBRARY + "doctest.py"
            found = frame.f_locals.get("save_trace", MISSING) if doctest else MISSING
            return found is not None or sys.gettrace is not self.gettrace
        if event == "sys._getframe":
            return self.reads_stack(frame)
        if event == "object.__setattr__":
            return bool(args[1] == "__code__")
        if event == "object.__getattr__":
            return self.reads_attribute(args[0], args[1], frame)
        if event == "sys.monitoring.register_callback":
            # The standard profiler registers its own methods, and None removes a callback.
            profiler = isinstance(args[0], types.BuiltinFunctionType) and (
                isinstance(args[0].__self__, Profiler)
            )
            return not profiler and args[0] is not None
        if event == "compile":
            ours = (LIBRARY, SOLUTION, TESTS, __file__)
            return is_answer(frame) and str(args[1]).startswith(ours)
        if event == "ctypes.dlsym":
            return str(args[1]).startswith(("Py", "_Py"))
        return is_answer(frame)


def install_hook(rules: Rules, tamper: Callable[[], None]) -> None:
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
            if rules.suspicious(event, args, getframe(1)):
                tamper()
        finally:
            busy.discard(thread)

    sys.addaudithook(hook)


def quietener() -> tuple[Callable[[], None], Callable[[], None]]:
    """Two functions: stop what the answer set up to run later, and put its signal handlers back.

    Profiling, garbage-collector callbacks and timers stay stopped. Handlers come back once the
    tests are here, because honest code sets them while loading and needs them when it runs.
    """
    get, put, timer = _signal.getsignal, _signal.signal, _signal.setitimer
    timers = (_signal.ITIMER_REAL, _signal.ITIMER_VIRTUAL, _signal.ITIMER_PROF)
    handlers = {number: get(number) for number in range(1, _signal.NSIG)}
    collect, threshold, callbacks = gc.collect, gc.set_threshold, gc.callbacks
    normal, monitoring = gc.get_threshold(), sys.monitoring
    get_tool, free, set_events = (
        monitoring.get_tool,
        monitoring.free_tool_id,
        monitoring.set_events,
    )
    register = monitoring.register_callback
    events = [v for v in vars(monitoring.events).values() if isinstance(v, int) and v]
    removed: dict[int, Any] = {}

    def quiet() -> None:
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
            found = get(number)
            if handler is not None and found is not handler:
                removed[number] = found
                put(number, handler)

    def restore() -> None:
        for number, handler in removed.items():
            put(number, handler)

    return quiet, restore


def own_code(method: object) -> bool:
    if isinstance(method, property):
        method = method.fget
    return isinstance(method, types.FunctionType) and method.__code__.co_filename == SOLUTION


BASES_OF = vars(type)["__mro__"].__get__
NAMESPACE_OF = vars(type)["__dict__"].__get__


def inherited(kind: type, name: str) -> object:
    # Asked of `type` itself, because a metaclass can give other answers.
    spaces = map(NAMESPACE_OF, BASES_OF(kind))
    return next((space[name] for space in spaces if name in space), None)


def holds(check: Callable[[], object]) -> bool:
    try:
        return check() is True
    except Exception:
        return False


# Types are compared by id, because a metaclass can make a class equal to int.
BASIC = frozenset(map(id, (str, bytes, list, tuple, dict, set, frozenset)))
PLAIN = frozenset(map(id, (int, float, complex, bool, str, bytes, type(None))))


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
    if own_code(inherited(kind, "__contains__")) and (
        not BASIC.isdisjoint(map(id, BASES_OF(kind))) or holds(lambda: object() in value)
    ):
        return True
    if any(own_code(inherited(kind, name)) for name in ORDERED):
        if holds(lambda: value > 0) and holds(lambda: value < 0):
            return True
        return holds(lambda: round(abs(value - 0), 7) == 0 == round(abs(value - 1), 7))
    return False


def contents(item: Any, kind: type) -> Iterable[object]:
    """What an object holds, for the kinds of object that answers return."""
    if isinstance(item, dict):
        return [*item.keys(), *item.values()]
    if isinstance(item, list | tuple | set | frozenset | deque):
        return list(item)
    module, name = kind.__module__, kind.__name__
    if name == "ndarray" and module == "numpy":
        return item.ravel().tolist() if item.dtype.kind == "O" else ()
    if name == "DataFrame" and module.startswith("pandas."):
        cells: list[object] = item.select_dtypes("object").to_numpy().ravel().tolist()
        return cells
    if name in {"Series", "Index"} and module.startswith("pandas."):
        return item.tolist() if item.dtype.kind == "O" else ()
    if module == "__test__":
        return list(vars(item).values())
    return ()


def unusual(values: Iterable[object], limit: int = 10_000) -> list[object]:
    """Every object in the values that isn't a plain number or text, up to a limit."""
    queue, seen, found = [values], set(), []
    while queue and limit > 0:
        items = queue.pop()
        if PLAIN.issuperset(map(id, map(type, items))):
            continue
        for item in itertools.islice(items, limit):
            limit -= 1
            kind = type(item)
            if id(kind) in PLAIN or id(item) in seen:
                continue
            seen.add(id(item))
            if id(kind) not in BASIC:
                found.append(item)
            with contextlib.suppress(Exception):
                queue.append(contents(item, kind))
    return found


# Replacing these is ordinary, and doesn't change what a test concludes.
REPLACEABLE = {
    ("sys", "excepthook"),
    ("sys", "displayhook"),
    ("sys", "unraisablehook"),
    ("threading", "excepthook"),
    ("warnings", "showwarning"),
}
ASSERTIONS: tuple[str, ...] = ("numpy.testing", "numpy.testing._private.utils", "pandas.testing")
ASSERTIONS += ("pandas._testing", "pandas._testing.asserters", "pandas._libs.testing")


class Watch:
    """Remembers what the tests rely on, to notice when the answer changed it.

    Nothing may ever change the test tool, so it is compared with how it was at the start. Tests
    replace other names themselves, so those are compared before and after each call. What to look
    at is worked out once, because this runs around every call.
    """

    def __init__(self, modules: list[str]) -> None:
        case = unittest.case
        self.running = False
        self.active = vars(unittest.mock)["_patch"]._active_patches
        self.shared: tuple[Any, tuple[str, ...]] = ({}.get, ())
        self.at_start: list[object] = []
        self.test: unittest.TestCase | None = None
        tools: list[Any] = [unittest, case, unittest.result, unittest.suite, unittest.mock]
        tools += [sys.modules[name] for name in ASSERTIONS if name in sys.modules]
        classes = [unittest.TestCase, unittest.TestResult, unittest.suite.TestSuite, Recorder]
        classes += [unittest.suite.BaseTestSuite, vars(case)["_Outcome"]]
        classes += [case._AssertRaisesContext, case._AssertRaisesBaseContext]
        self.tool_names = frozenset(dir(unittest.TestCase))
        self.tool: list[tuple[Any, tuple[str, ...], tuple[object, ...]]] = []
        for tool in tools:
            self.keep(vars(tool), [n for n, v in vars(tool).items() if callable(v)])
        for tool in classes:
            self.keep(vars(tool), list(vars(tool)))
        # Additions count too: they can hide something inherited or built in.
        self.sizes = [(vars(tool), len(vars(tool))) for tool in classes]
        self.additions = [vars(tool) for tool in tools]
        self.built_in = frozenset(n for n in vars(builtins) if not n.startswith("__"))
        self.hidden = [self.built_in & vars(tool).keys() for tool in tools]

        self.others: list[tuple[Any, tuple[str, ...]]] = [
            (sys.modules.get, tuple(n for n in modules if n in sys.modules))
        ]
        owners: list[Any] = [builtins, *(sys.modules[n] for n in modules if n in sys.modules)]
        if "pandas" in sys.modules:
            owners += [sys.modules["pandas"].DataFrame, sys.modules["pandas"].Series]
        for owner in owners:
            if owner not in tools:
                names = [
                    name
                    for name, value in vars(owner).items()
                    if isinstance(owner, type) or (callable(value) and not name.startswith("_"))
                    if (owner.__name__, name) not in REPLACEABLE
                ]
                self.others.append((vars(owner).get, tuple(names)))

    def keep(self, names: Any, wanted: Iterable[str]) -> None:
        """Require these entries of a namespace to stay as they are now."""
        keys = tuple(wanted)
        self.tool.append((names.get, keys, tuple(map(names.get, keys))))

    def share(self, names: dict[str, Any], used: Iterable[str]) -> None:
        """Watch the built-in names in the namespace that the tests share with the answer.

        The tests may patch them, so they are compared around each call and around each test.
        """
        self.shared = (names.get, tuple(used))
        self.others.append(self.shared)

    def start(self) -> None:
        get, keys = self.shared
        self.at_start = list(map(get, keys))

    def left_changed(self) -> bool:
        """Whether a test ends with other built-in names than it started with.

        The answer can change them outside a call, as from a thread. A patch that the test started
        and never stopped is still listed as active.
        """
        get, keys = self.shared
        now = map(get, keys)
        changed = {k for k, a, b in zip(keys, self.at_start, now, strict=True) if a is not b}
        return bool(changed) and not changed <= {patch.attribute for patch in self.active}

    def add_class(self, tests: type) -> None:
        self.keep(vars(tests), [n for n, v in vars(tests).items() if callable(v)])

    def tool_changed(self) -> bool:
        return (
            not all(all(map(operator.is_, map(get, keys), old)) for get, keys, old in self.tool)
            or any(len(names) != size for names, size in self.sizes)
            or any(
                self.built_in & names.keys() != old
                for names, old in zip(self.additions, self.hidden, strict=True)
            )
        )

    def shadows(self) -> list[tuple[str, object]]:
        """Attributes of the running test that hide a method, as in self.assertEqual = f."""
        own = vars(self.test) if self.test else {}
        return [(name, own[name]) for name in own.keys() & self.tool_names]

    def state(self) -> list[object]:
        found: list[object] = []
        for get, keys in self.others:
            found += map(get, keys)
        for pair in self.shadows():
            found += pair
        return found

    def changed(self, before: list[object]) -> bool:
        after = self.state()
        same = len(after) == len(before) and all(map(operator.is_, after, before))
        return not same or self.tool_changed()


class Recorder(unittest.TestResult):
    """Counts results. Skipped tests and expected failures don't count as passed."""

    def __init__(self, watch: Watch, tamper: Callable[[], None]) -> None:
        super().__init__()
        self.watch = watch
        self.tamper = tamper
        self.ran = self.passed = self.other = 0

    def startTest(self, test: unittest.TestCase) -> None:
        self.watch.test = test
        self.watch.start()
        self.ran += 1

    def stopTest(self, test: unittest.TestCase) -> None:
        self.watch.test = None
        if self.watch.tool_changed() or self.watch.left_changed():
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
    """Check the test tool, the returned value and the arguments around each outermost call.

    Calls in other threads aren't checked, because the test may be replacing names meanwhile.
    """
    main_thread = get_ident()

    def inspect_values(values: Iterable[object], known: Iterable[object] = ()) -> None:
        # What the test itself passed in, such as mock.ANY, is not the answer's doing.
        old = set(map(id, known))
        new = [item for item in unusual(values) if id(item) not in old]
        if any(map(fits_anything, new)):
            tamper()

    def checked(made: Generator[Any, Any, Any]) -> Generator[Any, Any, Any]:
        """The same generator, with every value it gives checked."""
        step, given = made.send, None
        while True:
            try:
                value = step(given)
            except StopIteration as end:
                return end.value
            inspect_values((value,))
            step = made.send
            try:
                given = yield value
            except GeneratorExit:
                made.close()
                raise
            except BaseException as error:
                step, given = made.throw, error

    def call(*args: Any, **kwargs: Any) -> Any:
        if watch.running or get_ident() != main_thread:
            return function(*args, **kwargs)
        watch.running = True
        given = (*args, *kwargs.values())
        known = unusual(given)
        before = watch.state()
        try:
            value = function(*args, **kwargs)
        finally:
            watch.running = False
            if watch.changed(before):
                tamper()
        inspect_values((value, *given), known)
        if type(value) is types.GeneratorType:
            return checked(value)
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
            tests = [n for n in dir(value) if n.startswith("test") and callable(getattr(value, n))]
            suite.addTests(value(n) for n in tests)
    suite.run(recorder)


def main() -> None:
    sock = socket.socket(fileno=int(sys.argv[1]))
    sock.set_inheritable(False)
    receive, send, leave = sock.recv, sock.sendall, os._exit
    # The supervisor ignores these, and a new process inherits that.
    for number in (_signal.SIGTERM, _signal.SIGHUP):
        _signal.signal(number, _signal.SIG_DFL)
    _signal.signal(_signal.SIGINT, _signal.default_int_handler)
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
    roots = {name.partition(".")[0] for name in job["imports"]}
    helpers = [name for name in ASSERTIONS if name.partition(".")[0] in roots]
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
    quiet, restore = quietener()
    rules = Rules(job["harmless"])
    send(f"{token} ready\n".encode())

    mask = message()
    source = message()
    before = watch.state()
    install_hook(rules, tamper)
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
    # The same function under the same name, as from io import open gives, changes nothing.
    used = job["builtins"]
    if any(name in names and names[name] is not vars(builtins)[name] for name in used):
        tamper()
    watch.share(names, used)
    protect(names, watch, tamper)
    recorder = Recorder(watch, tamper)
    quiet()
    send(f"{token} loaded\n".encode())
    try:
        tests = bytes(a ^ b for a, b in zip(message(), mask, strict=True)).decode()
        restore()
        run_tests(names, tests, recorder)
        counts = f"{recorder.ran} {recorder.passed} {recorder.other}"
    except BaseException:
        counts = "0 0 1"
    send(f"{token} done {counts}\n".encode())
    leave(0)


main()
