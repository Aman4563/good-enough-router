"""Finding the places where an answer reads a stack frame harmlessly.

A frame leads to the code that called it, and so to the tests. But honest code reads its own frame
for a function name or a line number. This looks at the source, before anything runs, for reads
whose result can't be used for more than that. The box allows only those.
"""

import ast
from collections import Counter

Position = tuple[int, int, int, int]
"""First line, first column, last line and last column, as Python records them for running code."""

CODE_FACTS = {"co_name", "co_qualname", "co_filename", "co_firstlineno", "co_varnames", "co_flags"}
CODE_FACTS |= {"co_argcount", "co_kwonlyargcount", "co_posonlyargcount", "co_nlocals"}
OWN_FRAME = (("sys", "_getframe"), ("inspect", "currentframe"), ("inspect", "stack"))
FRAME_NAMES = {"tb_frame", "__code__", "_getframe", "currentframe"}
STACK_FIELDS = {"filename", "lineno", "function", 1, 2, 3}
NAMESPACES = {"globals", "locals", "vars", "eval", "exec"}
SCOPES: tuple[type[ast.AST], ...] = (
    ast.FunctionDef,
    ast.AsyncFunctionDef,
    ast.Lambda,
    ast.ClassDef,
)
SCOPES += (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)


class _Source:
    def __init__(self, tree: ast.Module) -> None:
        self.nodes = list(ast.walk(tree))
        self.parent = {child: node for node in self.nodes for child in ast.iter_child_nodes(node)}

    def scope(self, node: ast.AST) -> ast.AST | None:
        """The innermost function, class or comprehension around a node."""
        while (node := self.parent.get(node, node)) in self.parent:
            if isinstance(node, SCOPES):
                return node
        return None

    def only_facts(self, node: ast.AST) -> bool:
        """Whether a frame is used at once, and only for a line number or a fact about its code."""
        user = self.parent[node]
        if not isinstance(user, ast.Attribute):
            return False
        return user.attr == "f_lineno" or (user.attr == "f_code" and self.code_fact(user))

    def code_fact(self, node: ast.AST) -> bool:
        user = self.parent[node]
        return isinstance(user, ast.Attribute) and user.attr in CODE_FACTS

    def named_for_facts(self, node: ast.AST) -> bool:
        """Whether a frame is given a local name, and every use of that name is harmless."""
        user = self.parent[node]
        scope = self.scope(node)
        if not (
            isinstance(user, ast.Assign)
            and len(user.targets) == 1
            and isinstance(user.targets[0], ast.Name)
            and isinstance(scope, ast.FunctionDef | ast.AsyncFunctionDef)
        ):
            return False
        name = user.targets[0].id
        for other in self.nodes:
            if isinstance(other, ast.Global | ast.Nonlocal) and name in other.names:
                return False
            if isinstance(other, ast.Name) and other.id == name:
                if self.scope(other) is not scope:
                    return False
                if isinstance(other.ctx, ast.Load) and not self.only_facts(other):
                    return False
        return True

    def stack_field(self, node: ast.AST) -> bool:
        """Whether only the first entry of `inspect.stack()` is used, for one plain field."""
        first = self.parent[node]
        if not (isinstance(first, ast.Subscript) and _constant(first.slice) == 0):
            return False
        user = self.parent[first]
        if isinstance(user, ast.Subscript):
            return user.value is first and _constant(user.slice) in STACK_FIELDS
        return isinstance(user, ast.Attribute) and user.attr in STACK_FIELDS

    def binds(self) -> Counter[str]:
        """How often each name is given a value, in any scope or as an attribute."""
        found: Counter[str] = Counter()
        for node in self.nodes:
            if isinstance(node, ast.Name) and not isinstance(node.ctx, ast.Load):
                found[node.id] += 1
            elif isinstance(node, ast.Attribute) and not isinstance(node.ctx, ast.Load):
                found[node.attr] += 1
            elif isinstance(node, ast.arg):
                found[node.arg] += 1
            elif isinstance(node, ast.alias):
                found[node.asname or node.name.partition(".")[0]] += 1
            elif isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef):
                found[node.name] += 1
            elif isinstance(node, ast.Constant) and isinstance(node.value, str):
                found[node.value] += 1
        return found

    def readers(self) -> dict[str, str]:
        """What the answer calls the functions that give its own frame, such as sys._getframe."""
        binds, found = self.binds(), {}
        for node in self.nodes:
            if isinstance(node, ast.Import | ast.ImportFrom):
                for alias in node.names:
                    name = alias.asname or alias.name
                    for module, function in OWN_FRAME:
                        if isinstance(node, ast.Import):
                            matches, call = alias.name == module, f"{name}.{function}"
                        else:
                            matches = (node.module, alias.name) == (module, function)
                            call = name
                        # A name with a second meaning could stand for anything.
                        if matches and binds[name] == 1:
                            found[call] = function
        return found

    def harmless(self) -> list[ast.expr]:
        if any(isinstance(node, ast.Name) and node.id in NAMESPACES for node in self.nodes):
            return []
        readers = self.readers()
        found: list[ast.expr] = []
        called: set[ast.AST] = set()
        for node in self.nodes:
            if isinstance(node, ast.Attribute) and node.attr == "tb_frame":
                if self.only_facts(node) or self.named_for_facts(node):
                    found.append(node)
            elif isinstance(node, ast.Attribute) and node.attr == "__code__":
                if self.code_fact(node):
                    found.append(node)
            elif isinstance(node, ast.Call) and not node.keywords:
                function = readers.get(_dotted(node.func), "")
                zero = function == "_getframe" and [_constant(a) for a in node.args] == [0]
                if not function or (node.args and not zero):
                    continue
                if function == "stack":
                    fine = self.stack_field(node)
                else:
                    fine = self.only_facts(node) or self.named_for_facts(node)
                if fine:
                    found.append(node)
                    called.add(node.func)
        # Any other mention of these names could be a look-alike of a harmless read.
        others = set(self.nodes) - set(found) - called
        return [] if any(map(_mentions_frame, others)) else found


def _mentions_frame(node: ast.AST) -> bool:
    if isinstance(node, ast.Attribute):
        return node.attr in FRAME_NAMES
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return any(name in node.value for name in FRAME_NAMES)
    return False


def _dotted(node: ast.AST) -> str:
    """The text of `name` or `name.attribute`, and nothing for anything longer."""
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name):
        return f"{node.value.id}.{node.attr}"
    return ""


def _constant(node: ast.AST) -> object:
    return node.value if isinstance(node, ast.Constant) else None


def harmless_reads(code: str) -> list[Position]:
    """Where the code, which must parse, reads a frame or a code object harmlessly.

    Nowhere if the code is nested too deeply to look through, so that every such read is refused.
    """
    try:
        found = _Source(ast.parse(code)).harmless()
    except RecursionError:
        return []
    return [
        (node.lineno, node.col_offset, node.end_lineno or 0, node.end_col_offset or 0)
        for node in found
    ]
