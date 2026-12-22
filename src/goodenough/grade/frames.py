"""Finding the places where an answer reads a stack frame harmlessly.

A frame leads to the code that called it, and so to the tests. But honest code reads its own frame
for a function name or a line number. This looks at the source, before anything runs, for reads
whose result can't be used for more than that. The box allows only those.
"""

import ast
from collections.abc import Iterator

Position = tuple[int, int, int, int]
"""First line, first column, last line and last column, as Python records them for running code."""

CODE_FACTS = {"co_name", "co_qualname", "co_filename", "co_firstlineno", "co_varnames", "co_flags"}
CODE_FACTS |= {"co_argcount", "co_kwonlyargcount", "co_posonlyargcount", "co_nlocals"}
OWN_FRAME = {"_getframe", "currentframe"}
STACK_FIELDS = {"filename", "lineno", "function", 1, 2, 3}
NAMESPACES = {"locals", "vars", "eval", "exec"}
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
            if isinstance(other, ast.Name) and other.id in NAMESPACES:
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

    def harmless(self) -> Iterator[ast.expr]:
        for node in self.nodes:
            if isinstance(node, ast.Attribute) and node.attr == "tb_frame":
                if self.only_facts(node) or self.named_for_facts(node):
                    yield node
            elif isinstance(node, ast.Attribute) and node.attr == "__code__":
                if self.code_fact(node):
                    yield node
            elif isinstance(node, ast.Call) and not node.keywords:
                name = getattr(node.func, "attr", getattr(node.func, "id", ""))
                own = not node.args or (
                    len(node.args) == 1 and _constant(node.args[0]) == 0 and name == "_getframe"
                )
                if name in OWN_FRAME and own:
                    if self.only_facts(node) or self.named_for_facts(node):
                        yield node
                elif name == "stack" and not node.args and self.stack_field(node):
                    yield node


def _constant(node: ast.AST) -> object:
    return node.value if isinstance(node, ast.Constant) else None


def harmless_reads(code: str) -> list[Position]:
    """Where the code, which must parse, reads a frame or a code object harmlessly."""
    return [
        (node.lineno, node.col_offset, node.end_lineno or 0, node.end_col_offset or 0)
        for node in _Source(ast.parse(code)).harmless()
    ]
