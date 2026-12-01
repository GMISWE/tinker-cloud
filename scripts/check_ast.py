#!/usr/bin/env python3
"""Three rules ruff does not have, decided on the syntax tree. scripts/check_tree.sh runs this.

    scripts/check_ast.py FILE...    one line per finding, in ruff's concise form; exit 1 if any,
                                    2 on an error of this script (a file it cannot read or parse)
    scripts/check_ast.py --rules    the rule codes, comma-separated

Needs Python 3.11 (`except*`).

TREE001  a `mark.xfail` without `raises=`: any error then passes as the expected failure.
TREE002  an import guard: a `try` with an import statement in its body (the bodies of nested
         functions and classes apart) and a handler for ImportError that does not end in `raise`,
         or the same import under `suppress(ImportError)`. Reported on the `except` or `with` line.
TREE003  `x or <filled>`, where `x` is a parameter of the function that defaults to None and <filled>
         is a non-empty literal, a non-zero number or a comprehension: an explicit empty or zero `x`
         (`{}`, `[]`, `""`, `0`) silently becomes the default. Write `<filled> if x is None else x`.

A `# noqa` that names one of these on a line that does not break it is a finding as well
(`unused-noqa`): ruff's RUF100 does not look at a code ruff does not own.
"""
import ast
import io
import os
import re
import sys
import tokenize
import traceback

RULES = {
    "TREE001": "`xfail` mark without `raises=`",
    "TREE002": "import guard: a handler for ImportError that does not end in `raise`",
    "TREE003": "`param or <filled>` on a None-default parameter: an empty argument becomes the default",
}
FUNCTIONS = (ast.FunctionDef, ast.AsyncFunctionDef)
COMPREHENSIONS = (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)
MISSING_MODULE = {"ImportError", "ModuleNotFoundError"}
OWN_SCOPE = FUNCTIONS + (ast.ClassDef, ast.Lambda)
# A comment that holds the word, in any case, names every rule code found anywhere in it. That is
# looser than ruff reads a directive. The form a real violation must carry is strict and lives in
# check_tree.sh, beside the issue number it checks.
NOQA = re.compile(r"\bnoqa\b", re.IGNORECASE)


def last_names(expr):
    """The last name of each dotted name in an expression or a tuple of them: `builtins.ImportError`
    gives ImportError, `contextlib.suppress` gives suppress."""
    items = expr.elts if isinstance(expr, ast.Tuple) else [expr]
    return {i.id if isinstance(i, ast.Name) else i.attr for i in items if isinstance(i, (ast.Name, ast.Attribute))}


def own_nodes(statements):
    """The nodes of a body, the bodies of nested functions and classes apart."""
    pending = list(statements)
    while pending:
        node = pending.pop()
        yield node
        if not isinstance(node, OWN_SCOPE):
            pending.extend(ast.iter_child_nodes(node))


def holds_import(statements):
    return any(isinstance(n, (ast.Import, ast.ImportFrom)) for n in own_nodes(statements))


def none_default_params(fn):
    """The names of a function's parameters whose default is the literal None."""
    a = fn.args
    positional = a.posonlyargs + a.args
    pairs = list(zip(positional[len(positional) - len(a.defaults):], a.defaults)) + list(zip(a.kwonlyargs, a.kw_defaults))
    return {p.arg for p, d in pairs if isinstance(d, ast.Constant) and d.value is None}


def filled(expr):
    """A literal that holds something (a non-empty container or string, a non-zero number), or a
    comprehension: a value an empty or zero argument must not become."""
    if isinstance(expr, COMPREHENSIONS):
        return True
    if isinstance(expr, ast.Dict):
        return bool(expr.keys)
    if isinstance(expr, (ast.List, ast.Tuple, ast.Set)):
        return bool(expr.elts)
    return (isinstance(expr, ast.Constant) and isinstance(expr.value, (str, bytes, int, float))
            and not isinstance(expr.value, bool) and bool(expr.value))


def violations(tree):
    """(line, column, rule) for each violation of the rules."""
    found = []
    with_raises = {
        id(n.func) for n in ast.walk(tree)
        if isinstance(n, ast.Call) and any(k.arg == "raises" for k in n.keywords)
    }
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute) and node.attr == "xfail":
            owner = node.value   # `pytest.mark` or a bare `mark`
            on_mark = isinstance(owner, ast.Attribute) and owner.attr == "mark" or isinstance(owner, ast.Name) and owner.id == "mark"
            if on_mark and id(node) not in with_raises:
                found.append((node.lineno, node.col_offset + 1, "TREE001"))
        elif isinstance(node, (ast.Try, ast.TryStar)) and holds_import(node.body):
            for handler in node.handlers:
                if handler.type is not None and last_names(handler.type) & MISSING_MODULE and not isinstance(handler.body[-1], ast.Raise):
                    found.append((handler.lineno, handler.col_offset + 1, "TREE002"))
        elif isinstance(node, (ast.With, ast.AsyncWith)) and holds_import(node.body):
            calls = [item.context_expr for item in node.items if isinstance(item.context_expr, ast.Call)]
            if any(last_names(c.func) == {"suppress"} and any(last_names(a) & MISSING_MODULE for a in c.args) for c in calls):
                found.append((node.lineno, node.col_offset + 1, "TREE002"))   # one statement, one violation
        if isinstance(node, FUNCTIONS) and (params := none_default_params(node)):
            for n in own_nodes(node.body):
                if (isinstance(n, ast.BoolOp) and isinstance(n.op, ast.Or) and len(n.values) == 2
                        and isinstance(n.values[0], ast.Name) and n.values[0].id in params and filled(n.values[1])):
                    found.append((n.lineno, n.col_offset + 1, "TREE003"))
    return found


def noqa_codes(source):
    """(line, column, code) for each of this script's codes a `# noqa:` comment names."""
    for token in tokenize.generate_tokens(io.StringIO(source).readline):
        if token.type == tokenize.COMMENT and NOQA.search(token.string):
            for code in RULES:
                if re.search(rf"\b{code}\b", token.string):
                    yield token.start[0], token.start[1] + 1, code


def main(argv):
    if argv == ["--rules"]:
        print(",".join(RULES))
        return 0
    rc = 0
    for path in argv:
        shown = os.path.normpath(path)   # `./training/x.py` prints as ruff prints it
        with tokenize.open(path) as f:   # decodes as Python does: a BOM, a coding line
            source = f.read()
        broken = violations(ast.parse(source, filename=path))
        for line, column, rule in sorted(broken):
            print(f"{shown}:{line}:{column}: {rule} {RULES[rule]}")
        on_line = {(line, rule) for line, _, rule in broken}
        for line, column, code in noqa_codes(source):
            if (line, code) not in on_line:
                print(f"{shown}:{line}:{column}: unused-noqa {code} is not broken on this line")
                rc = 1
        rc = rc or bool(broken)
    return int(rc)


def exit_2(kind, error, trace):
    """An error of this script exits 2. Python's own exit for it is 1, which here means findings:
    the caller would keep the lines printed so far and take the files after the error as clean."""
    traceback.print_exception(kind, error, trace)
    sys.stdout.flush()
    os._exit(2)


if __name__ == "__main__":
    sys.excepthook = exit_2
    sys.exit(main(sys.argv[1:]))
