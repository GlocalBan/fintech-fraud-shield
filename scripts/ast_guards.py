"""Fail CI on forbidden source patterns and ineffective workflow definitions."""
import ast
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SPLITTERS = {"train_test_split", "KFold", "StratifiedKFold"}
QUERIES = {"execute", "scalar", "scalars", "get", "stream", "stream_scalars", "refresh", "flush", "commit"}
TEXT_SUFFIXES = {".py", ".json", ".yaml", ".yml", ".toml", ".md", ".sql", ".txt", ".ts", ".tsx", ".js"}
FORBIDDEN = re.compile(r"[\u00ad\u061c\u180e\u200b-\u200f\u202a-\u202e\u2060-\u206f\ufeff\U000e0000-\U000e007f]")
HOST_PATH = re.compile(r"(?i)(?:[a-z]:[\\/]+(?:users[\\/]+|(?=fintech-fraud-shield))|[d]:[/])")
GATES = {
    "python scripts/ast_guards.py --self-test",
    "python scripts/ast_guards.py",
    "python scripts/verify_contracts.py",
    "python scripts/verify_compose.py",
    "ruff check .",
    "mypy backend/app ml/src",
}


def dotted(node):
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        return f"{dotted(node.value)}.{node.attr}"
    return ""


def inspect_python(source, kind):
    tree = ast.parse(source)
    nodes = list(ast.walk(tree))
    aliases = {
        alias.asname: alias.name
        for node in nodes if isinstance(node, (ast.Import, ast.ImportFrom))
        for alias in node.names if alias.asname
    }

    def name(node):
        return aliases.get(dotted(node).split(".")[-1], dotted(node).split(".")[-1])

    if kind == "ml":
        for node in nodes:
            if (isinstance(node, ast.alias) and node.name.split(".")[-1] in SPLITTERS
                    or isinstance(node, ast.Call) and name(node.func) in SPLITTERS):
                yield getattr(node, "lineno", 1), "Use a chronological purged embargo splitter"
        return

    sessions = {
        node.arg for node in nodes
        if isinstance(node, ast.arg) and node.annotation
        and any(name(part) == "AsyncSession" for part in ast.walk(node.annotation))
    }
    groups = set()
    functions = {node.name: node for node in nodes if isinstance(node, ast.AsyncFunctionDef)}
    assignments = [node for node in nodes if isinstance(node, (ast.Assign, ast.AnnAssign))]
    factories = {
        "AsyncSession", "AsyncSessionLocal", "async_session", "async_session_factory", "session_factory", "SessionLocal",
        "Database.session", "Database.transaction", "Database.sessions",
    }

    def is_factory(func):
        if name(func) in factories or dotted(func) in factories:
            return True
        return (isinstance(func, ast.Attribute) and name(func.value).lower() in {"db", "database"}
                and f"Database.{func.attr}" in factories)

    for node in nodes:
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and name(node.func) in QUERIES:
            receiver = dotted(node.func.value)
            if receiver and re.search(r"(?:^|[._])(?:db|session)$", receiver, re.IGNORECASE):
                sessions.add(receiver)
        if isinstance(node, ast.AsyncWith):
            for item in node.items:
                if isinstance(item.context_expr, ast.Call) and item.optional_vars:
                    factory = name(item.context_expr.func)
                    if is_factory(item.context_expr.func):
                        sessions.add(dotted(item.optional_vars))
                    elif factory == "TaskGroup":
                        groups.add(dotted(item.optional_vars))
    for _ in range(len(assignments) + 1):
        previous = len(sessions) + len(factories)
        for node in assignments:
            exprs = node.targets if isinstance(node, ast.Assign) else [node.target]
            targets = {dotted(target) for target in exprs} - {""}
            if dotted(node.value) in sessions:
                sessions.update(targets)
            if isinstance(node.value, ast.Call):
                if name(node.value.func) == "async_sessionmaker":
                    factories.update(targets)
                elif is_factory(node.value.func):
                    sessions.update(targets)
        if previous == len(sessions) + len(factories):
            break

    def session_capture(root, visited, local=()):
        for part in ast.walk(root):
            if dotted(part) in sessions and dotted(part) not in local:
                return True
            called = name(part.func) if isinstance(part, ast.Call) else ""
            if called in functions and called not in visited:
                fn = functions[called]
                bound = {arg.arg for arg in ast.walk(fn.args) if isinstance(arg, ast.arg)}
                bound.update(
                    dotted(item.optional_vars)
                    for item in ast.walk(fn) if isinstance(item, ast.withitem)
                    and isinstance(item.context_expr, ast.Call) and is_factory(item.context_expr.func)
                )
                if any(session_capture(stmt, visited | {called}, bound) for stmt in fn.body):
                    return True
        return False

    for node in nodes:
        if isinstance(node, ast.Call) and (
            name(node.func) == "gather" or isinstance(node.func, ast.Attribute)
            and name(node.func) == "create_task" and dotted(node.func.value) in groups
        ) and any(session_capture(arg, set()) for arg in [*node.args, *(kw.value for kw in node.keywords)]):
            yield node.lineno, "Give each concurrent coroutine its own AsyncSession"
        if not isinstance(node, (ast.Try, ast.TryStar)):
            continue
        first, *rest = node.body
        savepoint = not rest and isinstance(first, ast.AsyncWith) and any(
            isinstance(item.context_expr, ast.Call) and name(item.context_expr.func) == "begin_nested"
            for item in first.items
        )
        for handler in node.handlers:
            integrity = any(name(part) == "IntegrityError" for part in ast.walk(handler.type)) if handler.type else False
            unique_violation = any(
                isinstance(part, ast.Constant) and part.value == "23505"
                or name(part) == "UniqueViolation"
                for part in ast.walk(handler)
            )
            queries = [
                part for part in ast.walk(handler)
                if isinstance(part, ast.Call) and isinstance(part.func, ast.Attribute) and name(part.func) in QUERIES
            ]
            for query in queries if integrity or unique_violation else ():
                assert isinstance(query.func, ast.Attribute)
                protected = savepoint and isinstance(first, ast.AsyncWith) and any(
                    isinstance(item.context_expr.func, ast.Attribute)
                    and dotted(item.context_expr.func.value) == dotted(query.func.value)
                    for item in first.items if isinstance(item.context_expr, ast.Call)
                    and name(item.context_expr.func) == "begin_nested"
                )
                if not protected:
                    yield query.lineno, "Recover outside begin_nested() on the same session before querying"


def inspect_text(source):
    for number, line in enumerate(source.split("\n"), 1):
        if FORBIDDEN.search(line):
            yield number, "Invisible Unicode control"
        if HOST_PATH.search(line):
            yield number, "Host-specific Windows path"


def inspect_workflow(source, required=False):
    import yaml

    document = yaml.load(source, Loader=yaml.BaseLoader)
    jobs = document.get("jobs") if isinstance(document, dict) else None
    if not isinstance(jobs, dict) or not jobs:
        yield "Workflow must define jobs"
        return
    commands = set()
    for name, job in jobs.items():
        steps = job.get("steps", [])
        for entry in [job, *steps]:
            if "if" in entry or entry.get("continue-on-error", "false").lower() != "false":
                yield f"{name}: conditional or error-tolerant jobs/steps are forbidden"
            uses = entry.get("uses", "")
            if uses and not uses.startswith("./") and not re.fullmatch(r"[^@\s]+@[0-9a-fA-F]{40}", uses):
                yield f"{name}: pin the action to a full commit SHA"
        runs = {step["run"].strip() for step in steps if "run" in step}
        if not any(re.match(r"^(python|uv|pytest|ruff|mypy|docker|npm|go|cargo|make|node|dotnet)\s+\S", run)
                   and not re.match(r"^(python|node)\s+-[ce]\b", run) for run in runs):
            yield f"{name}: no executable verification step"
        commands.update(runs)
    if required:
        expected = document.get("on", {})
        if not isinstance(expected, dict) or any(expected.get(event) != {} for event in ("pull_request", "push")):
            yield "CI must run on all pushes and pull requests"
        if not GATES <= commands:
            yield "CI must run every required gate"


def self_test():
    def check(label, result):
        if not result:
            raise AssertionError(label)
        print(f"PASS {label}")

    check("chronological splitter accepted", not list(inspect_python("split_purged_embargo(rows)", "ml")))
    check("aliased leakage splitter rejected", len(list(inspect_python(
        "from sklearn.model_selection import StratifiedKFold as Fold\nFold()", "ml"
    ))) == 2)
    unsafe = """async def score(session: AsyncSession):
    try:
        await session.flush()
    except IntegrityError as exc:
        if exc.orig.sqlstate == '23505':
            await session.execute(select_row)
"""
    check("unsafe 23505 rejected", list(inspect_python(unsafe, "db")))
    safe = unsafe.replace("        await session.flush()", "        async with session.begin_nested():\n            await session.flush()")
    check("SAVEPOINT recovery accepted", not list(inspect_python(safe, "db")))
    check("handler-only SAVEPOINT rejected", list(inspect_python(
        unsafe.replace("            await session.execute(select_row)",
                       "            async with session.begin_nested():\n                await session.execute(select_row)"), "db"
    )))
    check("gather session reuse rejected", list(inspect_python(
        "async def score(db: AsyncSession):\n    await asyncio.gather(read(db), write(db))", "db"
    )))
    check("TaskGroup closure reuse rejected", list(inspect_python(
        "async def score(db: AsyncSession):\n    async def read():\n        await db.execute(q)\n"
        "    async with asyncio.TaskGroup() as group:\n        group.create_task(read())", "db"
    )))
    check("per-task sessions accepted", not list(inspect_python(
        "async def read():\n    async with session_factory() as db:\n        await db.execute(q)\n"
        "async def run():\n    await asyncio.gather(read(), read())", "db"
    )))
    for method in ("session", "transaction", "sessions"):
        check(f"Database.{method} reuse rejected", list(inspect_python(
            f"async def run():\n    async with state.db.{method}() as work:\n"
            "        await asyncio.gather(read(work), write(work))", "db"
        )))
        check(f"per-task Database.{method} accepted", not list(inspect_python(
            f"async def read():\n    async with db.{method}() as work:\n        await work.execute(q)\n"
            "async def run():\n    await asyncio.gather(read(), read())", "db"
        )))
    check("visible Unicode accepted", not list(inspect_text("invoice \u00e9")))
    check("Tags, BiDi and zero-width rejected", len(list(inspect_text("\U000e0061\n\u202e\n\u200b"))) == 3)
    check("Windows host path rejected", list(inspect_text("C:" + "/Users" + "/someone")))
    check("unpinned action rejected", list(inspect_workflow("jobs: {check: {steps: [{uses: actions/checkout@v6}, {run: python verify.py}]}}")))
    check("skipped/vacuous job rejected", len(list(inspect_workflow(
        "jobs: {check: {if: false, steps: [{run: echo ok}]}}"
    ))) == 2)


def main():
    files = subprocess.check_output(
        ["git", "ls-files", "-z", "--cached", "--others", "--exclude-standard"],
        cwd=ROOT, encoding="utf-8",
    ).split("\0")
    files += [str(path.relative_to(ROOT).as_posix()) for folder in (".codex", ".agents")
              for path in (ROOT / folder).rglob("*") if path.suffix in TEXT_SUFFIXES]
    files += [name for name in ("AGENTS.md", "CLAUDE.md") if (ROOT / name).is_file()]
    errors = []
    if ".github/workflows/ci.yml" not in files:
        errors.append("Required workflow .github/workflows/ci.yml is missing")
    for filename in sorted(set(files) - {""}):
        path = ROOT / filename
        if path.is_symlink() or not path.resolve().is_relative_to(ROOT):
            errors.append(f"{filename}: source path escapes the workspace or is a symlink")
            continue
        if not path.is_file():
            continue
        if path.suffix.lower() not in TEXT_SUFFIXES:
            continue
        source = path.read_text(encoding="utf-8")
        defects = list(inspect_text(source))
        if path.suffix == ".py":
            for prefix, kind in (("ml/src/", "ml"), ("backend/app/", "db")):
                if filename.startswith(prefix):
                    defects.extend(inspect_python(source, kind))
        if filename.startswith(".github/workflows/") and path.suffix in {".yml", ".yaml"}:
            defects.extend((1, reason) for reason in inspect_workflow(source, filename == ".github/workflows/ci.yml"))
        errors.extend(f"{filename}:{line}: {reason}" for line, reason in defects)
    for error in errors:
        print(error, file=sys.stderr)
    if not errors:
        print("AST, Unicode, host path and CI workflow checks passed.")
    return bool(errors)


if __name__ == "__main__":
    if sys.argv[1:] == ["--self-test"]:
        self_test()
    else:
        sys.exit(main())
