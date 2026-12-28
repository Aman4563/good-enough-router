"""Command line entry point."""

from typing import Annotated

import httpx
import typer

from goodenough import __version__
from goodenough.data import fetch, freeze
from goodenough.data.reference import Log, check
from goodenough.runs import count, sources

app = typer.Typer(add_completion=False)
data = typer.Typer(no_args_is_help=True, help="Download the sources and fix the prompts.")
app.add_typer(data, name="data")
runs = typer.Typer(no_args_is_help=True, help="Download recorded runs of agents and count them.")
app.add_typer(runs, name="runs")

UNFINISHED = 75
"""Exit code for work that stopped at its time limit. Running the command again goes on."""
TRY_AGAIN = (
    "Check the connection and the free disk space, then run the same command again. "
    "It goes on where it stopped."
)


def _print_version(value: bool) -> None:
    if value:
        typer.echo(__version__)
        raise typer.Exit


@app.callback(invoke_without_command=True)
def main(
    ctx: typer.Context,
    version: Annotated[
        bool,
        typer.Option("--version", callback=_print_version, is_eager=True, help="Show the version."),
    ] = False,
) -> None:
    """Measure which cheaper LLM setup keeps quality, then route each prompt to it."""
    if ctx.invoked_subcommand is None:
        typer.echo(ctx.get_help())


@data.command("fetch")
def data_fetch() -> None:
    """Download the pinned files, about 200 MB, and check them. A stopped download goes on."""
    for path in fetch.fetch_all():
        typer.echo(f"ok {path.relative_to(fetch.CACHE)}")


@data.command("freeze")
def data_freeze(
    max_minutes: Annotated[
        float, typer.Option(help="Start no new container after this many minutes.")
    ] = 35,
) -> None:
    """Run the reference solutions in containers, then choose the prompts and write data.lock.json.

    If the lock file exists, this only checks that it would come out the same.
    """
    problems = freeze.candidates()
    log = Log()
    left = check(problems, log, max_minutes=max_minutes, say=typer.echo)
    if left:
        typer.echo(f"{left} problems still to run. Run this again to go on.", err=True)
        raise typer.Exit(UNFINISHED)
    built = freeze.freeze(fetch.CACHE, fetch.SOURCES, log.verdicts(problems), log.box)
    freeze.save(built.lock)
    _show_counts(built.lock)


@data.command("check")
def data_check() -> None:
    """Choose the prompts again from the downloads and compare with data.lock.json.

    Needs no Docker: which reference solutions passed is read from the lock file. If the log of
    those runs is on this machine, the verdicts are compared with it too.
    """
    lock = freeze.read_lock()
    try:
        note = freeze.verify(fetch.CACHE, lock)
    except freeze.NotFrozen as error:
        typer.echo(str(error), err=True)
        raise typer.Exit(1) from None
    _show_counts(lock)
    typer.echo(note)


def _show_counts(lock: freeze.Lock) -> None:
    for name, entry in {**lock["workloads"], "ood": lock["ood"]}.items():
        typer.echo(f"{name}: {entry['eligible']} of {entry['rows']} rows can be used")
        for reason, number in entry["rejected"].items():
            typer.echo(f"  {number} {reason}")


Names = Annotated[
    list[str] | None,
    typer.Argument(help=f"{', '.join(sources.FILES)} or bfcl. By default the first three."),
]
Days = Annotated[
    list[str] | None, typer.Option("--day", help="For bfcl: only this day, such as 2024-12-06.")
]


def _chosen(names: list[str] | None, days: list[str] | None) -> list[tuple[str, str]]:
    """Each collection to work on, the answers to tool requests once for each day."""
    known = [*sources.FILES, "bfcl"]
    pinned = sources.archive().trees
    if wrong := [name for name in names or [] if name not in known]:
        raise typer.BadParameter(f"{wrong[0]} is none of {', '.join(known)}")
    if wrong := [day for day in days or [] if day not in pinned]:
        raise typer.BadParameter(f"{wrong[0]} is none of {', '.join(pinned)}")
    return [
        (name, day)
        for name in names or sources.SMALL
        for day in ((days or pinned) if name == "bfcl" else [""])
    ]


def _fetch(name: str, day: str) -> int:
    """Download one collection, or one day of the answers to tool requests. Tells how many files."""
    if name == "bfcl":
        return len(sources.fetch_day(sources.archive(), day, sources.CACHE / "bfcl.git"))
    with httpx.Client(timeout=60) as client:
        return len(sources.fetch_files(sources.files(name), sources.CACHE, client))


@runs.command("fetch")
def runs_fetch(names: Names = None, day: Days = None) -> None:
    """Download recorded runs at the pinned revisions and check them. A stopped download goes on.

    Without a name only the small files come, 9 MB. rebench is 0.7 GB. bfcl is up to 5 GB a day once
    unpacked, and 45 GB in all.
    """
    for name, one_day in _chosen(names, day):
        title = f"{name} {one_day}".strip()
        try:
            typer.echo(f"ok {title}: {_fetch(name, one_day)} files")
        except (sources.Busy, fetch.SourceChanged) as error:
            typer.echo(str(error), err=True)
            raise typer.Exit(1) from None
        except (httpx.HTTPError, sources.ArchiveError, OSError) as error:
            typer.echo(f"{title}: {str(error) or type(error).__name__}", err=True)
            typer.echo(TRY_AGAIN, err=True)
            raise typer.Exit(1) from None


@runs.command("count")
def runs_count(names: Names = None, day: Days = None) -> None:
    """Count what has been downloaded and write it to runs.lock.json, or compare it with that.

    Shows rows, gaps and how the tasks are split. It never shows how a model did on a task.
    """
    for name, one_day in _chosen(names, day):
        try:
            counts = count.count(name, sources.CACHE, one_day)
            state = count.record(f"bfcl/{one_day}" if one_day else name, counts, sources.LOCK)
        except (count.CountChanged, fetch.SourceChanged, FileNotFoundError) as error:
            typer.echo(str(error), err=True)
            raise typer.Exit(1) from None
        for line in count.summary(f"{name} {one_day}".strip(), counts):
            typer.echo(line)
        typer.echo(f"{name} {one_day}".strip() + f": {state}")
