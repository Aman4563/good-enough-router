"""Command line entry point."""

from typing import Annotated

import typer

from goodenough import __version__
from goodenough.data import fetch, freeze
from goodenough.data.reference import Log, check

app = typer.Typer(add_completion=False)
data = typer.Typer(no_args_is_help=True, help="Download the sources and fix the prompts.")
app.add_typer(data, name="data")

UNFINISHED = 75
"""Exit code for work that stopped at its time limit. Running the command again goes on."""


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
        for reason, count in entry["rejected"].items():
            typer.echo(f"  {count} {reason}")
