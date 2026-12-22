"""Checks on text that anyone can read in the repository."""

import re
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
SUFFIXES = {".md", ".py", ".ts", ".mjs", ".html", ".css", ".yml"}
# Recorded third-party and model text, which we don't edit.
RECORDED = (ROOT / "web/public/data", ROOT / "tests/fixtures/golden")
# Spaces are matched as \s+ so that a phrase wrapped over two lines is still found.
OVERCLAIM = re.compile(
    r"\b(state[-\s]+of[-\s]+the[-\s]+art|world'?s\s+(first|best)"
    r"|(first|best|only)\s+(open[-\s]+source\s+)?(LLM\s+)?router|guaranteed?)\b",
    re.IGNORECASE,
)
INTERNAL_REFERENCE = re.compile(r"\b(milestone|ruling)\b|\btask\s+\d+\b", re.IGNORECASE)
# Digits may follow a name, as in "Qwen3.5" or "gemma4:e4b". Letters may not.
BRAND = re.compile(
    r"(?<![a-z])(GPT|ChatGPT|OpenAI|Claude|Anthropic|Gemini|Gemma|Grok|xAI|Llama|Mistral|Qwen"
    r"|DeepSeek)(?![a-z])",
    re.IGNORECASE,
)


def public_files() -> list[Path]:
    """Tracked files, plus new ones that aren't ignored, so a mistake shows before the commit."""
    listed = subprocess.run(
        ["git", "ls-files", "-z", "--cached", "--others", "--exclude-standard"],
        cwd=ROOT,
        capture_output=True,
        check=True,
        timeout=60,
    ).stdout.decode()
    paths = [ROOT / name for name in listed.split("\0") if name]
    return [
        path
        for path in paths
        if path.suffix in SUFFIXES
        and path != Path(__file__).resolve()
        and not any(path.is_relative_to(folder) for folder in RECORDED)
        and path.is_file()
    ]


def matches(pattern: re.Pattern[str]) -> list[str]:
    found = []
    for path in public_files():
        text = path.read_text(encoding="utf-8")
        for match in pattern.finditer(text):
            line = text.count("\n", 0, match.start()) + 1
            found.append(f"{path.relative_to(ROOT)}:{line}: {match.group()!r}")
    return found


def headline(readme: str) -> str:
    """The H1 to H3 headings and the first paragraph."""
    text = re.sub(r"^```.*?^```$", "", readme, flags=re.MULTILINE | re.DOTALL)
    headings = re.findall(r"^#{1,3} .*$", text, flags=re.MULTILINE)
    assert headings and headings[0].startswith("# ")
    body = re.sub(r"^#{1,6} .*$", "", text, flags=re.MULTILINE)
    return "\n".join([*headings, re.split(r"\n\s*\n", body.strip())[0]])


def test_files_are_found() -> None:
    files = public_files()
    assert ROOT / "README.md" in files
    assert ROOT / ".github/workflows/ci.yml" in files
    assert Path(__file__).resolve() not in files


def test_headline_has_no_brand() -> None:
    assert BRAND.findall(headline((ROOT / "README.md").read_text(encoding="utf-8"))) == []


def test_no_overclaims() -> None:
    assert matches(OVERCLAIM) == []


def test_no_internal_references() -> None:
    assert matches(INTERNAL_REFERENCE) == []


def test_headline_is_headings_and_first_paragraph() -> None:
    readme = "# One\n\nFirst\nparagraph.\n\nSecond.\n\n## Two\n\n### Three\n\n#### Four\n"
    assert headline(readme) == "# One\n## Two\n### Three\nFirst\nparagraph."


@pytest.mark.parametrize("text", ["Qwen3.5 wins", "a GPT-5 router", "gemma4:e4b", "by xAI"])
def test_brand_pattern(text: str) -> None:
    assert BRAND.search(text)


@pytest.mark.parametrize("text", ["Maxair", "llamas", "the claudette"])
def test_brand_pattern_ignores_other_words(text: str) -> None:
    assert not BRAND.search(text)


@pytest.mark.parametrize(
    "text",
    [
        "State-of-the-art",
        "state of the\nart",
        "the world's best",
        "the first open-source LLM router",
        "best router",
        "Guaranteed",
    ],
)
def test_overclaim_pattern(text: str) -> None:
    assert OVERCLAIM.search(text)


@pytest.mark.parametrize("text", ["Task 3 adds it", "see the ruling", "Milestone two"])
def test_internal_reference_pattern(text: str) -> None:
    assert INTERNAL_REFERENCE.search(text)


@pytest.mark.parametrize("text", ["each task has tests", "1,140 tasks", "scheduling"])
def test_internal_reference_pattern_ignores_plain_words(text: str) -> None:
    assert not INTERNAL_REFERENCE.search(text)
