"""The configurations being compared, and the prompts they send.

A label reads as model, thinking, prompt style. Prompt styles: P0 is plain, P1 asks for concise
output, P2 shows two short examples first. The examples are original text about invented places,
people and companies, so they give away nothing about a benchmark.
"""

from goodenough.model import Config, Item, PromptStyle, Workload

ANSWER_TOKENS = 1024
THINKING_TOKENS = 2048


def _config(level: str, model: str, prompt: PromptStyle, *, think: bool = False) -> Config:
    return Config(
        label=f"{level}·{'think' if think else 'off'}·{prompt}",
        model=model,
        think=think,
        prompt=prompt,
        num_predict=THINKING_TOKENS if think else ANSWER_TOKENS,
    )


CONFIGS: tuple[Config, ...] = (
    _config("L1", "qwen3.5:4b", "P0"),
    _config("L1", "qwen3.5:4b", "P1"),
    _config("L1", "qwen3.5:4b", "P0", think=True),
    _config("L2", "qwen3.5:9b", "P0"),
    _config("L2", "qwen3.5:9b", "P2"),
    _config("L2", "qwen3.5:9b", "P0", think=True),
    _config("L3", "gemma4:e4b", "P0"),
)

INCUMBENT = "L2·think·P0"
"""What the others are compared with: the largest model here, with thinking on."""

FORMAT: dict[Workload, str] = {
    "qa": (
        "Answer the question using only the passages above. "
        "End with one line in the form `Answer: <answer>`, with nothing but the answer in it."
    ),
    "code": "Reply with the complete solution in one Python code block.",
    "extract": (
        'Reply with one JSON object and nothing else, in the form {"spans": ["..."]}. '
        "Copy each span from the contract text word for word. "
        'If the text has no such clause, reply {"spans": []}.'
    ),
}

CONCISE: dict[Workload, str] = {
    "qa": "Be brief: write only that line, with no explanation.",
    "code": "Be brief: write only the code block, with no explanation and no comments.",
    "extract": "Be brief: write only the JSON object, with no explanation and no repeated spans.",
}

EXAMPLES: dict[Workload, tuple[tuple[str, str], tuple[str, str]]] = {
    "qa": (
        (
            "Port Velmar\nPort Velmar is a harbour town on the island of Ostrel.\n\n"
            "Ostrel\nOstrel is an island whose largest lake is Lake Merrin.\n\n"
            "Question: What is the largest lake on the island where Port Velmar lies?",
            "Port Velmar is on Ostrel, and Ostrel's largest lake is Lake Merrin.\n"
            "Answer: Lake Merrin",
        ),
        (
            "Ida Tolquist\nIda Tolquist was a painter born in 1871.\n\n"
            "Bram Hesk\nBram Hesk was a sculptor born in 1880.\n\n"
            "Question: Was Bram Hesk born before Ida Tolquist?",
            "Hesk was born in 1880 and Tolquist in 1871, so he was born later.\nAnswer: no",
        ),
    ),
    "code": (
        (
            "Write a function `count_vowels(text)` that returns how many vowels are in a string, "
            "ignoring case.",
            "```python\n"
            "def count_vowels(text):\n"
            '    return sum(letter in "aeiou" for letter in text.lower())\n'
            "```",
        ),
        (
            "Write a function `running_total(values)` that returns a list with the sum of the "
            "values so far at each position.",
            "```python\n"
            "from itertools import accumulate\n"
            "\n"
            "\n"
            "def running_total(values):\n"
            "    return list(accumulate(values))\n"
            "```",
        ),
    ),
    "extract": (
        (
            "Find the text that says how either party can end the agreement early.\n\n"
            "Contract text:\nHarrow Mills will deliver flour weekly. Either party may end this "
            "Agreement on sixty days' written notice. Invoices are due in thirty days.",
            '{"spans": ["Either party may end this Agreement on sixty days\' written notice."]}',
        ),
        (
            "Find the text that names the insurance each party must hold.\n\n"
            "Contract text:\nPelling Freight will collect goods on Mondays. Delays must be "
            "reported by telephone.",
            '{"spans": []}',
        ),
    ),
}


def render(item: Item, config: Config) -> list[dict[str, str]]:
    """The chat messages for one item. Only the item's workload and body are used."""
    ask = FORMAT[item.workload]
    messages: list[dict[str, str]] = []
    if config.prompt == "P1":
        ask = f"{ask} {CONCISE[item.workload]}"
    elif config.prompt == "P2":
        for question, answer in EXAMPLES[item.workload]:
            messages.append({"role": "user", "content": f"{question}\n\n{ask}"})
            messages.append({"role": "assistant", "content": answer})
    messages.append({"role": "user", "content": f"{item.body}\n\n{ask}"})
    return messages
