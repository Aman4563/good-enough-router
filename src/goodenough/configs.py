"""The configurations being compared, and the prompts they send.

A label reads as model, thinking, prompt style. All styles ask for the same answer format, and each
of the other two differs from P0 in one way:

- P0 is plain. It asks for one sentence of explanation, then the answer.
- P1 is concise. It asks for no explanation.
- P2 is P0 with two examples before it. Their answers do exactly what P0 asks for.

An extraction reply is bare JSON, so it never has an explanation, and P1 can change little there.
The examples are original text about invented places, people and companies, so they give away
nothing about a benchmark.

The model tags are the long ones, because each offers a single build. See docs/DATA_TERMS.md.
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
    _config("L1", "qwen3.5:4b-q4_K_M", "P0"),
    _config("L1", "qwen3.5:4b-q4_K_M", "P1"),
    _config("L1", "qwen3.5:4b-q4_K_M", "P0", think=True),
    _config("L2", "qwen3.5:9b-q4_K_M", "P0"),
    _config("L2", "qwen3.5:9b-q4_K_M", "P2"),
    _config("L2", "qwen3.5:9b-q4_K_M", "P0", think=True),
    _config("L3", "gemma4:e4b-it-q4_K_M", "P0"),
)

INCUMBENT = "L2·think·P0"
"""What the others are compared with: the largest model here, with thinking on."""

EXPLAIN: dict[Workload, str] = {
    "qa": "First explain your answer in one sentence.",
    "code": "First explain your approach in one sentence.",
    "extract": "",
}

CONCISE = "Be concise: give no explanation."

FORMAT: dict[Workload, str] = {
    "qa": (
        'Use only the passages above. The last line of your reply must start with "Answer:" and '
        "then give only the shortest phrase that answers the question. For a yes or no question, "
        "that is just yes or no."
    ),
    "code": "Give the complete solution in one Python code block.",
    "extract": (
        'Reply with one JSON object and nothing else. Its only key is "spans", and the value is a '
        "list of strings. Copy each string from the contract text word for word. If nothing in "
        'the text matches, reply {"spans": []}.'
    ),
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
            "Write a function count_vowels(text) that returns how many vowels are in a string, "
            "ignoring case.",
            "Lowercase the text, then count the letters that are vowels.\n\n"
            "```python\n"
            "def count_vowels(text):\n"
            '    return sum(letter in "aeiou" for letter in text.lower())\n'
            "```",
        ),
        (
            "Write a function running_total(values) that returns a list with the sum of the "
            "values so far at each position.",
            "The standard library's accumulate gives the running sums.\n\n"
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
            "Find the text that says how often goods are delivered.\n\n"
            "Contract text:\nHarrow Mills will mill the flour at its own site. Harrow Mills will "
            "deliver flour every Tuesday. Sacks must be kept dry.",
            '{"spans": ["Harrow Mills will deliver flour every Tuesday."]}',
        ),
        (
            "Find the text that says which language notices are written in.\n\n"
            "Contract text:\nPelling Freight will collect goods on Mondays. Delays must be "
            "reported by telephone.",
            '{"spans": []}',
        ),
    ),
}


def render(item: Item, config: Config) -> list[dict[str, str]]:
    """The chat messages for one item. Only the item's workload and body are used."""
    lead = CONCISE if config.prompt == "P1" else EXPLAIN[item.workload]
    ask = f"{lead} {FORMAT[item.workload]}".strip()
    messages: list[dict[str, str]] = []
    if config.prompt == "P2":
        for question, answer in EXAMPLES[item.workload]:
            messages.append({"role": "user", "content": f"{question}\n\n{ask}"})
            messages.append({"role": "assistant", "content": answer})
    messages.append({"role": "user", "content": f"{item.body}\n\n{ask}"})
    return messages
