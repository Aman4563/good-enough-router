"""List prices of the makers on a day, from one public price table at the commit of that day.

The table is LiteLLM's model_prices_and_context_window.json (MIT). A set-up without a price of its own maker isn't compared.
"""

import json
import re

import httpx

TABLES = {
    "2024-12-29": "406b7f43a8ba9312b2831fca4aeddcced54f3009",
    "2025-01-18": "71c41f8f33200e943a35fa554a8bef73fa1910ba",
    "2025-02-27": "ff553fedf81b83c4824b0af982641c5e24028077",
    "2025-03-22": "b0e61152da2267606e55a5cc8c7dbb91a2fdc917",
    "2025-04-25": "21e27b13e6dd030bc4099ec82431705912d8a1fa",
    "2025-06-14": "0908618a1933cc359a6666305147e014acf9ecf9",
    "2025-08-26": "5647757ab3cb95de34d094793492bf0a6b12043a",
    "2025-11-03": "71c61c274f479ba534f512d20f4117e4d7dba92d",
    "2025-12-16": "58e081b6e04254a0f95cc38cec6478fdde208365",
    "2026-05-15": "f9ba70d35712dd0fa835837b9c5a76a677e475f3",
    "2026-07-31": "bf1a8fe40329eb018ef420057766ce95a43baaa3",
}
URL = "https://raw.githubusercontent.com/BerriAI/litellm/{}/model_prices_and_context_window.json"
NAMES = [  # how the results name a set-up, and the table's name for the maker's own offer
    (r"(?:gpt-|o1|o3|o4|claude-|command-).*", "{0}"),
    (r"gemini-.*", "gemini/{0}"),
    (r"(?:mistral-|open-mi).*", "mistral/{0}"),
    (r"grok-.*", "xai/{0}"),
    (r"(nova-(?:lite|micro|pro))-v1\.0", "amazon.{1}-v1:0"),
    (r"nova-2-lite-v1\.0", "amazon.nova-2-lite-v1:0"),
    (r"kimi-.*", "moonshot/{0}"),
    (r"glm-4\.\d.*", "zai/{0}"),
    (r"databricks-dbrx-instruct", "databricks/{0}"),
    (r"qwen3-.*|qwq-32b", "dashscope/{0}"),
    (r"firefunction-(v\d)", "fireworks_ai/accounts/fireworks/models/firefunction-{1}"),
    (r"palmyra-x-004", "writer.palmyra-x4-v1:0"),
    (r"DeepSeek-R1.*|DeepSeek-V3\.2-Exp-thinking", "deepseek/deepseek-reasoner"),
    (r"DeepSeek-V3.*", "deepseek/deepseek-chat"),
]
# where the table was wrong by the maker's own page at that time: dollars per million tokens
MAKER = {
    "gemini-1.5-pro-001": (1.25, 5.0),
    "gemini-1.5-pro-002": (1.25, 5.0),
    "mistral-large-2407": (2.0, 6.0),
    "open-mistral-nemo-2407": (0.15, 0.15),
    "command-r7b-12-2024": (0.0375, 0.15),
}
HIDDEN = ("gemini-2.5", "gemini-3", "gemini-2.0-flash-thinking", "grok-3-mini", "grok-4")
"""Their thinking is billed but not recorded, so the cost is known only in part."""


def plain(name: str) -> str:
    return name.removesuffix("-FC")


def keys(name: str) -> list[str]:
    base = plain(name)
    if base.endswith("-novita"):  # sold by somebody else
        return []
    for pattern, key in NAMES:
        if match := re.fullmatch(pattern, base):
            found = key.format(base, *match.groups())
            return [found, base] if base.startswith("gemini") else [found]
    return []


def tables() -> dict[str, dict]:
    with httpx.Client(timeout=60, follow_redirects=True) as client:
        found = {}
        for day, commit in TABLES.items():
            answer = client.get(URL.format(commit))
            answer.raise_for_status()
            found[day] = json.loads(answer.text)
        return found


def price(day: str, name: str, have: dict[str, dict]) -> tuple[float, float] | None:
    """Dollars per token, in and out, on that day, or in the next table that has the set-up."""
    base = plain(name)
    if base in MAKER:
        return MAKER[base][0] / 1e6, MAKER[base][1] / 1e6
    if base == "claude-3-5-haiku-20241022" and day >= "2024-12-21":
        return 0.8e-6, 4e-6
    for later in sorted(have):
        if later < day:
            continue
        for key in keys(name):
            entry = have[later].get(key)
            if entry:
                costs = entry.get("input_cost_per_token"), entry.get("output_cost_per_token")
                return costs if costs[0] and costs[1] else None
    return None
