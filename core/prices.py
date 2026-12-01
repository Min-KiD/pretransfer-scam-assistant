"""USD per 1M tokens (input, output incl. thinking), by model name without provider prefix or thinking suffix.

Gemini: read 2026-11-20 from aistudio.google.com/docs/latest-model and ai.google.dev/gemini-api/docs/pricing. Intro
prices: 3.8-flash until 2026-12-31 (then 1.50/7.50); 4-carbon 2.00/10.00 until 2026-11-30, 4.00/20.00 from 2026-12-01.
The 4-carbon row keeps the intro price: every 4-carbon run was before 2026-12-01, and the experiment scorers recompute
those runs' USD from this table; the product's chains do not use 4-carbon.
Others: official price pages, the mid-tier model of each vendor (read 2026-11-22); claude-haiku-5-5 for prompts up to
100,000 tokens (read 2026-11-23; longer prompts cost more, ours are far shorter). gpt-6-luna: price-tracker sites,
read 2026-11-29 (all agree; the official page was not checked). Open models on our GPU are not listed
(cost 0). jev-1.14.0 (TypeSafe System One, the staff-queue score of core/jev.py): 0.042 per million input tokens,
output free, as in EXPERIMENTS.md, E16 and E17.
"""
PRICES = {
    "gemini-3.5-flash-lite": (0.30, 2.50),
    "gemini-3.8-flash": (0.75, 3.75),
    "gemini-4-carbon": (2.00, 10.00),
    "gpt-6.2-sol": (2.00, 10.00),
    "gpt-6-luna": (0.10, 0.50),
    "claude-sonnet-5-5": (2.00, 10.00),
    "claude-haiku-5-5": (0.10, 0.50),
    "jev-1.14.0": (0.042, 0.0),
}
