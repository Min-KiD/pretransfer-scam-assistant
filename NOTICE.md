# Third-party notices

Licences below were read on 1 Dec 2026 from each project's own metadata: the Hugging Face model card's licence field,
the package metadata of the installed version (Python packages), PyPI, or the project's licence file on GitHub. The
project's own code carries no licence file yet.

## Models

| Model | Where it is used | Licence | Read from |
|---|---|---|---|
| `Qwen/Qwen3-4B-Instruct-2507` | Base of the product's fine-tuned chat model (LoRA adapter trained by the team); E12, E13 | Apache-2.0 | Hugging Face model card |
| PP-OCRv6 medium (`PP-OCRv6_medium_det`, `PP-OCRv6_medium_rec`) | The product's OCR cross-check (`e1/ocr_service.py`); E1, E1b, E14 | Apache-2.0 | Hugging Face model cards (PaddlePaddle) |
| `vinai/phobert-base-v2` | E6 classifier C2 only; not in the product | AGPL-3.0 | Hugging Face model card |

Other open models were tried in experiments only and are not shipped (list in the README declarations). Closed models
(Gemini, Claude, OpenAI) and Jev are called through their providers' APIs under each provider's terms; no weights are
shipped.

## Fonts

| Font | Files | Licence |
|---|---|---|
| MoMo Trust Sans | `web/fonts/MomoTrustSans-{Regular,Medium,Bold}.ttf` | SIL Open Font License 1.1 (font name table; GitHub `typeassociates/MomoTrustSans`) |
| MoMo Trust Display | `web/fonts/MomoTrustDisplay-Regular.ttf` | SIL Open Font License 1.1 (font name table) |

The licence text and both copyright lines are in `web/fonts/OFL.txt`.

## Serving and deployment

| Software | Version | Licence | Read from |
|---|---|---|---|
| vLLM | 0.34.0 | Apache-2.0 | PyPI |
| PaddleOCR | 3.7.0 | Apache-2.0 | PyPI |
| PaddleX | 3.7.2 | Apache-2.0 | PyPI |
| PaddlePaddle | 3.3.1 | Apache-2.0 | PyPI; E1 only (CPU OCR). The deployed OCR service runs PaddleOCR's transformers engine on torch 2.11.0 (`requirements-ocr.txt`) and has no PaddlePaddle |
| Caddy | image `caddy:2.10` | Apache-2.0 | GitHub `caddyserver/caddy` |

## Python packages of the app (`requirements.lock`)

Read from the installed package metadata (License-Expression, License or classifier).

| Package | Version | Licence |
|---|---|---|
| fastapi | 0.123.10 | MIT |
| starlette | 0.50.0 | BSD-3-Clause |
| uvicorn | 0.38.0 | BSD-3-Clause |
| python-multipart | 0.0.34 | Apache-2.0 |
| pydantic | 2.14.4 | MIT |
| pydantic-core | 2.50.5 | MIT |
| PyYAML | 6.0.4 | MIT |
| google-genai | 3.6.1 | Apache-2.0 |
| google-auth | 2.63.1 | Apache-2.0 |
| anthropic | 2.14.0 | Apache-2.0 |
| openai | 3.60.0 | Apache-2.0 |
| langchain-core | 1.8.5 | MIT |
| langchain-google-genai | 4.5.3 | MIT |
| langchain-openai | 1.8.5 | MIT |
| langchain-anthropic | 1.7.13 | MIT |
| langchain-protocol | 0.0.22 | MIT |
| langsmith | 0.16.3 | MIT |
| networkx | 3.7 | BSD-3-Clause |
| numpy | 2.5.5 | BSD-3-Clause AND 0BSD AND MIT AND Zlib AND CC0-1.0 |
| scipy | 1.18.1 | BSD (classifier) |
| httpx | 0.28.1 | BSD-3-Clause |
| httpcore | 1.0.9 | BSD-3-Clause |
| httpx2, httpcore2 | 2.16.2 | BSD-3-Clause |
| pytest | 9.2.0 | MIT |
| tiktoken | 0.14.0 | MIT |
| tenacity | 9.1.4 | Apache-2.0 |
| requests | 2.34.2 | Apache-2.0 |
| requests-toolbelt | 1.0.0 | Apache-2.0 |
| urllib3 | 2.8.0 | MIT |
| certifi | 2026.11.20 | MPL-2.0 |
| orjson | 3.13.0 | MPL-2.0 AND (Apache-2.0 OR MIT) |
| cryptography | 50.0.2 | Apache-2.0 OR BSD-3-Clause |
| regex | 2026.11.25 | Apache-2.0 AND CNRI-Python |
| typing-extensions | 4.16.0 | PSF-2.0 |
| anyio, annotated-doc, annotated-types, charset-normalizer, docstring-parser, filetype, h11, iniconfig, jiter, pluggy, truststore, typing-inspection | see `requirements.lock` | MIT |
| cffi | 2.1.1 | MIT-0 |
| click, idna, jsonpatch, jsonpointer, pycparser, uuid-utils, websockets, zstandard | see `requirements.lock` | BSD-3-Clause |
| pyasn1, pygments, xxhash | see `requirements.lock` | BSD-2-Clause |
| pyasn1-modules | 0.4.2 | BSD (classifier) |
| distro | 1.9.0 | Apache-2.0 |
| opentelemetry-api | 1.45.2 | Apache-2.0 |
| packaging | 26.4 | Apache-2.0 OR BSD-2-Clause |
| sniffio | 1.3.1 | MIT OR Apache-2.0 |

The experiment-only environments (`requirements-eval.txt`, `requirements-ocr.txt`) were not audited package by
package beyond the rows above.

## Data

- Scenarios (`scenarios/`): the 15 scam scenarios were written by the team from public police and news warnings and
  list their sources; the 10 ordinary scenarios are the team's own (`do_tin_cay: tu_viet`).
- The 56 real scam screenshots and 89 real case reports were published by police, government and news sites. They
  were used only to score models and are not included in this archive; each item's source page is listed in
  [`docs/data-sources.md`](docs/data-sources.md).
