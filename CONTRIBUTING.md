# Contributing

Thanks for taking a look. The most useful contributions here tend to come from
people who actually run RAG on Vietnamese text: a chunking strategy that works
better on your documents, a metric that measures something the current ones
miss, or an embedding model worth comparing against.

Small fixes — typos, an obvious bug, a missing test — need no discussion. Just
open a pull request. For anything larger, open an issue first so we do not both
build the same thing differently.

## Getting set up

Python **3.10 or newer**.

```bash
git clone https://github.com/XuHo-IT/RAG-EVAL-VN.git
cd RAG-EVAL-VN
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python app.py            # http://127.0.0.1:7860
```

**The first run downloads 6–7 GB of model weights** (bge-m3, multilingual-e5,
bge-reranker-v2-m3, Qwen2.5-1.5B-Instruct) and a full comparison on CPU takes
around 40 seconds per configuration. `data/precomputed_demo.json` exists so the
hosted demo can answer instantly without paying that cost.

## Working on the pure logic without the models

Chunking and metrics can be developed and tested without installing torch at
all. `tests/conftest.py` stubs `models` and `rag.embedding` before the real
modules import them, so the test suite needs only two packages:

```bash
pip install pytest numpy ruff
pytest          # 18 tests, well under a second
ruff check .
```

This is also what CI runs — it deliberately does **not** install
`requirements.txt`, because pulling ~2 GB of wheels to check a chunk-splitting
function is not a good trade.

If your change touches code that genuinely needs a model, say so in the pull
request and describe how you verified it locally; CI cannot exercise that path.

## Before opening a pull request

```bash
ruff check . && pytest
```

Both must be clean. CI runs the same two commands on Python 3.10 and 3.12, plus
a `compileall` pass over the modules the tests cannot import.

## Conventions

- **Configurations are data, not code.** A new setup to compare belongs in
  `config.py` as another `RagConfig`, not as a branch inside the pipeline.
- **Metrics are approximate and the README says so.** If you add one, keep that
  honesty — state what it does and does not measure.
- Comments explain *why*. The code already says what.
- Vietnamese text handling has a regex fallback whenever `underthesea` is
  unavailable. Keep that path working; not every environment can install it.

## Adding a comparison configuration

Add a `RagConfig` entry in `config.py` — id, label, chunking strategy, embedding
model, rerank on/off, top-k. Nothing else needs to change: the pipeline reads
the list, and the UI renders whatever is in it.

Prefer open models with no API key. That constraint is the point of the project:
anyone can reproduce the numbers without an account.

## Repository settings live in this repo too

The About box and the `main` branch protection are GitHub *settings*, not files,
so nothing in git normally records what they are supposed to be — and a reset,
a transfer or a fork loses them silently. Two standard-library scripts keep them
here instead:

```bash
python .github/apply_about.py              # dry run: current vs intended
python .github/apply_about.py --apply
python .github/apply_protection.py --apply
```

Both need the GitHub CLI authenticated with the `repo` scope and are only
useful to a maintainer. If you rename a job in `ci.yml`, update the `contexts`
list in `apply_protection.py` in the same pull request — a renamed job silently
stops being a required check.

## Reporting a security problem

Do not open a public issue — see [SECURITY.md](SECURITY.md).

## License

By contributing, you agree that your work is released under the project's
[MIT license](LICENSE).
