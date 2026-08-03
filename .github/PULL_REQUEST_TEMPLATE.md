## What this changes

<!-- Short description. For a bug fix, name the root cause, not just the symptom. -->

Related issue: <!-- #123, or "none" -->

## How it was verified

<!-- What did you run? Did you try it in the UI? -->

- [ ] `ruff check .` is clean
- [ ] `pytest` passes
- [ ] If the change needs a model, describe how you tested it — CI cannot

## Checklist

- [ ] New comparison configurations are data in `config.py`, not branches in the pipeline
- [ ] New metrics state plainly what they do and do not measure
- [ ] Vietnamese handling still works when `underthesea` is unavailable
- [ ] No API keys, accounts, or outbound calls introduced
