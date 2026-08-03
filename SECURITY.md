# Security Policy

## Reporting a vulnerability

**Please do not open a public issue for a security problem.**

Report it privately through
[GitHub Security Advisories](https://github.com/XuHo-IT/RAG-EVAL-VN/security/advisories/new),
or email **ngotranxuanhoa09062004@gmail.com** with `[SECURITY]` at the start of
the subject.

Include the affected commit, the file involved, steps to reproduce, and the
impact as you see it. This is a side-project, so there is no guaranteed response
time, but you will get a reply as soon as I can manage.

## What this project does and does not touch

**No API keys, no accounts, no network calls to third-party services.** The
whole point of the project is that every model is open and runs locally; there
is no `.env` file and nothing to leak. If you find code that sends a document
anywhere, that is a bug worth reporting.

**Documents you upload stay on the machine running the app.** They are read into
memory, chunked, embedded and discarded when the process ends. Nothing is
written to disk except the model cache. On the public Hugging Face Space,
"the machine running the app" is that Space — do not upload confidential
documents to a demo you do not control.

**Model weights come from Hugging Face at first run.** They are executed as
code by `transformers`. Pin versions and verify sources if you deploy this
somewhere that matters; a compromised model repository is a supply-chain risk
that this project cannot mitigate on your behalf.

**Uploaded files are parsed by `pypdf`.** A malicious PDF is a plausible attack
surface against that library rather than against this code. Keep dependencies
current — Dependabot is configured for exactly this reason.

## Scope

This is software you run yourself. There is no service operated by this project
and no data is collected by it. Securing your deployment is your responsibility.
