# Contributing to tapedeck

Thanks for helping make agent runs reproducible! ⏺ ▶ ⏩

## Development setup

tapedeck has **zero runtime dependencies** and runs on Python 3.10+.
Everything, including the tests, uses only the standard library.

```bash
git clone https://github.com/EAnge1o/tapedeck
cd tapedeck

python -m unittest discover -s tests -v      # unit tests (stdlib unittest)

python examples/demo_agent.py --mode record --scenario stable
python examples/demo_agent.py --mode record --scenario drift
python examples/demo_agent.py --mode replay
python -m tapedeck diff demo-stable demo-drift   # exits 1: drift detected
```

No virtualenv is required to run the tests. Optional integrations
(`openai`, `anthropic`, `pytest`) are extras: `pip install -e ".[pytest]"`.

## Project layout

```
tapedeck/
  session.py        RecordingTape / ReplayingTape — the REC / PLAY cores
  store.py          trace.jsonl + meta.json persistence, versioned reads
  diff.py           step-level diff between two traces
  costs.py          pure-function cost table (usage × prices)
  redact.py         opt-in Redactor (email / API key / phone / ID / bank card)
  adapters.py       OpenAI / Anthropic call adapters
  pytest_plugin.py  pytest fixtures and assertions
  cli.py            `tapedeck ls | report | diff`
  __main__.py       `python -m tapedeck`
```

## Ground rules

- **Zero runtime dependencies.** Standard library only (tests use `unittest`).
  PRs that add a runtime dependency won't be merged — put optional integrations
  behind an extra in `pyproject.toml`.
- **Every bug fix needs a test that fails before the fix.**
- **The recorder must never break the run.** Exceptions on the recording path
  degrade to warnings / repr strings; see `DESIGN.md` §4.
- **Replay is strict by default.** Missing steps, extra steps and input drift
  all raise `ReplayDrift`. Don't add silent fallbacks.
- **Tests must pass on Linux, Windows and macOS** with Python 3.10 and 3.13.
- **Conventional Commits** (`fix:`, `feat:`, `docs:` …). The release workflow
  builds the changelog from them.

## Pull requests

- Keep a PR to one change. Link the issue it fixes (`Fixes #123`).
- Run the unit tests and the demo end-to-end before opening a PR.
- Match the surrounding style; the codebase is formatted to 79 columns.

## Reporting bugs

Use the issue templates. A good bug report includes the tapedeck version
(`tapedeck --version`), your OS / Python, and — if possible — the two commands
that reproduce it (record + replay or diff).
