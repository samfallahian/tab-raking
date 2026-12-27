# Contributing to Tab Raking

Bug reports, documentation fixes, and code improvements are welcome.

## Report a bug or suggest a change

Search the [GitHub issues](https://github.com/mfallahian/tab-raking/issues) before opening one. For a bug, include the command you ran, what you expected, what happened, and your Python version. If possible, include a small example with fictional data that reproduces the problem. For a larger change, open an issue to discuss the idea before starting work.

## Open a pull request

1. Fork the repository on GitHub, clone your fork, and create a branch for your change.
2. From the repository root, set up a development environment with Python 3.10 or newer and run the tests.

   ```sh
   python -m venv .venv
   source .venv/bin/activate
   python -m pip install -e '.[dev]'
   python -m pytest
   ```

3. Use [Conventional Commits](#commit-messages) for your commit messages.
4. Push your branch to your fork and open a pull request. Describe what changed, how you checked it, and link to any related issue.

See the [README](README.md) for a quick start using the example data.

## Commit messages

Start each commit message with a type, an optional scope in parentheses, and a colon and space before a short description.

- `feat(cli): add a dry-run option` for a new feature.
- `fix: handle empty CSV files` for a bug fix.
- `docs: clarify how to run tests` for a documentation change.
- `test: cover missing values` for a test change.

Mark breaking changes with `!` before the colon, as in `feat(cli)!: rename the output flag`, or explain the change in a `BREAKING CHANGE:` footer.

See the [Conventional Commits specification](https://www.conventionalcommits.org/en/v1.0.0/) for the full rules.
