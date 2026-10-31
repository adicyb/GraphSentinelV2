# Contributing to GraphSentinel

Thank you for contributing to GraphSentinel. To maintain research integrity, code quality, and reproducibility, all contributions must adhere to the following standards:

## Branch and Commit Conventions
- Work in dedicated feature branches (e.g., `feat/ingestion-auth`, `fix/graph-builder`).
- Keep commits small, atomic, and focused: strictly **one task or logical change per commit**.
- Commit messages must follow conventional formatting (`feat:`, `fix:`, `docs:`, `test:`, `refactor:`).
- Never make blind commits directly to the main branch.

## Testing Requirements
- Every new module, parser, algorithm, or utility **must include corresponding unit tests** under `tests/`.
- Pull requests that add functionality without tests will not be accepted.
- Verify test suites locally prior to opening review.

## Reproducibility and Experimental Results
- All benchmark metrics, evaluation scores, and experimental results **must come exclusively from logged, reproducible pipeline runs**.
- Arbitrary, unverified, or anecdotal performance numbers are strictly prohibited.
- Pipeline runs must log configuration files, random seeds, hardware specifications, and output artifacts to `artifacts/` and `logs/`.

## Repository Hygiene
All contributors must strictly observe repository hygiene rules:
- **No Personal Identifiers**: Never commit personal identifiers (real names, personal emails, OS usernames, hostnames, or home paths) in code, documentation, or commit metadata. Use `<project-root>` for paths.
- **Local Workspace Isolation**: Exploratory reports, papers, literature, benchmark run outputs, and scratch notes must live exclusively in the git-ignored `local/` folder (`local/reports/`, `local/paper/`, etc.). Never commit generated reports to tracked directories.
- **Explicit Staging**: Never run `git add -A` or `git add .`. Stage explicit file paths only.

