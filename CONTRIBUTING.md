# Contributing

Thanks for taking a look. The project is in early development, so please open an issue before starting larger changes.

## Setup

```bash
nvm use            # Node 24
npm install
npm run dev
```

Before opening a PR, make sure these pass:

```bash
npm run typecheck && npm run lint && npm test && npm run build
```

## Branches

`main` is always releasable and protected. Work on short-lived branches:

| Prefix | For |
|---|---|
| `feat/` | new functionality, e.g. `feat/m1-engine` |
| `fix/` | bug fixes |
| `docs/` | documentation only |
| `refactor/`, `perf/`, `test/`, `chore/`, `ci/` | as the name says |

## Commits

We use [Conventional Commits](https://www.conventionalcommits.org/en/v1.0.0/).

```
<type>(<scope>): <summary>

<body: what and why, wrapped at 72 characters>

<footer: e.g. "Refs #12", "BREAKING CHANGE: ...">
```

- **Types:** `feat`, `fix`, `docs`, `style`, `refactor`, `perf`, `test`, `build`, `ci`, `chore`, `revert`
- **Scopes:** `engine`, `features`, `worker`, `data`, `viz`, `practice`, `collect`, `train`, `explain`, `ui`, `scripts`, `deps`
- Summary: imperative mood, lower case, no full stop, at most 72 characters (`feat(engine): add adam optimizer`).
- **One logical change per commit.** Code and its tests go in the same commit. The build and the tests pass at every commit.
- No generated-by or co-author trailers for tools.

## Pull requests

- Keep PRs small and focused, ideally one milestone task each.
- Fill in the PR template and link the issue.
- PRs are merged with **rebase and merge**, so each commit has to stand on its own. Clean up history
  (`git rebase -i`) before asking for review.
- CI must be green.

## Data

Never commit datasets, images of people, or anything whose licence is unclear. See [docs/DATA.md](docs/DATA.md).
