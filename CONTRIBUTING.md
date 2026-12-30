# Contributing

Thanks for helping out. For anything bigger than a small fix, please open an issue first so we can agree on the approach.

## Setup

Node 20+ (CI uses 22), pnpm 9, Python 3.11 and Docker.

```sh
pnpm install
docker compose up -d
```

## Before you open a pull request

```sh
pnpm typecheck && pnpm lint && pnpm test && pnpm build
```

For `services/inference`:

```sh
pip install -e ".[dev,eval]"
ruff check app tests scripts eval
pytest -m "not model" -q
```

Check the upstream terms of any new model, dataset or detection dependency and record it in [LICENSES.md](LICENSES.md).

## Pull requests

- Keep each pull request to one change.
- Add or update tests when behaviour changes.
- Say what you changed, why, and how you checked it.

Contributions are accepted under the project's [license](LICENSE).
