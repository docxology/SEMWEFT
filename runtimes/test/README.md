# Run the test suite with pytest 9

From the repository root, use Python 3.12 and uv.

```sh
uv run --locked --python 3.12 --with-requirements runtimes/test/requirements.txt python -m pytest -q -W error
```

uv uses the locked research environment for the application dependencies and adds pytest and its pinned dependencies in a temporary environment for this command. Shared dependency versions match the research lock.

Run scientific verification and replay from their documented environments with no test requirements overlay. The published research and training locks retain the dependency versions recorded with the evidence.

[Verification commands](../../docs/README.md#verify-or-reproduce) · [Replay environments](../../docs/EXPERIMENTS.md#provision-the-two-environments)
