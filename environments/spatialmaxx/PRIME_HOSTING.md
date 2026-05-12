# Hosting SpatialMaxx on Prime Intellect

This guide covers publishing SpatialMaxx to Prime Intellect's Environments Hub.

## Prerequisites

1. Install and configure the Prime CLI.
2. Set a username on your Prime Intellect profile.
3. Authenticate locally:

```bash
prime login
```

Prime's upload command should be run from the environment package directory:

```bash
cd /Users/tjprestosh/Documents/AI-2027-tracker/benchmaxx/SpatialMaxx/environments/spatialmaxx
```

## Local Test

Install the environment locally:

```bash
uv pip install -e .
```

Run a smoke evaluation:

```bash
uv run vf-eval spatialmaxx
```

If your system default Python is 3.14, use a Python 3.10-3.13 environment. SpatialMaxx declares `requires-python = ">=3.10,<3.14"` because the current `verifiers` dependency does not install on Python 3.14.

## Publish

Publish publicly under your Prime username:

```bash
prime env push
```

Publish privately:

```bash
prime env push --visibility=PRIVATE
```

Publish under a team account:

```bash
prime env push --team <team-username>
```

After upload, the environment can be installed with:

```bash
prime env install <owner>/spatialmaxx
```

## Updating

For manual versioning:

1. Update `version` in `pyproject.toml`.
2. Push the new version:

```bash
prime env push
```

For automatic version bumps:

```bash
prime env push --auto-bump
```

## Example RL Config

```toml
model = "Qwen/Qwen3-30B-A3B-Instruct-2507"
max_steps = 100
batch_size = 128
rollouts_per_example = 8

[sampling]
max_tokens = 16

[[env]]
id = "<owner>/spatialmaxx"
args = {
  num_train = 20000,
  num_eval = 1000,
  num_nodes = 20,
  seed = 42
}
```

## References

- Prime Intellect Create & Upload Environment: https://docs.primeintellect.ai/tutorials-environments/create
- Verifiers Environments: https://docs.primeintellect.ai/verifiers/environments
