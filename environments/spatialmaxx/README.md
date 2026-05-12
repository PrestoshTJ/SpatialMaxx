# SpatialMaxx

SpatialMaxx is a procedural visual graph reasoning environment for RLVR. Each rollout presents a directed graph image and asks a single exact-answer question about the graph.

The current task families are:

- `forward`: identify the target of a directed edge from a queried node
- `backward`: identify which node points to a queried node
- `exists`: answer whether a directed edge exists between two nodes

## Environment

The package exposes:

```python
from spatialmaxx import load_environment
```

`load_environment()` returns a `verifiers.SingleTurnEnv` with exact-match reward.

## Arguments

- `num_train`: number of procedural train instances to generate, default `512`
- `num_eval`: number of procedural eval instances to generate, default `128`
- `num_nodes`: number of graph nodes, default `20`
- `seed`: train generation seed, default `42`
- `eval_seed`: eval generation seed, default `seed + 1000000`
- `image_dpi`: rendered graph image DPI, default `100`
- `system_prompt`: system prompt prepended to each rollout
- `question_distribution`: task mix, default `{"forward": 0.5, "backward": 0.3, "exists": 0.2}`

## Example RL Config

```toml
model = "Qwen/Qwen3-30B-A3B-Instruct-2507"
max_steps = 100
batch_size = 128
rollouts_per_example = 8

[sampling]
max_tokens = 16

[[env]]
id = "your-user/spatialmaxx"
args = { num_train = 20000, num_eval = 1000, num_nodes = 20, seed = 42 }
```

## Local Use

From this directory:

```bash
uv pip install -e .
uv run python -c "import spatialmaxx; env = spatialmaxx.load_environment(num_train=2, num_eval=2); print(type(env).__name__)"
```

To publish after testing:

```bash
prime env push
```
