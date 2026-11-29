Install uv (once)
```
curl -LsSf https://astral.sh/uv/install.sh | sh
```

Install deps
```
uv sync
```

Launch on T4 GPU using Modal
```
uv run modal setup
```

```
uv run modal run modal_server.py
```
