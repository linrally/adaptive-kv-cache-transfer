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

Need to create a `.env` file with a fine-grained PAT with repo permissions to read and write. 
![Figure 1](assets/fig1.png)

```
uv run modal run modal_server.py
```

## Running TPU
<https://ece661-26fa-tpu.github.io/#/docs>
