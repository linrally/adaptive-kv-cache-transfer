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

## Experiment dataset preparation

Prepare and share the CoQA splits through the `coqa-shared-data` Modal Volume. Run from the repository root:

```bash
uv run modal run dataset_preparation/prepare_coqa_splits.py --smoke
uv run modal run dataset_preparation/prepare_coqa_splits.py
```
