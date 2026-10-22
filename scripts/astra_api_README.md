# Astra API connection test

This probe imports only Python standard-library modules. It does not import
Isaac, MuJoCo, Torch, or any robot controller and never executes motion.
No additional packages are required.

Create `configs/astra_api.local.json` inside REGRIND with an `api_key` string,
using `configs/astra_api.example.json` as the format reference. Alternatively,
provide `OPENAI_API_KEY` in the process environment. Do not put credentials in
chat, command arguments, or the example file. The local JSON is git-ignored.

Run from the REGRIND workspace using its Python:

```bash
PYTHONDONTWRITEBYTECODE=1 .venv/bin/python scripts/astra_api_probe.py --self-test
PYTHONDONTWRITEBYTECODE=1 .venv/bin/python scripts/astra_api_probe.py
PYTHONDONTWRITEBYTECODE=1 .venv/bin/python scripts/astra_api_probe.py --send
```

The first command checks request serialization without credentials or network.
The second checks configuration without revealing the key or using the network.
The third sends one small, billable Responses API request to `gpt-6-astra`, with
low reasoning, a 1024-token output ceiling, a 60-second socket timeout, no storage,
and no automatic retry. It sends only a connectivity prompt; it does not upload
project files, pictures, trajectories, or videos. This does not yet implement
motion correction or simulation retries.

Official references:
- https://developers.openai.com/api/docs/models/gpt-6-astra
- https://developers.openai.com/api/reference/resources/responses/methods/create
