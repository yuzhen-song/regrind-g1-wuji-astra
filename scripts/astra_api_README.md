# Motion-supervisor API connection test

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
The third sends one small, billable Responses API request to `gpt-6.1-sol`, with
low reasoning, a 1024-token output ceiling, a 60-second socket timeout, no storage,
and no automatic retry. It sends only a connectivity prompt; it does not upload
project files, pictures, trajectories, or videos. Select the previous model with
`--model gpt-6-astra`. The returned model identifier is checked explicitly.

This script only tests connectivity. The actual motion-correction loop uses
`scripts/astra_experiment.py` and `scripts/astra_loop.py`; its model is selected
in the experiment and budget configuration. Historical configs without an
explicit model retain Astra; round 3 explicitly selects Sol.

Round 3 sets `max_calls` to JSON `null`: there is no generation-call count cap.
The total money, wall time, physics time, token, and per-response output limits
remain active. It counts the complete text/image/schema input using
`POST /v1/responses/input_tokens` before each generation, rather than reusing
Astra's image-token assumptions. A counting failure sends no generation and
does not retry automatically. Offline checks never call either endpoint.

Official references:
- https://developers.openai.com/api/docs/models/gpt-6.1-sol
- https://developers.openai.com/api/docs/guides/token-counting
- https://developers.openai.com/api/reference/resources/responses/methods/create
