> **Coding agents:** skip this README and read [AGENTS.md](AGENTS.md) directly.

# Hyperflare Recipes

Official model recipes, reusable PyTorch and b12x model components, and
qualification drivers for preparing runtime cores served by
[Hyperflare](https://github.com/NVIDIA/hyperflare-inference) (Flare / Helios).

## Design principles

- **Embrace PyTorch and FlashInfer/b12x at build time; serve from Rust.**
  Recipes load checkpoints, autotune b12x operators, compile complete forwards,
  and capture CUDA graphs into a runtime core exported by `ignition` and
  `flare_heliopause`. Helios in `NVIDIA/hyperflare-inference` serves that core
  without Python.
- **Build on the model ecosystem.** Reuse canonical Transformers forwards where
  their dataflow fits, and replace only the smallest coherent modules needed for
  layout, state, or execution control.
- **Share reusable execution mechanisms without a rigid framework.** Keep
  model-specific composition in `hyperflare_recipes/recipes/` and reusable
  projections, MoE, attention, MLA, GDN, Mamba, head exchange, and speculation
  blocks in `hyperflare_recipes/components/`.
- **Keep core Flare small and recipe-free.** Core `ignition` in
  `NVIDIA/hyperflare-inference` owns preparation orchestration, planning,
  export, and the 12 Helios-ABI component interfaces; Helios owns scheduling,
  cache storage, and request handling.

## Repository layout

- `hyperflare_recipes/recipes/` — official model recipes (`deepseek4`,
  `deepseek41`, `gemma4`, `glm53`, `inkling2` including `inkling2_mini`,
  `kimi3`, `kimi31`, `mimo_v2`, `minimax_m3`, `muse_spark`, `nemotron_h`,
  `qwen38`, `qwen38_dense`, `step5`).
- `hyperflare_recipes/components/` — reusable b12x and Triton model building
  blocks.
- `hyperflare_recipes/fixtures/` — operator-tuning benchmark fixtures.
- `hyperflare_recipes/reference/` — numerical reference implementations.
- `hyperflare_recipes/cli.py` — `ignition` CLI entrypoint wrapping
  `ignition.cli.main(...)` from `NVIDIA/hyperflare-inference`.
- `qualify/`, `tests/`, `scripts/`, `tools/` — model qualification drivers,
  benchmarks, and recipe test suites.
- `docs/` — [model preparation and serving](docs/model-preparation.md),
  [model development](docs/model-development.md),
  [preparation development](docs/preparation-development.md),
  [GPU performance work](docs/performance-work.md),
  [direct execution](docs/direct-execution.md),
  [compressed scale layout](docs/tp-checkpoint-layout.md), and
  [commit design review](docs/design-review.md).

## Usage

Install dependencies (including `ignition[prepare]` and `flare-heliopause` from
`NVIDIA/hyperflare-inference`) and export a model core:

```sh
uv sync --extra test
.venv/bin/ignition export MODEL --gpus 0
```

Serve the exported core with the native `flare` executable from
`NVIDIA/hyperflare-inference`:

```sh
flare run CORE
```

All core preparation and publishing subcommands (`export`, `debug-serve`,
`bench`, `join`, `keygen`, `key-password`, `sign`, `edit`, `combine`,
`convert`) are provided by `ignition.cli` and inherited automatically. See
[model preparation and serving](docs/model-preparation.md) for hardware setup
and per-model commands.

## Building an independent recipe repository

External recipe repositories do not need to merge into Flare or
`hyperflare-recipes`. Depend on `ignition` from `NVIDIA/hyperflare-inference`
(and optionally `hyperflare-recipes` to reuse b12x model components) and expose
a CLI entrypoint calling `ignition.cli.main`:

```python
from pathlib import Path
from ignition.cli import main as ignition_main
from .recipes import RECIPES

def main(argv=None) -> int:
    return ignition_main(
        argv,
        recipes=RECIPES,
        prog="my-recipes",
        source_roots=(("my_recipes", Path(__file__).resolve().parent),),
    )
```

## Local fleet lane

This fork carries a four-DGX-Spark serving lane for
`deepseek-v4.1-flash-abliterated` at TP4. The base fleet lane keeps its own
profile; the 10M profile is `conf/lane.10m.env`, which pins `CHUNK=2048`,
`MAX_CONCURRENCY=1`, `EXPORT_CONCURRENCY=1`, and a page pool sized for one full
10.49M context. The serving engine is upstream `206ba5f0`; the project changes
are recipe-side.

### 10M cold single — verified 2026-12-13

One cold request, no warm-up, no self-test, no staged prefixes, and
`cached_tokens=0`:

| Field | Result |
| --- | --- |
| Prompt | **10,350,539 tokens** |
| Completion | **610 tokens** |
| TTFT | **10,690.23 s** — 2 h 58 m 10 s |
| Wall | **10,705.08 s** — 2 h 58 m 25 s |
| Decode | **14.85 s**, **41.0 tok/s** |
| Needle | line **184,819** of 369,640 — **HIT** |
| Passkey | **`ZQ7-L952EU`** |
| Peak spark1 | **91 °C** ACPI; **1579–1586 MHz** under the 1600 MHz lock |
| Guard | no trip; 43,200 s time guard unused |

The full 1800 MHz attempt was cut at **92 °C after 2,134,016 tokens**; the
successful full run used 1600 MHz. This is a reach/needle result, not the full
three-gate acceptance in the pack spec: the 20-line table transcription and
tool-call JSON were not sent. The prompt also landed 135,221 tokens under the
10,485,760 ceiling to leave output headroom.

- [10M cold single report](docs/10m-final-report.md) — engine architecture,
  exact changes, evidence, and remaining work.
- [10M pack spec](docs/10m-pack-spec.md) — plan and final status.
- [Fleet runbook](docs/fleet-runbook.md) — build, pair, prepare, start, stop, watch.
- [10M lane](docs/10m-lane.md) — the concurrency cost of a 10.49M context.
- [Engram review](docs/engram-review.md) — what the disk-table path costs at depth.

For the base fleet lane:

```sh
cp conf/lane.env.example conf/lane.env && $EDITOR conf/lane.env
bin/hf-bringup.sh check          # preflight only
bin/hf-bringup.sh                # download, build, export, serve, monitors
bin/hf-teardown.sh               # evidence bundle, then stop
```

For the 10M lane:

```sh
cp conf/lane.10m.env.example conf/lane.10m.env && $EDITOR conf/lane.10m.env
LANE_ENV=conf/lane.10m.env bin/hf-lane up
python3 tools/needle_staged/run_10m_single.py \
  --target 10470000 --tpw 1.18 --max-tokens 768 \
  --budget 43200 --read-timeout 43200 --abort-temp 95
```

The portable cold runner is `tools/needle_staged/run_10m_single.py`; raw
evidence is
`/home/nick/dev-data/hermes/hyperflare-bench/needle-10m-single-20261213-173700/results.json`.

### Downloading and uploading the packed core

The packed core is published at
`rumplestilzken/dsv41f-ablit-tp4-10m-b2048`. A packed Flare core is a single
extensionless file, not a `.safetensors`; the 10M file is
`dsv41f-ablit-tp4-10m-b2048`.

Because the 506.2 GB core is above Hugging Face's 500 GB per-file hard limit,
`tools/upload_packed_core.py` publishes it as ordered parts plus a final
manifest. The manifest carries the whole-file SHA-256 and each part's size and
SHA-256. The downloader reassembles the parts into one core, verifies the whole
hash, and installs atomically.

```sh
# plan and inspect remote state; no hashing or upload
python3 tools/upload_packed_core.py --check

# upload parts and then the manifest; resumable
python3 tools/upload_packed_core.py \
  --token-file ~/.cache/huggingface/token.write

# metadata only; no large transfer
python3 tools/download_packed_core.py --check

# download and reassemble to the default core path
python3 tools/download_packed_core.py \
  --token-file ~/.cache/huggingface/token.write

# check a finished download or allow a deliberate replacement
python3 tools/download_packed_core.py --check
python3 tools/download_packed_core.py --force
```

The uploader reads the source once to build the manifest, then splits and
uploads one part at a time. Completed parts are deleted locally; an interrupted
part is retained for a verified resume. The downloader streams each downloaded
part into a `.hf-partial` file, so it needs room for the assembled core plus one
part, not all parts at once. It refuses to overwrite an existing mismatched core
without `--force`; a sidecar `<core>.source.json` records the repository,
commit, manifest, filename, size, and hash.

The tool resolves `main` to a commit and selects `model.safetensors` for a
payload-format primary, or the largest non-metadata file for an extensionless
packed Flare core. If the repository has parts but no manifest, it reports an
incomplete upload rather than downloading one part as if it were the core.

`bin/hf-lane up` applies the same rule automatically: if `CORE` is missing on
rank zero, it copies `tools/download_packed_core.py` to that node and downloads
the repository named by `CORE_REPO` before starting any agent. The public core
needs no token; set `HF_DOWNLOAD_TOKEN_FILE` for a private repository and
`HF_DOWNLOAD_PYTHON` to a Python on rank zero that has `huggingface_hub`. A
`--dry-run` only warns about a missing core. If the remote repository has no
complete manifest, `up` stops and points at `bin/hf-lane prep`; it never serves
a partially downloaded core.

## Licensing and contributions

Project code is licensed under [Apache 2.0](LICENSE). Contributions require the
Developer Certificate of Origin sign-off described in
[CONTRIBUTING.md](CONTRIBUTING.md) and commit design review in
[docs/design-review.md](docs/design-review.md). Third-party attributions are
listed in [NOTICE](NOTICE); upstream terms remain applicable to third-party code
and assets.

The DeepSeek recipe assets retain their
[MIT license](hyperflare_recipes/recipes/deepseek41/assets/LICENSE). Upstream
chat templates are fetched with the model checkpoints and annotated locally
using bundled insertion patches. Gemma uses pinned Google sources, and Kimi K3 /
K3.1 segmented renderers are included as project code. See
[sampling and frontend metadata](docs/model-development.md#sampling-and-frontend-metadata).
