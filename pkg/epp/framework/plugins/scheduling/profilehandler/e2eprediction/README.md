# E2E prediction P/D profile handler

`e2e-prediction-pd-profile-handler` is an alpha ProfileHandler for a
single-model AMD/NVIDIA pool. Enable it with `--allow-experimental-plugins`
and use it as the only ProfileHandler. The [example config](testdata/epp-config.yaml)
uses a `default` whole-request profile and a `pd-route-candidates` profile
without prefix-affinity filtering. Apply the pool's model and endpoint
eligibility rules to both profiles. Set `llm-d.ai/accelerator-vendor` to
`amd` or `nvidia` on participating pods.

For OpenAI Chat Completions and Completions, the handler compares
`TTFT + (output token budget - 1) * TPOT` for the baseline and eligible
whole-request and P/D candidates. Candidates need a known prefix match,
fresh running and waiting counts, and an explicit output budget. When
reported, fresh KV cache utilization and in-flight token load are
included with each endpoint's load snapshot; stale KV cache samples
exclude the candidate. A replacement must predict strictly lower E2E and
a TTFT at most 5000 ms above the baseline. Missing or invalid baseline
estimates, predictor errors, and prediction timeouts retain the
baseline. The prediction deadline defaults to 35 ms. Load samples may be
at most 10 seconds old. Configure these limits with
`predictionTimeoutMillis` and `metricsMaxAgeSeconds`.

Split routing defaults to disabled. Enable a direction in `verifiedPD`
after testing KV interoperability for the model, engine, and transport
configuration. `ap-nd` means AMD Prefill and NVIDIA Decode. `np-ad` is
the reverse. The workers must share a nonempty
`llm-d.ai/kv-compatibility-group`, and the selected Decode endpoint must
have `llm-d.ai/serial-nixl-decode: "true"`. The endpoint's serving port
must reach a serial NIXL sidecar configured to forward to its local
decoder. The sidecar uses its existing pool allowlist for the Prefill
target. These labels describe operator-verified configuration.

Build the prediction service with `go build ./cmd/pd-route-predictor`.
Run it on an internal network accessible only to trusted Router
instances. Configure `-state-dir` with a writable persistent directory.
An optional `-calibration` JSONL file accepts completed execution
records in the [observation format](../../../../../../pdroutepredictor/api/e2e.go).
Use the same `model` and `runtime` values as the EPP configuration.
Seed every intended path across the input lengths, output budgets,
cache hits, and load levels it will serve. Uncovered paths are omitted
from the batch prediction. With an empty calibration set the handler
initially keeps the baseline, so it cannot gather split-path samples
until calibrated observations are supplied.

The EPP submits feedback asynchronously for HTTP 200 OpenAI SSE
responses that contain generated output, token usage and a successful
stream terminator. A split sample also requires the serial sidecar's
receipt that it supplied Prefill's KV parameters to Decode. The
predictor trains by model, runtime and route and validates candidate
models before replacing its active snapshot. Timed out and failed
requests do not provide latency labels.
