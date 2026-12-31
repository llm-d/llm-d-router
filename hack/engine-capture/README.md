# Engine release captures

`capture.sh` starts one engine release in Docker, sends the same prompt twice,
and records two things into testdata:

- `/metrics` to `pkg/epp/framework/plugins/datalayer/extractor/metrics/testdata/releases/<engine>/v<version>/metrics.prom`
- up to 8 ZMQ KV event batches, as the engine publishes them, to
  `pkg/kvevents/engineadapter/testdata/releases/<engine>/v<version>/NNN.msgpack`,
  with `capture.json` (engine, version, image digest, model, topic on the wire, time)

`TestReleaseCaptures` in both packages reads every release directory: the
metrics extractor must find each required family, and the engine's KV event
adapter must decode every batch with no skipped event and at least one
`BlockStored`. CI needs no engine, and a release that renames a metric or
changes the event format fails the subtest named for that release.

Requires Docker, `curl`, and network access to the image registry and
Hugging Face. The default model is `Qwen/Qwen3-0.6B`.

## vLLM (CPU)

`.github/workflows/capture-engine-releases.yaml` runs every Monday. It takes the
newest release that has a CPU image, captures it unless it is in testdata or
proposed already, and opens a pull request. Started by hand, it also takes a
version. To capture a release on your own host:

```sh
ENGINE_ARGS="--dtype float32" EXPECT_VERSION=0.35.0 \
  hack/engine-capture/capture.sh vllm vllm/vllm-openai-cpu:v0.35.0-arm64
```

On an x86 host, use the x86 tag of the same release.

## SGLang (GPU)

CI has no GPU runner, so SGLang captures are added by hand on a GPU host:

```sh
DOCKER_ARGS="--gpus all" EXPECT_VERSION=<version> \
  hack/engine-capture/capture.sh sglang lmsysorg/sglang:v<version>
```

Commit both release directories with the version in the commit message.

## vLLM frontend sidecar (`Loopback`)

`loopback/` records what the `vllm-rs` frontend of a release sends to the
Coordinator's callback listener. It takes the listener's place, sends the Chat,
Completions, Messages, and Responses requests of `corpus.json`, and writes one
line for each: the `GenerateRequest`, and the tokens that the release's Python
server renders for the same input. `TestReleaseCallbacks` in
`pkg/common/grpc/vllm/vllmwire` reads every release directory. Each request must
scan, and its tokens must equal the rendered ones, except for the differences
that `knownCallbackDifferences` explains.

The model in `loopback/model` has one token per byte and a small chat template,
so the capture needs no weights and no download, and a difference can be read as
text. With one release installed:

```sh
model=hack/engine-capture/loopback/model
vllm-rs serve "$model" --served-model-name loopback-fixture --max-model-len 4096 --port 8000 \
  --tool-call-parser hermes --reasoning-parser qwen3 --remote-generation-url http://127.0.0.1:8081 &
vllm launch render "$model" --served-model-name loopback-fixture --max-model-len 4096 --port 8001 &
dir=pkg/common/grpc/vllm/vllmwire/testdata/releases/vllm/v<version>
mkdir -p "$dir" && go run ./hack/engine-capture/loopback > "$dir/callbacks.ndjson"
```

The recorder waits until both servers answer.
