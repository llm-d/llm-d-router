# Engine release captures

`capture.sh` starts one engine release in Docker, sends the same prompt twice,
and records two things into testdata:

- `/metrics` to `pkg/epp/framework/plugins/datalayer/extractor/metrics/testdata/releases/<engine>/v<version>/metrics.prom`
- the ZMQ KV event batches, as the engine publishes them, to
  `pkg/kvevents/engineadapter/testdata/releases/<engine>/v<version>/NNN.msgpack`,
  with `capture.json` (engine, version, image digest, model, topic on the wire, time)

`TestReleaseCaptures` in both packages reads every release directory: the
metrics extractor must find each required family, and the engine's KV event
adapter must decode every batch with no skipped event and at least one
`BlockStored`. CI needs no engine, and a release that renames a metric or
changes the event format fails the subtest named for that release.

`VARIANT=<name>` records only the KV events, into `v<version>-<name>`, for a
further model of the same release. `v<version>-window` holds those of
`unsloth/gemma-3-270m`, which has sliding-window groups next to a full-attention
group. `TestWindowModelCapture` in `pkg/kvevents` replays them: of the generated
tokens, only the blocks of the full-attention group may reach the index.

A recording takes 60 seconds and at most 8 batches. The script fails when the
requests need longer or the batches reach the limit, since the recording would
be cut off. `MAX_SECONDS` and `MAX_BATCHES` raise the limits.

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
ENGINE_ARGS="--dtype float32" EXPECT_VERSION=0.35.0 VARIANT=window MAX_TOKENS=300 MAX_BATCHES=64 MAX_SECONDS=180 \
  hack/engine-capture/capture.sh vllm vllm/vllm-openai-cpu:v0.35.0-arm64 unsloth/gemma-3-270m
```

On an x86 host, use the x86 tag of the same release.

## SGLang (GPU)

CI has no GPU runner, so SGLang captures are added by hand on a GPU host:

```sh
DOCKER_ARGS="--gpus all" EXPECT_VERSION=<version> \
  hack/engine-capture/capture.sh sglang lmsysorg/sglang:v<version>
```

Commit both release directories with the version in the commit message.
