# KV-event conformance corpus

Pinned KV-event batches from vLLM and SGLang, replayed by
`TestConformanceCorpus` in `pkg/kvevents` through the engine adapter and the
pool, with the resulting index state asserted. A producer change shows up here
as a fixture diff on the next pin bump. The corpus runs in the regular unit
test tier and needs no engine, GPU or network.

## Format

One fixture is a pair of files.

- `<name>.msgpack` holds one event batch, byte for byte what the pool receives
  as `RawMessage.Payload`. Transport framing such as the ZMQ sequence frame is
  not part of the payload.
- `<name>.json` is the sidecar. It names the engine, the upstream commit and
  emitter lines the bytes reflect, how the bytes were produced, and the replay
  inputs and expected index state.

Sidecar fields:

| Field | Meaning |
|-------|---------|
| `description` | What the fixture exercises, one line. |
| `engine` | Adapter registry name passed to `engineadapter.NewAdapter`. |
| `pin.repo`, `pin.commit` | Engine repository and full commit SHA the fixture reflects. |
| `pin.emitters` | File and line citations in the engine source, at `pin.commit`, for the code paths that produce this layout. |
| `provenance` | `synthesized` for bytes written by `gen_corpus.go`, `captured` for bytes recorded from a running engine. |
| `topic` | Wire topic of the replayed message. |
| `model` | Model name used to recompute request keys for the assertions. |
| `canonical_block_size` | Router block size the replay harness is built with. |
| `expect` | Per pod, the query token sequence and the `BlocksByTier` the index must report for it. An empty tier map asserts the pod is absent. |

## Provenance

Every fixture in this directory is synthesized. None was captured from a
running engine. `go run gen_corpus.go` in this directory writes every
`.msgpack` file deterministically. The generator encodes each batch with
explicit ordered msgpack writes that mirror the emitter sources listed in each
sidecar, checked at the pinned commits. The batch is a positional array, each
event is a map tagged by `type` whose keys follow the emitter's field
declaration order, fields without defaults carry nil when unset, and optional
fields left at their defaults are omitted. Hash, token and timestamp values
are fixed synthetic constants chosen in `gen_corpus.go`.

A fixture recorded from a live engine is added as its stored payload bytes
plus a sidecar with `provenance` set to `captured`, the serving command and
engine build in the `description`, and the same `pin` fields.

## Bumping a pin

1. Pick the new engine commit and re-check each sidecar's `pin.emitters`
   citations against it, adjusting lines and layouts that moved.
2. Update `gen_corpus.go` where an emitter changed, run it, and commit the
   fixture diff together with the new `pin.commit`.
3. Run the corpus test. An assertion change means the router reads the new
   layout differently, which is the signal this corpus exists to raise.
