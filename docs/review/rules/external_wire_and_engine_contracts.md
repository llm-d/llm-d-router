# External wire and engine contracts

## Anthropic split prompt tokens and vLLM streaming usage flags
When parsing or rewriting usage and `stream_options`: sum Anthropic `/v1/messages` prompt tokens as `input_tokens + cache_read_input_tokens + cache_creation_input_tokens` (no `total_tokens`/`input_tokens_details`), and keep vLLM `continuous_usage_stats` separate from `include_usage`.

## Client JSON passthrough, Content-Length, and Connection upgrade
When decoding JSON, forwarding headers, or pooling engine connections: unmarshal only inspected keys (keep `kv_transfer_params` raw), reject undecodable bodies naming stripped keys and non-bool `stream` (Python accepts BOM/UTF-16, coerces `stream`), update `Content-Length`/`GetBody` on rewrite, scan `Connection` for `upgrade`, drop `Accept-Encoding` when decoding, and keep idle timeouts under vLLM's 5s keep-alive.

## Native engine render passthrough and stateful Responses rejection
When integrating APIs, `/v1/responses`, or reusing `prompt_token_ids`: forward raw payloads to engine `/render`; envelopes stay in the engine. Reuse IDs only as vLLM does (chat re-renders on `echo`, non-text parts, truthy coerced `return_prompt_text`). Reject Responses `previous_response_id`, `conversation`, `background`, `file_id` (no external hydration); allow `store: true`.
- Accept: Interim translation while an engine lacks `/render`.

## Router-built P/D transfer params
When building P/D transfer params: set required keys (vLLM NIXL: `remote_request_id`, gate `do_remote_prefill` on non-empty `remote_block_ids`; SGLang 1.0 prefill: `bootstrap_host`), offset P2P `remote_port` by DP rank, use a fresh MoRI-IO `transfer_id` UUID, never mix engine keys, and drop `ec_transfer_params` on decode.

## ZMQ KV-events sequence gaps and worker epoch resets
When consuming ZMQ KV-events: purge stale entries before snapshot load on epoch resets (`seq < lastSeq`) or active replay/snapshot recovery; keep pod state on unrecovered forward gaps (`seq > lastSeq && seq-lastSeq > 1`). Skip unknown msgpack tags per event with a signal.

## vLLM and SGLang prefix-cache hit caps and hybrid residency
When computing prefix matches or P/D residency: apply `prompt_len - 1` (before EAGLE bigrams) on match without truncating seeding; use `CacheBlockSize` for hybrid SWA/Mamba; index decode pods by default.
