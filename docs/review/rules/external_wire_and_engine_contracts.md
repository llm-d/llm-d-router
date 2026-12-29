# External wire and engine contracts

## Anthropic split prompt tokens and vLLM streaming usage flags
When parsing or rewriting usage and `stream_options`: sum Anthropic `/v1/messages` prompt tokens as `input_tokens + cache_read_input_tokens + cache_creation_input_tokens` (no `total_tokens`/`input_tokens_details`), and keep vLLM `continuous_usage_stats` separate from `include_usage`.

## Client JSON passthrough, Content-Length, and Connection upgrade
When decoding JSON or forwarding headers: unmarshal only inspected keys (keep `kv_transfer_params` raw), reject undecodable bodies mentioning stripped keys and non-bool `stream` (Python accepts BOM/UTF-16 and coerces `stream`), update `Content-Length`/`GetBody` on rewrite, scan `Connection` for `upgrade`, and drop `Accept-Encoding` when decoding.

## Native engine render passthrough and stateful Responses rejection
When integrating APIs or `/v1/responses`: forward raw payloads to engine `/render` and keep response envelopes in the engine. Reject `/v1/responses` `previous_response_id`, `conversation`, `background`, and `file_id` (no external hydration); allow `store: true`.
- Accept: Interim translation while an engine lacks `/render`.

## Router-built P/D transfer params
When building P/D transfer params: set required keys (vLLM NIXL: `remote_request_id`, gate `do_remote_prefill` on non-empty `remote_block_ids`; SGLang 1.0 prefill: `bootstrap_host`), offset P2P `remote_port` by DP rank, use a fresh UUID for MoRI-IO `transfer_id`, never mix engine keys, and drop `ec_transfer_params` on decode.

## ZMQ KV-events sequence gaps and worker epoch resets
When consuming ZMQ KV-events: purge stale entries before snapshot load on epoch resets (`seq < lastSeq`) or active replay/snapshot recovery; keep pod state on unrecovered forward gaps (`seq > lastSeq && seq-lastSeq > 1`), except on a filesystem evictor's stream (`evictorSocketPort`), where a gap clears the evictor's tier because nothing repeats a missed removal. Skip unknown msgpack tags per event with a signal.

## vLLM and SGLang prefix-cache hit caps and hybrid residency
When computing prefix matches or P/D residency: apply `prompt_len - 1` (before EAGLE bigrams) on match without truncating seeding; for hybrid SWA/Mamba use `CacheBlockSize`, and keep decode pods indexed by default.
