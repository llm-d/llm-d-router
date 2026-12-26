/*
Copyright 2026 The llm-d Authors.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
*/

package steps

import (
	"encoding/json"
	"fmt"
	"math"
	"slices"
	"strings"
	"time"

	"github.com/llm-d/llm-d-router/pkg/coordinator/config"
	"github.com/llm-d/llm-d-router/pkg/coordinator/connectors/ec"
	"github.com/llm-d/llm-d-router/pkg/coordinator/connectors/kv"
)

// Parameter key constants for step configuration maps.
const (
	ParamKVConnector = "kv_connector"
	ParamECConnector = "ec_connector"
	// ParamKVConnectorParams carries pipeline.kv_connector_params from the
	// pipeline builder to the steps that build the pipeline's KV connector. It
	// is not a user-facing step parameter; the builder rejects it in step params.
	ParamKVConnectorParams = "kv_connector_params"
	// ParamForceStream opts the decode and conditional-decode steps into
	// force-streaming: a non-streaming client request is sent upstream with
	// stream enabled, and the streamed response is reassembled into one
	// non-streaming reply. It, ParamForceStreamBufferSize,
	// ParamForceStreamMaxRequestSize and ParamForceStreamDelivery are pipeline
	// settings (see EnableForceStream); setting them under decode or
	// conditional-decode params fails config load.
	ParamForceStream = "force_stream"
	// ParamForceStreamBufferSize is the total byte budget, as a human-readable
	// string ("1GiB"), shared across concurrent forced requests. A request that
	// cannot reserve its estimate from it takes the non-buffering pass-through.
	ParamForceStreamBufferSize = "force_stream_buffer_size"
	// ParamForceStreamMaxRequestSize caps the bytes one forced request may
	// reserve for its generated reply, as a human-readable string ("256KiB"). It
	// keeps a single large request from claiming a large share of the shared
	// budget and starving concurrent candidates. Unset defaults to 256KiB (room
	// for roughly 16k output tokens), capped to force_stream_buffer_size when that
	// is smaller. A Responses request also reserves its own body size from the
	// shared budget, outside this cap, for the request fields its reply echoes.
	ParamForceStreamMaxRequestSize = "force_stream_max_request_size"
	// ParamForceStreamDelivery selects how a forced reply reaches the client:
	// "buffered" (default) writes it once the stream ends; "incremental" writes
	// it as the stream folds (see incrementalReply).
	ParamForceStreamDelivery = "force_stream_delivery"
	// ParamPromptTokenParity selects what the decode and conditional-decode
	// steps do when the worker's usage reports a prompt token count different
	// from the rendered one: "off" skips the check, "warn" (default) counts and
	// logs it, "error" also records a step error. The response to the client
	// is never changed.
	ParamPromptTokenParity = "prompt_token_parity"
	// ParamForwardPromptTokenIDs, when true, makes prefill, decode and
	// conditional-decode send the rendered token IDs in
	// kv_transfer_params.prompt_token_ids on text-only chat completions,
	// Responses and Messages requests. The worker builds the engine input from
	// them and skips chat templating and tokenization. Requires vLLM v0.27.0 or
	// later, where earlier versions ignore the field, and a render step, which
	// the pipeline builder checks.
	// Defaults to false.
	ParamForwardPromptTokenIDs = "forward_prompt_token_ids"
)

// pipelineParams are the keys that the pipeline builder sets from the pipeline
// settings, also in the params of a step that does not read them.
var pipelineParams = []string{
	ParamKVConnector,
	ParamKVConnectorParams,
	ParamECConnector,
	config.ParamWorkerFormat,
	config.ParamUseOpenAIFormat,
}

// rejectUnknownParams returns an error if params sets a key that is not in known,
// the keys that step reads, or in pipelineParams. Otherwise a misspelled key, such
// as allowed_domain, would leave its setting on the default without notice.
func rejectUnknownParams(step string, params map[string]any, known ...string) error {
	var unknown []string
	for key := range params {
		if !slices.Contains(known, key) && !slices.Contains(pipelineParams, key) {
			unknown = append(unknown, key)
		}
	}
	if len(unknown) == 0 {
		return nil
	}
	slices.Sort(unknown)
	return fmt.Errorf("%s: unknown params: %s", step, strings.Join(unknown, ", "))
}

func buildKVConnector(params map[string]any) (kv.Connector, error) {
	name, err := paramString(params, ParamKVConnector)
	if err != nil {
		return nil, err
	}
	connectorParams, _ := params[ParamKVConnectorParams].(map[string]any)
	return kv.Build(name, connectorParams)
}

func buildECConnector(params map[string]any) (ec.Connector, error) {
	name, err := paramString(params, ParamECConnector)
	if err != nil {
		return nil, err
	}
	return ec.Build(name)
}

// paramInt reads an integer step parameter. The config decoder may hand a number
// back as int, int64, float64, or json.Number depending on its source and YAML
// representation (a float-formatted literal such as 8192.0 decodes as float64),
// so all are accepted; a non-integral float, an out-of-range value, or a
// non-numeric value is an error rather than a silent truncation or wrap. ok is
// false when the key is absent, leaving the caller's default in place.
func paramInt(params map[string]any, key string) (value int, ok bool, err error) {
	var i64 int64
	switch v := params[key].(type) {
	case nil:
		return 0, false, nil
	case int:
		// An int is by definition in range; return it directly.
		return v, true, nil
	case int64:
		i64 = v
	case float64:
		if v != math.Trunc(v) {
			return 0, false, fmt.Errorf("%s: expected integer, got %v", key, v)
		}
		// float64 cannot represent MaxInt64 exactly (it rounds to 2^63), so
		// reject at that bound to keep the int64(v) conversion well-defined.
		if v < math.MinInt64 || v >= math.MaxInt64 {
			return 0, false, fmt.Errorf("%s: out of range, got %v", key, v)
		}
		i64 = int64(v)
	case json.Number:
		n, convErr := v.Int64()
		if convErr != nil {
			return 0, false, fmt.Errorf("%s: %w", key, convErr)
		}
		i64 = n
	default:
		return 0, false, fmt.Errorf("%s: expected number, got %T", key, v)
	}
	if i64 < math.MinInt || i64 > math.MaxInt {
		return 0, false, fmt.Errorf("%s: out of range for int, got %d", key, i64)
	}
	return int(i64), true, nil
}

// paramDuration reads a duration step parameter from a Go duration string (e.g.
// "30s"). An unparsable string is an error rather than a silent fallback, so a
// malformed value such as "30" (no unit) fails config load instead of running
// the default. ok is false when the key is absent.
func paramDuration(params map[string]any, key string) (value time.Duration, ok bool, err error) {
	switch v := params[key].(type) {
	case nil:
		return 0, false, nil
	case string:
		d, parseErr := time.ParseDuration(v)
		if parseErr != nil {
			return 0, false, fmt.Errorf("%s: %w", key, parseErr)
		}
		return d, true, nil
	default:
		return 0, false, fmt.Errorf("%s: expected duration string, got %T", key, v)
	}
}

// paramString reads a string step parameter. A missing key returns an empty
// string; a key present with a non-string value is a configuration error.
func paramString(params map[string]any, key string) (string, error) {
	switch v := params[key].(type) {
	case nil:
		return "", nil
	case string:
		return v, nil
	default:
		return "", fmt.Errorf("%s: expected string, got %T", key, v)
	}
}

// paramBool reads a boolean step parameter. A missing key returns ok=false so
// the caller can apply its default; a key present with a non-bool value is a
// configuration error.
func paramBool(params map[string]any, key string) (value bool, ok bool, err error) {
	switch v := params[key].(type) {
	case nil:
		return false, false, nil
	case bool:
		return v, true, nil
	default:
		return false, false, fmt.Errorf("%s: expected bool, got %T", key, v)
	}
}
