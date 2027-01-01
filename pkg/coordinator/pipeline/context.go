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

package pipeline

import (
	"net/http"
	"net/textproto"
	"net/url"
	"strings"
	"time"

	"github.com/llm-d/llm-d-router/pkg/common/grpc/vllm/vllmwire"
	reqcommon "github.com/llm-d/llm-d-router/pkg/common/request"
	"github.com/llm-d/llm-d-router/pkg/common/routing"
)

var hopByHopHeaders = map[string]bool{
	"connection":          true,
	"keep-alive":          true,
	"proxy-authenticate":  true,
	"proxy-authorization": true,
	"proxy-connection":    true,
	"te":                  true,
	"trailer":             true,
	"transfer-encoding":   true,
	"upgrade":             true,
}

var canonicalHopByHopHeaders = []string{
	"Connection",
	"Keep-Alive",
	"Proxy-Authenticate",
	"Proxy-Authorization",
	"Proxy-Connection",
	"Te",
	"Trailer",
	"Transfer-Encoding",
	"Upgrade",
}

// internalForwardingHeaders are set by the coordinator on outbound phase calls
// or stamped by EPP or the gateway and read by the coordinator from a phase
// response; a client copy is dropped, and so is a value of
// forward_response_headers under these names. EPP routes on epp-profile and
// x-llm-d-pin-host-port, and can answer Prefer: if-available, the
// conditional-decode probe's signal, without forwarding the request on any leg. The prefill
// P2P address and prefill endpoint headers name the prefill pod a decode
// request pulls from, so a client cannot choose them.
var internalForwardingHeaders = map[string]bool{
	reqcommon.EPPProfileHeaderKey:         true,
	reqcommon.RevisionDecisionIDHeaderKey: true,
	reqcommon.EPPVersionHeaderKey:         true,
	reqcommon.PeerTopologyHeaderKey:       true,
	reqcommon.UnsanitizedBodyHeaderKey:    true,
	reqcommon.MMPlaceholderSpansHeaderKey: true,
	reqcommon.TrustedCallerAuthHeaderKey:  true,
	reqcommon.TrustedRoutingAuthHeaderKey: true,
	routing.EndpointPinHeader:             true,
	routing.PreferHeader:                  true,
	routing.KVCachePrefillHeader:          true,
	routing.PrefillEndpointHeader:         true,
	routing.LegacyPrefillEndpointHeader:   true,
	routing.PrefillDataParallelRankHeader: true,

	// Set by the gateway's Envoy for EPP's endpoint-health-filter. A client of
	// the coordinator has no use for it.
	reqcommon.HeaderEnvoyUpstreamServiceTime: true,

	reqcommon.SGLangOverrideBootstrapHostHeaderKey:       true,
	reqcommon.SGLangOverrideBootstrapPortHeaderKey:       true,
	reqcommon.SGLangOverrideBootstrapRoomHeaderKey:       true,
	reqcommon.SGLangOverrideRoutedDPRankHeaderKey:        true,
	reqcommon.SGLangOverrideDisaggPrefillDPRankHeaderKey: true,
}

// internalForwardingKeys are the internalForwardingHeaders as http.Header
// stores them. Header.Del would build these names again on every call.
var internalForwardingKeys = func() []string {
	keys := make([]string, 0, len(internalForwardingHeaders))
	for name := range internalForwardingHeaders {
		keys = append(keys, http.CanonicalHeaderKey(name))
	}
	return keys
}()

func isForwardableHeader(name string) bool {
	// accept-encoding: http.Transport decompresses only the gzip it negotiated itself.
	return !hopByHopHeaders[name] && !internalForwardingHeaders[name] && name != "content-length" && name != "host" && name != "content-type" && name != "accept-encoding"
}

// StripInternalHeaders removes the internalForwardingHeaders. Call it on a
// client request as soon as it is received, so a client-supplied value is
// never mistaken for one the coordinator generated, and on an upstream
// response before it is copied to the client, so a value stamped by an EPP
// plugin is not exposed.
func StripInternalHeaders(headers http.Header) {
	for _, key := range internalForwardingKeys {
		delete(headers, key)
	}
}

// StripHopByHopHeaders removes the hop-by-hop headers, which describe one
// connection and must not be relayed to the next.
func StripHopByHopHeaders(headers http.Header) {
	for _, val := range headers["Connection"] {
		for token := range strings.SplitSeq(val, ",") {
			if token = textproto.TrimString(token); token != "" {
				headers.Del(token)
			}
		}
	}

	for _, key := range canonicalHopByHopHeaders {
		delete(headers, key)
	}
}

// ForwardedHeaders returns original request headers suitable for forwarding
// to upstream services, excluding hop-by-hop headers, Content-Length, Host,
// Content-Type, Accept-Encoding, and coordinator-owned routing headers.
// Keys are normalized to lowercase so they do not collide by case with headers
// stamped explicitly by forwarding steps (e.g. x-request-id).
func (rc *RequestContext) ForwardedHeaders() map[string]string {
	out := make(map[string]string)
	nominated := ConnectionTokens(rc.OriginalHeaders)

	for key, vals := range rc.OriginalHeaders {
		lower := strings.ToLower(key)
		if !isForwardableHeader(lower) || nominated[lower] {
			continue
		}
		if _, reserved := rc.forwardResponseHeaders[lower]; reserved {
			continue
		}
		if len(vals) > 0 {
			out[lower] = vals[0]
		}
	}
	for key, value := range rc.downstreamHeaders {
		if !isForwardableHeader(key) {
			continue
		}
		out[key] = value
	}
	if rc.RevisionDecisionID != "" {
		out[reqcommon.RevisionDecisionIDHeaderKey] = rc.RevisionDecisionID
	}
	if rc.EPPVersion != "" {
		out[reqcommon.EPPVersionHeaderKey] = rc.EPPVersion
	}
	return out
}

// PhaseRequestHeaders is for the gateway client, which replaces the captured
// routing metadata with its signed proof or removes it when signing is disabled.
func (rc *RequestContext) PhaseRequestHeaders() map[string]string {
	headers := rc.ForwardedHeaders()
	routing := make(url.Values, len(rc.downstreamHeaders))
	for name, value := range rc.downstreamHeaders {
		// Match ForwardedHeaders so the proof covers only headers that are sent.
		if !isForwardableHeader(name) {
			continue
		}
		routing.Set(name, value)
	}
	if len(routing) > 0 {
		headers[reqcommon.TrustedRoutingAuthHeaderKey] = routing.Encode()
	}
	return headers
}

// CaptureResponseHeaders records configured response headers for subsequent
// pipeline steps. When a step has multiple responses, each response contributes
// its first value and the most frequent value is recorded. Ties are resolved by
// the order of the responses. Unconfigured headers are ignored. This method
// must not be called concurrently.
func (rc *RequestContext) CaptureResponseHeaders(responses ...http.Header) {
	for name := range rc.forwardResponseHeaders {
		counts := make(map[string]int)
		order := make([]string, 0)
		for _, headers := range responses {
			values := headers.Values(name)
			if len(values) == 0 {
				continue
			}
			value := values[0]
			if value == "" {
				continue
			}
			if counts[value] == 0 {
				order = append(order, value)
			}
			counts[value]++
		}

		if len(order) == 0 {
			continue
		}
		winner := order[0]
		for _, value := range order[1:] {
			if counts[value] > counts[winner] {
				winner = value
			}
		}
		if rc.downstreamHeaders == nil {
			rc.downstreamHeaders = make(map[string]string)
		}
		rc.downstreamHeaders[name] = winner
	}
}

// P2PPeer is a pod's OffloadingConnector P2P tier address, the one a KV pull
// dials. The pod's serving address is a different port.
type P2PPeer struct {
	Host string
	Port int
}

// RequestContext carries all state for a single request through the pipeline.
//
// OriginalBody is never re-marshalled from Body, so a step reading it after
// another step has mutated Body sees the payload as the client sent it.
type RequestContext struct {
	RequestID          string
	RevisionDecisionID string
	OriginalPath       string
	OriginalHeaders    http.Header
	OriginalBody       []byte
	Body               map[string]any
	Model              string
	Stream             bool

	// EPPVersion is the EPP version the epp-split step picked, sent as
	// x-llm-d-epp-version on every phase call. Empty sends no header.
	EPPVersion string

	// Route is the bounded route label (coordmetrics.Route*) for the inbound
	// URL path. Set by the server handler so the pipeline can slice metrics
	// by route without duplicating the path-to-route mapping. Empty is
	// normalized to RouteUnknown by boundRoute at record time.
	Route string

	// ParseDuration is the time the server spent reading and JSON-parsing the
	// request body before the pipeline ran. Execute reports it as the first
	// entry in the step-timing summary.
	ParseDuration time.Duration
	// StepDuration is the sum of per-step wall times recorded by Execute.
	// The handler subtracts ParseDuration and StepDuration from end-to-end
	// latency to observe orchestration_overhead_seconds.
	StepDuration time.Duration
	// EncodeFanout is the number of Encode subrequests this request produced.
	// EncodeStep sets it once fan-out size is known; 0 means Encode did not
	// run, was skipped, or found no multimodal entries.
	EncodeFanout int

	TokenIDs          []uint32
	MultimodalEntries []MultimodalEntry
	// PreTokenized caches the immutable full-prompt PromptTokens built from
	// TokenIDs and MultimodalEntries so conditional-decode, prefill, and decode
	// share one value across outbound calls. Steps that overwrite TokenIDs or
	// MultimodalEntries (render, replace-media-urls) clear this cache.
	PreTokenized *reqcommon.PromptTokens
	// MMPayload is the render step's mm_payload when render returned no
	// kwargs_data for the entries: "none". Empty when the entries
	// carry kwargs_data or render did not populate them.
	MMPayload string
	// ECTransferParams is an ordered list (one entry per encode response).
	// Each entry is a single-key map: mm_hash -> opaque per-encoding transfer
	// descriptor (see the ec.Connector interface doc for the descriptor shape).
	// Populated by EncodeStep when the EC connector is ec-nixl; empty for
	// ec-shared-storage.
	ECTransferParams []map[string]any
	// KVTransferParams carries the prefill pod's KV-cache transfer hints to the
	// decode step. Populated by PrefillStep from the prefill response; consumed
	// by the KV connector when building the decode request.
	KVTransferParams map[string]any
	// PrefillRan reports whether PrefillStep ran on this request,
	// distinguishing P/D handoff from decode-only or encode->decode.
	PrefillRan bool
	// OmniStageInput is the opaque handoff token the previous omni-stage step
	// returned; the next omni-stage step sends it as stage_input. Empty before
	// the first downstream stage.
	OmniStageInput string

	// SGLangHTTPPrefillStream tracks the concurrent native HTTP prefill leg.
	SGLangHTTPPrefillStream *SGLangPrefillStream
	// SGLangInputTokens is nil when render could not count native input IDs.
	SGLangInputTokens *int

	// PrefillCachedTokens is the prompt-cache hit count the prefill worker
	// reported, read from the details object its route documents:
	// usage.prompt_tokens_details.cached_tokens, or
	// usage.input_tokens_details.cached_tokens on the Responses routes. The
	// decode step substitutes it into the usage block it streams to the client,
	// because a decode worker counts the KV blocks transferred from prefill as
	// prompt-cache hits of its own, so its count describes the handoff rather
	// than the prompt cache.
	//
	// A non-nil value, zero included, is a measurement: the details object
	// carried the number. nil means no prefill measurement applies to this
	// request, and the decode worker's own usage must reach the client
	// unchanged. PrefillStep leaves it nil when prefill did not run, when the
	// prefill response carried no usage block, when that block's details object
	// carried no number (vLLM without --enable-prompt-tokens-details sends no
	// details however many tokens were cached), and when a kv-nixl handoff
	// returned no transfer params, since decode then recomputes the prompt and
	// nothing inflates the count it reports. A consumer that treats nil as zero
	// reports no cache hits for a request that had them.
	PrefillCachedTokens *int
	// PrefillCreatedCacheTokens is the KV/prefix-cache write count the prefill
	// worker reported: at prompt_tokens_details.created_cache_tokens on the
	// chat, completions, and generate routes, at
	// input_tokens_details.cache_write_tokens on the Responses routes. The
	// decode step substitutes it into the usage block it streams to the
	// client, because a decode worker never runs the prefill, so the count it
	// reports describes nothing rather than the cache writes. It follows the
	// nil semantics of PrefillCachedTokens and is left nil under the same
	// conditions, including a prefiller that measured no write count.
	PrefillCreatedCacheTokens *int
	// OutputTokens is the generated token count the worker reported for this
	// request, written by whichever step served the client's response and read
	// once at the ingress boundary for request_ntpot_seconds. A streamed
	// response reports a running count and then a final one, so each report
	// replaces the last rather than adding to it: the worker's final number is
	// the request's output count, and a decode rerun that reports again
	// corrects the value instead of doubling it.
	//
	// A non-nil value, zero included, is a measurement. nil means the response
	// reported no count: a worker that sends no usage block, a stream that
	// ended before any frame carried one, and a non-streamed body too large to
	// observe all leave it nil. A consumer that treats nil as zero reports a
	// request that generated tokens as one that generated none.
	OutputTokens *int
	// PeerTopology carries the prefill endpoint's encoded topology from the
	// prefill response to the decode request, for topology-affinity-filter
	// and topology-affinity-scorer running in the decode EPP's profile.
	// Populated by PrefillStep from the x-llm-d-peer-topology response header;
	// forwarded onto the decode request by newDecodeProxyRequest. Empty when
	// the prefill EPP's config has no topology-stamp-handler.
	PeerTopology string
	// KVRequestID is the kv-offloading transfer id. Set by the connector's
	// PreparePrefillKVParams; empty with any other connector.
	KVRequestID string
	// PrefillPeer is the prefill pod's P2P tier address. Set by the
	// kv-offloading connector's ReadPrefillResponse; nil before the prefill
	// response and with any other connector.
	PrefillPeer *P2PPeer

	forwardResponseHeaders map[string]struct{}
	downstreamHeaders      map[string]string
	// stepRerunsLeft counts the StepRerunError requests that the pipeline
	// still honors for this request. Pipeline.Execute sets it.
	stepRerunsLeft int
	deferred       []func()

	// ResponseWriter is used by decode steps to stream the final response to the client.
	ResponseWriter http.ResponseWriter

	// GRPC holds protocol-specific gRPC request state when worker legs execute
	// over gRPC (native SGLang gRPC, native vLLM gRPC, or HTTP
	// /inference/v1/generate translated onto vLLM gRPC). Nil for HTTP worker
	// pipelines.
	GRPC GRPCRequest
}

// GRPCRequest carries protocol-specific gRPC state on RequestContext.
type GRPCRequest interface {
	isNativeGRPC() bool
	closeStream()
}

// SGLangGRPCRequest carries state for a native SGLang gRPC Generate request.
type SGLangGRPCRequest struct {
	// Payload holds the unframed protobuf payload of an SGLang native gRPC
	// Generate request with client bootstrap fields removed. It aliases
	// OriginalBody unless a field was removed. The prefill and decode steps
	// send it as is, between a frame header and their bootstrap fields, so
	// neither copies it.
	Payload []byte
	// PrefillStream holds the active concurrent SGLang gRPC prefill stream
	// started by PrefillStep and coordinated with DecodeStep.
	PrefillStream *SGLangPrefillStream
}

func (*SGLangGRPCRequest) isNativeGRPC() bool { return true }
func (r *SGLangGRPCRequest) closeStream() {
	if r != nil && r.PrefillStream != nil {
		r.PrefillStream.Close()
	}
}

// GenerateOutputMode values for vLLM /inference/v1/generate responses.
const (
	GenerateOutputModeTokens = "tokens"
	GenerateOutputModeText   = "text"
)

// HTTPGenerateReply carries response-formatting options when an inbound HTTP
// POST /inference/v1/generate request is executed over vllm.Inference gRPC.
type HTTPGenerateReply struct {
	// IncludeUsage reports whether the HTTP stream requested
	// stream_options.include_usage.
	IncludeUsage bool
	// ReturnTokenIDs reports whether the HTTP request asked to echo prompt
	// token IDs in the response.
	ReturnTokenIDs bool
	// OutputMode is the /inference/v1/generate response level ("tokens" or
	// "text"). Empty defaults to GenerateOutputModeTokens.
	OutputMode string
	// ClientRequestID holds a request_id supplied in the HTTP JSON body so
	// translated responses echo the client's identifier when present.
	ClientRequestID string
}

// VLLMGRPCRequest carries state for a request whose worker legs execute over
// vllm.Inference gRPC.
type VLLMGRPCRequest struct {
	// Req holds the scanned vllm.Inference GenerateRequest with client
	// kv_transfer_params and ec_transfer_params stripped.
	Req vllmwire.Request
	// HTTP is non-nil when Req was translated from an inbound HTTP POST
	// /inference/v1/generate request rather than a native gRPC RPC.
	HTTP *HTTPGenerateReply
	// EncodeRan reports whether EncodeStep completed, even without a prepared prompt.
	EncodeRan bool
	// PreparedPrompt owns the expanded token IDs and media from EncodeStep.
	// It is nil when encode did not run or either field was empty.
	PreparedPrompt *vllmwire.PreparedPrompt
	// PrefillPromptTokens holds prefill's PromptInfo.num_prompt_tokens when
	// reported, so DecodeStep can run the prompt_token_parity check.
	PrefillPromptTokens *uint32
}

func (r *VLLMGRPCRequest) isNativeGRPC() bool { return r != nil && r.HTTP == nil }
func (*VLLMGRPCRequest) closeStream()         {}

// IsGRPC reports whether worker stages execute via a gRPC worker protocol
// (SGLang or vLLM).
func (rc *RequestContext) IsGRPC() bool {
	return rc != nil && rc.GRPC != nil
}

// IsNativeGRPC reports whether the inbound client request itself is a native
// gRPC RPC rather than an HTTP JSON request.
func (rc *RequestContext) IsNativeGRPC() bool {
	return rc != nil && rc.GRPC != nil && rc.GRPC.isNativeGRPC()
}

// CanRerunStep reports whether the pipeline still honors a StepRerunError for
// this request. A step checks it before it holds back an upstream error from
// the client.
func (rc *RequestContext) CanRerunStep() bool {
	return rc != nil && rc.stepRerunsLeft > 0
}

// ClosePrefillStream cancels and releases any active concurrent prefill stream.
func (rc *RequestContext) ClosePrefillStream() {
	if rc == nil {
		return
	}
	if rc.SGLangHTTPPrefillStream != nil {
		rc.SGLangHTTPPrefillStream.Close()
		rc.SGLangHTTPPrefillStream = nil
	}
	if rc.GRPC != nil {
		rc.GRPC.closeStream()
	}
}

// Defer registers a callback to run once pipeline execution finishes (in LIFO
// order), allowing early pipeline steps such as async-broker to finalize
// post-response recording after terminal steps complete.
func (rc *RequestContext) Defer(fn func()) {
	if fn != nil {
		rc.deferred = append(rc.deferred, fn)
	}
}

// RunDeferred executes and clears all callbacks registered via Defer in LIFO order.
func (rc *RequestContext) RunDeferred() {
	fns := rc.deferred
	rc.deferred = nil
	for i := len(fns) - 1; i >= 0; i-- {
		fns[i]()
	}
}

// MultimodalEntry describes one multimodal item in the request and where it
// sits in the tokenized prompt. Modality comes from reqcommon.PartModality for
// a request that carries content parts, and from the feature-map key for a
// token-in one. Hash and KwargsData are filled in by the render step;
// Placeholder marks the span of placeholder tokens the encode step replaces.
// The bytes stay in the request body (data URI or input_audio.data) rather than
// on the entry, so a large audio or video payload is not duplicated on reqCtx.
//
// KwargsData is the full MultiModalKwargsItem blob (encoder tensors plus
// metadata). MMMetadata is the sibling metadata-only blob from render
// (placeholder_metadata_fields and keep_on_cpu fields such as image_grid_thw),
// without encoder inputs like pixel_values. Prefill may send MMMetadata with
// ec_transfer_params instead of KwargsData.
//
// An entry's position in this slice means nothing on its own: steps pair an
// entry with its content part by counting entries of the same Modality. See
// steps.collectMediaParts for the invariant that keeps the two lined up.
type MultimodalEntry struct {
	Modality    reqcommon.Modality
	Hash        string
	KwargsData  string
	MMMetadata  string
	Placeholder PlaceholderRange
}

// PlaceholderRange is the span of placeholder tokens for one multimodal entry
// in the tokenized prompt: Offset is the index of the first placeholder token
// and Length is the number of placeholder tokens. IsEmbed, when set, has Length
// entries marking which positions in the span take an embedding (vLLM's
// is_embed); nil means every position does.
type PlaceholderRange struct {
	Offset  int
	Length  int
	IsEmbed []bool
}

// ConnectionTokens returns the lowercase header names nominated by Connection.
func ConnectionTokens(headers http.Header) map[string]bool {
	vals := headers["Connection"]
	if len(vals) == 0 {
		return nil
	}

	var tokens map[string]bool
	for _, val := range vals {
		for token := range strings.SplitSeq(val, ",") {
			if token = strings.ToLower(textproto.TrimString(token)); token != "" {
				if tokens == nil {
					tokens = make(map[string]bool)
				}
				tokens[token] = true
			}
		}
	}
	return tokens
}
