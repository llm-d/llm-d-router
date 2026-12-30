/*
Copyright 2025 The llm-d Authors.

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

// Package routing contains routing constants and utilities shared between
// the EPP/Inference-Scheduler and the Routing Sidecar.
//
//revive:disable:var-naming
package routing

import (
	"net"
	"net/http"
	"net/url"
	"strconv"
	"strings"
)

const (
	// PrefillEndpointHeader is the header name used to indicate Prefill worker <ip:port>
	PrefillEndpointHeader = "x-llm-d-prefiller-host-port"

	// EncoderEndpointsHeader is the header name used to indicate Encoder workers <ip:port> list
	EncoderEndpointsHeader = "x-llm-d-encoder-hosts-ports"

	// DataParallelEndpointHeader is the header name used to indicate the worker <ip:port> for Data Parallel.
	// Superseded by native data parallel routing in Istio >= 1.28.1, so it keeps its
	// pre-convention name rather than gaining a second one to remove.
	DataParallelEndpointHeader = "x-data-parallel-host-port"

	// KVCachePrefillHeader is the header name used to indicate the prefill worker's
	// OffloadingConnector P2P tier <ip:port>, the peer a decoder pulls the prompt
	// KV from. EPP computes the port from the worker's data parallel rank. The
	// serving address the sidecar connects to stays on PrefillEndpointHeader. It
	// has no pre-convention alias.
	KVCachePrefillHeader = "x-llm-d-kv-cache-prefill-p2p-host-port"

	// KVCacheSourceHeader is the header name used to indicate the worker <ip:port>
	// holding the most cached prefix KV blocks for the request, with its
	// OffloadingConnector P2P tier port. The same peer travels in the body as
	// kv_transfer_params.remote_kv_source. It has no pre-convention alias.
	KVCacheSourceHeader = "x-llm-d-kv-cache-source-p2p-host-port"

	// DataParallelRankHeader names the vLLM data-parallel rank that serves the request,
	// for a model server that runs several ranks behind one port.
	DataParallelRankHeader = "x-data-parallel-rank"

	// DataParallelRankSpaceHeader declares the coordinate space ("local" or "global")
	// of the rank carried by DataParallelRankHeader.
	DataParallelRankSpaceHeader = "x-llm-d-data-parallel-rank-space"

	// PrefillDataParallelRankHeader carries the data-parallel rank of the Prefill worker
	// in PrefillEndpointHeader: on requests to the sidecar when the Prefill worker is a
	// rank endpoint (or port-per-rank with reportPrefillRank enabled), or NoDataParallelRank
	// when only the Decode worker is a rank endpoint; and on prefill responses to the
	// coordinator so it can set disagg_prefill_dp_rank on the decode request.
	PrefillDataParallelRankHeader = "x-llm-d-prefiller-data-parallel-rank"

	// PrefillDataParallelRankSpaceHeader declares the coordinate space ("local" or "global")
	// of the rank carried by PrefillDataParallelRankHeader.
	PrefillDataParallelRankSpaceHeader = "x-llm-d-prefiller-data-parallel-rank-space"

	// NoDataParallelRank tells the sidecar to remove DataParallelRankHeader from
	// the prefill request when only the decode worker is a rank endpoint.
	NoDataParallelRank = "none"

	// LegacyPrefillEndpointHeader is the pre-convention name of PrefillEndpointHeader.
	LegacyPrefillEndpointHeader = "x-prefiller-host-port"

	// LegacyEncoderEndpointsHeader is the pre-convention name of EncoderEndpointsHeader.
	LegacyEncoderEndpointsHeader = "x-encoder-hosts-ports"

	// InferencePoolAPIGroup is the InferencePool API group
	InferencePoolAPIGroup = "inference.networking.k8s.io"

	// PreferHeader is the standard HTTP "Prefer" header (RFC 7240). EPP
	// receives header keys lowercased.
	PreferHeader = "prefer"

	// PreferIfAvailable is the preference token the coordinator sets to mark a
	// request as a speculative early-decode attempt: route to a decode worker
	// only if its KV cache already covers the prompt (at least partially); otherwise EPP answers
	// 204 No Content so the coordinator continues the pipeline.
	PreferIfAvailable = "if-available"

	// EndpointPinHeader carries the worker <ip:port> a request must be scheduled
	// on. The endpoint-pin-screener keeps only that endpoint.
	EndpointPinHeader = "x-llm-d-pin-host-port"

	// FailedStageHeader is the response header the sidecar's disaggregated
	// handler sets on every response it writes, to the name of the stage that
	// failed (StageEncode, StagePrefill, or StageDecode). When no stage failed
	// it carries StageNonePrefilled if the prefill stage completed before the
	// response was written, and StageNone otherwise. The EPP reads it to charge
	// a failure to the endpoint that ran the failed stage: a prefill failure
	// reaches the EPP as the decode endpoint's response status, and without the
	// header it cannot be told apart from a decode failure. StageNonePrefilled
	// tells the EPP the prefill endpoint succeeded, which a successful response
	// alone does not: decode can answer before prefill runs or completes. Only
	// failures known before the response is written name their stage: prefill
	// and encode failures, the concurrent-dispatch decode abort, which writes
	// the response itself, and a decode that sends no response headers within
	// the sidecar's --decode-header-timeout. A decode failure observed after
	// the response is on the wire carries StageNone or StageNonePrefilled. A
	// sidecar that predates the header writes no header at all, which tells the
	// EPP it cannot attribute the status. StageUnattributed replaces the value
	// on a response written before the sidecar called the decoder with no stage
	// failed, on every response when the sidecar picked the decode data-parallel
	// rank (--moriio-write-mode with --moriio-dp-size above 1), and on a prefill
	// failure when it picked the prefill rank. A prefill on a rank the sidecar
	// picked reports StageNone when it completes. The sidecar drops any value
	// the model server set, so only the sidecar marks stages. The EPP charges
	// StageUnattributed, or a value it does not know, to no endpoint, and strips
	// the header before the response reaches the client. This comment and
	// docs/disaggregation.md are the contract; other mentions point here.
	FailedStageHeader = "x-llm-d-failed-stage"

	// Names of the disaggregated stages, used as the sidecar's stage labels and
	// as the values carried on FailedStageHeader. StageNone and
	// StageNonePrefilled are the values a response carries when no stage
	// failed.
	StageEncode        = "encode"
	StagePrefill       = "prefill"
	StageDecode        = "decode"
	StageNone          = "none"
	StageNonePrefilled = "none-prefilled"
	StageUnattributed  = "unattributed"
)

// IsTCPPort reports whether port is in 1-65535.
func IsTCPPort(port int) bool {
	return port >= 1 && port <= 65535
}

// ParseHostPort splits a trimmed host:port, reporting false when
// net.SplitHostPort rejects it, the host is empty, or the port is outside the
// TCP range.
func ParseHostPort(value string) (string, int, bool) {
	host, portStr, err := net.SplitHostPort(strings.TrimSpace(value))
	if err != nil || host == "" {
		return "", 0, false
	}
	port, err := strconv.Atoi(portStr)
	if err != nil || !IsTCPPort(port) {
		return "", 0, false
	}
	return host, port, true
}

// RankPort returns the port data parallel rank listens on when rank 0 listens
// on base, and false when rank is negative or the sum is not a TCP port.
func RankPort(base, rank int) (int, bool) {
	port := base + rank
	return port, rank >= 0 && IsTCPPort(port)
}

// DataParallelRankSpace identifies the coordinate space of a data-parallel rank
// carried by DataParallelRankHeader or PrefillDataParallelRankHeader.
type DataParallelRankSpace string

const (
	// DataParallelRankSpaceLocal indicates pod-local ranks [0, data_parallel_size_local),
	// assigned when the EPP starts every pod at rank 0 (no start-rank label).
	DataParallelRankSpaceLocal DataParallelRankSpace = "local"

	// DataParallelRankSpaceGlobal indicates group-wide global ranks [startRank, startRank+N),
	// assigned when the EPP derives startRank from a start-rank label or explicit global config.
	DataParallelRankSpaceGlobal DataParallelRankSpace = "global"
)

// ParseDataParallelRankSpace parses a trimmed, case-insensitive rank space token.
func ParseDataParallelRankSpace(raw string) (DataParallelRankSpace, bool) {
	switch strings.ToLower(strings.TrimSpace(raw)) {
	case string(DataParallelRankSpaceLocal):
		return DataParallelRankSpaceLocal, true
	case string(DataParallelRankSpaceGlobal):
		return DataParallelRankSpaceGlobal, true
	default:
		return "", false
	}
}

// ParseDataParallelRank parses a non-negative integer data-parallel rank from
// raw after trimming whitespace. It returns (0, false) for empty, negative,
// non-integer, or NoDataParallelRank values.
func ParseDataParallelRank(raw string) (int, bool) {
	n, err := strconv.Atoi(strings.TrimSpace(raw))
	if err != nil || n < 0 {
		return 0, false
	}
	return n, true
}

// StripScheme removes the scheme from an endpoint URL, returning host:port.
// This is useful for gRPC clients that expect host:port format only.
func StripScheme(endpoint string) string {
	u, err := url.Parse(endpoint)
	if err != nil || u.Host == "" {
		return endpoint // not a valid URL, return as-is
	}
	return u.Host
}

// ExtractHost returns the host portion of a host:port endpoint string,
// stripping a leading http:// or https:// scheme when present. When
// hostWithPort has no port, the scheme-stripped input is returned as-is.
func ExtractHost(hostWithPort string) string {
	if after, ok := strings.CutPrefix(hostWithPort, "http://"); ok {
		hostWithPort = after
	} else if after, ok := strings.CutPrefix(hostWithPort, "https://"); ok {
		hostWithPort = after
	}
	host, _, err := net.SplitHostPort(hostWithPort)
	if err != nil {
		return hostWithPort
	}
	return host
}

// HasPreference reports whether the request headers carry the given Prefer
// token.
//
// Per RFC 7240 the Prefer header value is a comma-separated list of
// preferences. Each preference is a token with an optional "=" value and
// optional ";"-delimited parameters. This function matches the token
// case-insensitively, ignoring whitespace around both the parsed token and
// want, the value, parameters, and any other tokens that may appear alongside
// it. For example, "return=minimal" matches the token "return". A want that is
// empty or only whitespace always returns false. Quoted-string values that
// contain "," or ";" are not supported.
func HasPreference(headers map[string]string, want string) bool {
	prefer := headers[PreferHeader]
	want = strings.TrimSpace(want)
	if prefer == "" || want == "" {
		return false
	}
	for pref := range strings.SplitSeq(prefer, ",") {
		token, _, _ := strings.Cut(pref, ";")
		token, _, _ = strings.Cut(token, "=")
		if strings.EqualFold(strings.TrimSpace(token), want) {
			return true
		}
	}
	return false
}

// IsConditionalDecode reports whether the request headers carry the
// "Prefer: if-available" preference (see PreferIfAvailable for semantics).
func IsConditionalDecode(headers map[string]string) bool {
	return HasPreference(headers, PreferIfAvailable)
}

// LegacyKVCacheSourceHeaders are the retired names of KVCacheSourceHeader, from
// when it carried the source worker's serving <ip:port>. No component sets or
// reads them.
var LegacyKVCacheSourceHeaders = []string{"x-llm-d-kv-cache-source-host-port", "x-kv-cache-source-host-port"}

// headerAliases maps each disaggregation header to its pre-convention name. EPP
// writes both spellings with the same value, so a sidecar that predates the
// rename still routes. Moving an entry from here to retiredNames retires its
// old name: EPP stops writing it and the sidecar stops reading it, while both
// keep stripping it. Do that once no supported EPP emits the old name.
var headerAliases = map[string]string{
	PrefillEndpointHeader:  LegacyPrefillEndpointHeader,
	EncoderEndpointsHeader: LegacyEncoderEndpointsHeader,
}

// retiredNames maps a disaggregation header to names it no longer travels
// under. They are stripped wherever the header is stripped, so a client value
// cannot reach a sidecar that still reads them, and are never written or read.
var retiredNames = map[string][]string{
	KVCacheSourceHeader: LegacyKVCacheSourceHeaders,
}

// HeaderNames returns each name followed by its deprecated alias, if it has
// one: the spellings EPP writes and the sidecar reads.
func HeaderNames(names ...string) []string {
	headers := make([]string, 0, 2*len(names))
	for _, name := range names {
		headers = append(headers, name)
		if alias, ok := headerAliases[name]; ok {
			headers = append(headers, alias)
		}
	}
	return headers
}

// AllHeaderNames returns HeaderNames plus each name's retired names: every
// spelling a strip covers.
func AllHeaderNames(names ...string) []string {
	headers := HeaderNames(names...)
	for _, name := range names {
		headers = append(headers, retiredNames[name]...)
	}
	return headers
}

// SetRoutingHeader records value under name and its deprecated alias.
func SetRoutingHeader(headers map[string]string, name, value string) {
	for _, n := range HeaderNames(name) {
		headers[n] = value
	}
}

// DeleteRoutingHeader drops every spelling of name, so a client-supplied value
// cannot survive under any of them.
func DeleteRoutingHeader(headers map[string]string, name string) {
	for _, n := range AllHeaderNames(name) {
		delete(headers, n)
	}
}

// trustOrder returns the spellings of name in the order their values are
// trusted: the deprecated alias first, deliberately against the usual
// preference for the current name. Sanitization was deployed under the old
// name, so every supported EPP strips a client-supplied alias on ingress, while
// one that predates the rename forwards the canonical name untouched. Preferring
// the alias keeps a client-supplied canonical value from overriding the target
// such an EPP chose (#3087). An upgraded EPP writes both spellings with the same
// value, so the order changes nothing once EPP is upgraded.
func trustOrder(name string) []string {
	if alias, ok := headerAliases[name]; ok {
		return []string{alias, name}
	}
	return []string{name}
}

// TakeRoutingHeaderValues returns the values of name, preferring its deprecated
// alias (see trustOrder), and removes every spelling from h. Taking and removing
// in one step keeps a request from reaching a worker with a routing header still
// on it.
func TakeRoutingHeaderValues(h http.Header, name string) []string {
	var values []string
	for _, n := range trustOrder(name) {
		if len(values) == 0 {
			values = h.Values(n)
		}
	}

	for _, n := range AllHeaderNames(name) {
		h.Del(n)
	}
	return values
}

// TakeRoutingHeaderValue is TakeRoutingHeaderValues for a single-valued header.
func TakeRoutingHeaderValue(h http.Header, name string) string {
	values := TakeRoutingHeaderValues(h, name)
	if len(values) == 0 {
		return ""
	}
	return values[0]
}
