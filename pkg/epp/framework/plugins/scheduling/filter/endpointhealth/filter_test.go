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

package endpointhealth

import (
	"context"
	"encoding/json"
	"maps"
	"net"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/go-logr/logr"
	"github.com/go-logr/logr/funcr"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	k8stypes "k8s.io/apimachinery/pkg/types"
	"sigs.k8s.io/controller-runtime/pkg/log"

	"github.com/llm-d/llm-d-router/pkg/common/grpc/grpcframe"
	reqcommon "github.com/llm-d/llm-d-router/pkg/common/request"
	"github.com/llm-d/llm-d-router/pkg/common/routing"
	"github.com/llm-d/llm-d-router/pkg/epp/datalayer"
	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	fwkplugin "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	fwkrh "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/requesthandling"
	fwksched "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
	sourcemetrics "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/source/metrics"
	"github.com/llm-d/llm-d-router/pkg/epp/metadata"
)

var epoch = time.Date(2026, 10, 11, 18, 30, 44, 0, time.UTC)

// testClock is a manually advanced time source.
type testClock struct{ t time.Time }

func (c *testClock) now() time.Time          { return c.t }
func (c *testClock) advance(d time.Duration) { c.t = c.t.Add(d) }

func id(name string) fwkdl.ID {
	return k8stypes.NamespacedName{Name: name, Namespace: "default"}
}

// endpoint returns a candidate whose metrics-data-source failure run is status.
func endpoint(name string, status *fwkdl.PollStatus) fwksched.Endpoint {
	attrs := fwkdl.NewAttributes()
	if status != nil {
		attrs.Put(fwkdl.PollStatusDataKey(sourcemetrics.MetricsDataSourceType), status)
	}
	return fwksched.NewEndpoint(&fwkdl.EndpointMetadata{ID: id(name)}, fwkdl.NewMetrics(), attrs)
}

// endpointAt returns a candidate without a poll status, served at address.
func endpointAt(name, address string) fwksched.Endpoint {
	return fwksched.NewEndpoint(&fwkdl.EndpointMetadata{ID: id(name), Address: address, Port: "8000"},
		fwkdl.NewMetrics(), fwkdl.NewAttributes())
}

// failFrom delivers a 502 response to a request whose target endpoint is name
// at address. served is the endpoint the proxy reports it sent the request to,
// or empty when the proxy reports none.
func failFrom(f *EndpointHealthFilter, name, address, served string) {
	var reqMetadata map[string]any
	if served != "" {
		reqMetadata = map[string]any{metadata.DestinationEndpointNamespace: map[string]any{
			metadata.DestinationEndpointServedKey: served,
		}}
	}
	f.ResponseHeader(context.Background(), nil,
		&fwkrh.Response{Headers: map[string]string{reqcommon.PseudoHeaderStatus: "502"}, ReqMetadata: reqMetadata},
		&fwkdl.EndpointMetadata{ID: id(name), Address: address, Port: "8000"})
}

// hostPort returns the endpoint's address in the host:port form the proxy
// reports the endpoint that served a request in.
func hostPort(md *fwkdl.EndpointMetadata) string {
	return net.JoinHostPort(md.GetIPAddress(), md.GetPort())
}

func failing(count int, since time.Time) *fwkdl.PollStatus {
	return &fwkdl.PollStatus{ConsecutiveFailures: count, FailingSince: since}
}

func names(endpoints []fwksched.Endpoint) []string {
	out := make([]string, 0, len(endpoints))
	for _, ep := range endpoints {
		out = append(out, ep.GetMetadata().ID.Name)
	}
	return out
}

func newTestFilter(t *testing.T, params parameters) (*EndpointHealthFilter, *testClock) {
	t.Helper()
	resetMetrics()
	t.Cleanup(resetMetrics)
	f, err := NewEndpointHealthFilter("health", params)
	require.NoError(t, err)
	clock := &testClock{t: epoch}
	f.now = clock.now
	return f, clock
}

func respond(f *EndpointHealthFilter, name string, status string) {
	f.ResponseHeader(context.Background(), nil,
		&fwkrh.Response{Headers: map[string]string{reqcommon.PseudoHeaderStatus: status}},
		&fwkdl.EndpointMetadata{ID: id(name)})
}

func intPtr(v int) *int { return &v }

// uncapped lifts the ejection cap for the two-endpoint PD tests: with the
// default cap, ejecting one endpoint blocks the other, so a check that the
// other endpoint stays healthy would pass whatever it was charged.
var uncapped = intPtr(100)

// pdRequest returns a request whose scheduling picked decode as the primary
// target and prefill as the prefill target, named on the prefill routing
// header the way the disagg profile handler sets it.
func pdRequest(decode, prefill *fwkdl.EndpointMetadata) *fwksched.InferenceRequest {
	decodeEndpoint := fwksched.NewEndpoint(decode, fwkdl.NewMetrics(), fwkdl.NewAttributes())
	prefillEndpoint := fwksched.NewEndpoint(prefill, fwkdl.NewMetrics(), fwkdl.NewAttributes())
	request := &fwksched.InferenceRequest{Headers: map[string]string{}}
	routing.SetRoutingHeader(request.Headers, routing.PrefillEndpointHeader, hostPort(prefill))
	request.SchedulingResult = &fwksched.SchedulingResult{
		PrimaryProfileName: "decode",
		ProfileResults: map[string]*fwksched.ProfileRunResult{
			"decode":  {TargetEndpoints: []fwksched.Endpoint{decodeEndpoint}},
			"prefill": {TargetEndpoints: []fwksched.Endpoint{prefillEndpoint}},
		},
	}
	return request
}

// pdRespond delivers a response for a P/D request: target is the decode
// endpoint the EPP picked, and stage is the failed stage marked on the
// response, or empty when the response marks none.
func pdRespond(f *EndpointHealthFilter, request *fwksched.InferenceRequest,
	target *fwkdl.EndpointMetadata, status, stage string) {
	headers := map[string]string{reqcommon.PseudoHeaderStatus: status}
	if stage != "" {
		headers[routing.FailedStageHeader] = stage
	}
	f.ResponseHeader(context.Background(), request, &fwkrh.Response{Headers: headers}, target)
}

// TestPrefillFailureChargesPrefillEndpoint covers a failed prefill relayed by
// the decode endpoint: the marker names the prefill stage, so the failure run
// is charged to the prefill endpoint and the decode endpoint stays healthy.
func TestPrefillFailureChargesPrefillEndpoint(t *testing.T) {
	f, _ := newTestFilter(t, parameters{ResponseFailureThreshold: intPtr(3), MaxEjectionPercent: uncapped})
	decode := &fwkdl.EndpointMetadata{ID: id("decode"), Address: "10.0.0.1", Port: "8000"}
	prefill := &fwkdl.EndpointMetadata{ID: id("prefill"), Address: "10.0.0.2", Port: "8000"}
	request := pdRequest(decode, prefill)
	candidates := []fwksched.Endpoint{endpointAt("decode", "10.0.0.1"), endpointAt("prefill", "10.0.0.2")}

	for range 2 {
		pdRespond(f, request, decode, "503", routing.StagePrefill)
	}
	require.Equal(t, []string{"decode", "prefill"}, names(f.Filter(context.Background(), nil, candidates)),
		"two failures are below the threshold")

	pdRespond(f, request, decode, "503", routing.StagePrefill)
	assert.Equal(t, []string{"decode"}, names(f.Filter(context.Background(), nil, candidates)),
		"the third failure ejects the prefill endpoint, and the decode endpoint stays healthy")
}

// TestUnmarkedFailureOnPrefilledRequestChargesNoEndpoint covers a sidecar that
// predates the failed-stage header, which writes no marker: a failed response
// for a request that ran prefill is charged to no endpoint, because the status
// can be either stage's.
func TestUnmarkedFailureOnPrefilledRequestChargesNoEndpoint(t *testing.T) {
	f, _ := newTestFilter(t, parameters{})
	decode := &fwkdl.EndpointMetadata{ID: id("decode"), Address: "10.0.0.1", Port: "8000"}
	prefill := &fwkdl.EndpointMetadata{ID: id("prefill"), Address: "10.0.0.2", Port: "8000"}
	request := pdRequest(decode, prefill)
	candidates := []fwksched.Endpoint{endpointAt("decode", "10.0.0.1"), endpointAt("prefill", "10.0.0.2")}

	for range 10 {
		pdRespond(f, request, decode, "503", "")
	}
	assert.Equal(t, []string{"decode", "prefill"}, names(f.Filter(context.Background(), nil, candidates)))
}

// TestEncodeFailureChargesNoEndpoint covers a stage marker the filter cannot
// attribute to one endpoint.
func TestEncodeFailureChargesNoEndpoint(t *testing.T) {
	f, _ := newTestFilter(t, parameters{})
	decode := &fwkdl.EndpointMetadata{ID: id("decode"), Address: "10.0.0.1", Port: "8000"}
	prefill := &fwkdl.EndpointMetadata{ID: id("prefill"), Address: "10.0.0.2", Port: "8000"}
	request := pdRequest(decode, prefill)
	candidates := []fwksched.Endpoint{endpointAt("decode", "10.0.0.1"), endpointAt("prefill", "10.0.0.2")}

	for range 10 {
		pdRespond(f, request, decode, "503", routing.StageEncode)
	}
	assert.Equal(t, []string{"decode", "prefill"}, names(f.Filter(context.Background(), nil, candidates)))
}

// TestUnattributedResponseLeavesFailureRuns covers a response that says nothing
// about the endpoints the EPP picked: a failure is charged to neither, and a
// success does not reset their failure runs.
func TestUnattributedResponseLeavesFailureRuns(t *testing.T) {
	for charged, stage := range map[string]string{"prefill": routing.StagePrefill, "decode": routing.StageNone} {
		t.Run(charged, func(t *testing.T) {
			f, _ := newTestFilter(t, parameters{ResponseFailureThreshold: intPtr(3), MaxEjectionPercent: uncapped})
			decode := &fwkdl.EndpointMetadata{ID: id("decode"), Address: "10.0.0.1", Port: "8000"}
			prefill := &fwkdl.EndpointMetadata{ID: id("prefill"), Address: "10.0.0.2", Port: "8000"}
			request := pdRequest(decode, prefill)
			candidates := []fwksched.Endpoint{endpointAt("decode", "10.0.0.1"), endpointAt("prefill", "10.0.0.2")}

			for range 2 {
				pdRespond(f, request, decode, "503", stage)
			}
			for range 10 {
				pdRespond(f, request, decode, "502", routing.StageUnattributed)
			}
			require.Equal(t, []string{"decode", "prefill"}, names(f.Filter(context.Background(), nil, candidates)))

			pdRespond(f, request, decode, "200", routing.StageUnattributed)
			pdRespond(f, request, decode, "503", stage)
			assert.NotContains(t, names(f.Filter(context.Background(), nil, candidates)), charged)
		})
	}
}

// TestDisaggregatedSuccessChargesDecodeEndpoint covers a successful response
// for a request that ran prefill: it resets the decode endpoint's failure run,
// as a decode-only success does. Marked StageNone, it does not reset the
// prefill endpoint's, because the prefill stage did not complete before the
// response: shared-storage decode-first and concurrent dispatch can answer
// before prefill.
func TestDisaggregatedSuccessChargesDecodeEndpoint(t *testing.T) {
	f, clock := newTestFilter(t, parameters{})
	decode := &fwkdl.EndpointMetadata{ID: id("decode"), Address: "10.0.0.1", Port: "8000"}
	prefill := &fwkdl.EndpointMetadata{ID: id("prefill"), Address: "10.0.0.2", Port: "8000"}
	request := pdRequest(decode, prefill)
	candidates := []fwksched.Endpoint{endpointAt("decode", "10.0.0.1"), endpointAt("prefill", "10.0.0.2")}

	for range 4 {
		failFrom(f, "decode", "10.0.0.1", "")
	}
	pdRespond(f, request, decode, "200", "")
	for range 4 {
		failFrom(f, "decode", "10.0.0.1", "")
	}
	require.Equal(t, []string{"decode", "prefill"}, names(f.Filter(context.Background(), nil, candidates)),
		"the success reset the decode endpoint's failure run")

	failFrom(f, "decode", "10.0.0.1", "")
	assert.Equal(t, []string{"prefill"}, names(f.Filter(context.Background(), nil, candidates)),
		"the run continues from zero after the reset")

	// Let the decode endpoint's ejection expire before the prefill sequence.
	clock.advance(31 * time.Second)
	require.Equal(t, []string{"decode", "prefill"}, names(f.Filter(context.Background(), nil, candidates)),
		"the decode endpoint's ejection expired")

	for range 4 {
		pdRespond(f, request, decode, "503", routing.StagePrefill)
	}
	for range 10 {
		pdRespond(f, request, decode, "200", routing.StageNone)
	}
	pdRespond(f, request, decode, "503", routing.StagePrefill)
	assert.Equal(t, []string{"decode"}, names(f.Filter(context.Background(), nil, candidates)),
		"StageNone successes do not reset the prefill endpoint's failure run")
}

// TestPrefilledSuccessResetsPrefillRun covers a response marked
// StageNonePrefilled: the prefill stage completed, so the prefill endpoint's
// failure run resets, as a success resets the decode endpoint's.
func TestPrefilledSuccessResetsPrefillRun(t *testing.T) {
	f, _ := newTestFilter(t, parameters{})
	decode := &fwkdl.EndpointMetadata{ID: id("decode"), Address: "10.0.0.1", Port: "8000"}
	prefill := &fwkdl.EndpointMetadata{ID: id("prefill"), Address: "10.0.0.2", Port: "8000"}
	request := pdRequest(decode, prefill)
	candidates := []fwksched.Endpoint{endpointAt("decode", "10.0.0.1"), endpointAt("prefill", "10.0.0.2")}

	for range 4 {
		pdRespond(f, request, decode, "503", routing.StagePrefill)
	}
	pdRespond(f, request, decode, "200", routing.StageNonePrefilled)
	for range 4 {
		pdRespond(f, request, decode, "503", routing.StagePrefill)
	}
	require.Equal(t, []string{"decode", "prefill"}, names(f.Filter(context.Background(), nil, candidates)),
		"the completed prefill reset the prefill endpoint's failure run")

	pdRespond(f, request, decode, "503", routing.StagePrefill)
	assert.Equal(t, []string{"decode"}, names(f.Filter(context.Background(), nil, candidates)),
		"the run continues from zero after the reset")
}

// TestPrefilledSuccessResetsPrefillBackoff covers the ejection backoff of a
// prefill endpoint: each ejection without a completed prefill in between lasts
// longer, and a completed prefill resets it.
func TestPrefilledSuccessResetsPrefillBackoff(t *testing.T) {
	f, clock := newTestFilter(t, parameters{
		EjectionDuration:    durationPtr(time.Minute),
		MaxEjectionDuration: durationPtr(5 * time.Minute),
	})
	decode := &fwkdl.EndpointMetadata{ID: id("decode"), Address: "10.0.0.1", Port: "8000"}
	prefill := &fwkdl.EndpointMetadata{ID: id("prefill"), Address: "10.0.0.2", Port: "8000"}
	request := pdRequest(decode, prefill)
	candidates := []fwksched.Endpoint{endpointAt("decode", "10.0.0.1"), endpointAt("prefill", "10.0.0.2")}
	excludedFor := func() time.Duration {
		t.Helper()
		for range 5 {
			pdRespond(f, request, decode, "503", routing.StagePrefill)
		}
		start := clock.now()
		for len(f.Filter(context.Background(), nil, candidates)) < len(candidates) {
			clock.advance(time.Second)
		}
		return clock.now().Sub(start)
	}

	assert.Equal(t, time.Minute, excludedFor())
	assert.Equal(t, 2*time.Minute, excludedFor(), "StageNone successes in between keep the backoff")

	pdRespond(f, request, decode, "200", routing.StageNone)
	assert.Equal(t, 3*time.Minute, excludedFor(), "a StageNone success does not reset the backoff")

	pdRespond(f, request, decode, "200", routing.StageNonePrefilled)
	assert.Equal(t, time.Minute, excludedFor(), "a completed prefill resets the backoff")
}

// TestPrefilledDecodeFailureChargesBothEndpoints covers a decode failure the
// sidecar learned of after writing the response, on a request whose prefill
// completed: the failure is charged to the decode endpoint, and the prefill
// endpoint's failure run still resets.
func TestPrefilledDecodeFailureChargesBothEndpoints(t *testing.T) {
	f, _ := newTestFilter(t, parameters{MaxEjectionPercent: uncapped})
	decode := &fwkdl.EndpointMetadata{ID: id("decode"), Address: "10.0.0.1", Port: "8000"}
	prefill := &fwkdl.EndpointMetadata{ID: id("prefill"), Address: "10.0.0.2", Port: "8000"}
	request := pdRequest(decode, prefill)
	candidates := []fwksched.Endpoint{endpointAt("decode", "10.0.0.1"), endpointAt("prefill", "10.0.0.2")}

	for range 4 {
		pdRespond(f, request, decode, "503", routing.StagePrefill)
	}
	for range 5 {
		pdRespond(f, request, decode, "503", routing.StageNonePrefilled)
	}
	assert.Equal(t, []string{"prefill"}, names(f.Filter(context.Background(), nil, candidates)),
		"the decode endpoint is ejected")

	pdRespond(f, request, decode, "503", routing.StagePrefill)
	assert.Equal(t, []string{"prefill"}, names(f.Filter(context.Background(), nil, candidates)),
		"the completed prefills reset the prefill endpoint's run, so one more failure does not eject it")
}

// TestNoneMarkerChargesDecodeEndpoint covers a failed response that carries the
// no-stage marker from a sidecar that marks every response: with prefill and
// encode failures always marked, an unmarked-by-stage failure is the decode
// endpoint's, so it is charged to the picked endpoint.
func TestNoneMarkerChargesDecodeEndpoint(t *testing.T) {
	f, _ := newTestFilter(t, parameters{MaxEjectionPercent: uncapped})
	decode := &fwkdl.EndpointMetadata{ID: id("decode"), Address: "10.0.0.1", Port: "8000"}
	prefill := &fwkdl.EndpointMetadata{ID: id("prefill"), Address: "10.0.0.2", Port: "8000"}
	request := pdRequest(decode, prefill)
	candidates := []fwksched.Endpoint{endpointAt("decode", "10.0.0.1"), endpointAt("prefill", "10.0.0.2")}

	for range 5 {
		pdRespond(f, request, decode, "502", routing.StageNone)
	}
	assert.Equal(t, []string{"prefill"}, names(f.Filter(context.Background(), nil, candidates)),
		"the decode endpoint is ejected and the prefill endpoint stays healthy")
}

// TestDecodeStageMarkerChargesDecodeEndpoint covers a decode failure the sidecar
// marked, which the concurrent-dispatch decode abort and the decode header
// timeout produce: it is charged to the picked endpoint like an unmarked decode
// failure.
func TestDecodeStageMarkerChargesDecodeEndpoint(t *testing.T) {
	f, _ := newTestFilter(t, parameters{MaxEjectionPercent: uncapped})
	decode := &fwkdl.EndpointMetadata{ID: id("decode"), Address: "10.0.0.1", Port: "8000"}
	prefill := &fwkdl.EndpointMetadata{ID: id("prefill"), Address: "10.0.0.2", Port: "8000"}
	request := pdRequest(decode, prefill)
	candidates := []fwksched.Endpoint{endpointAt("decode", "10.0.0.1"), endpointAt("prefill", "10.0.0.2")}

	for range 5 {
		pdRespond(f, request, decode, "502", routing.StageDecode)
	}
	assert.Equal(t, []string{"prefill"}, names(f.Filter(context.Background(), nil, candidates)))
}

// TestMarkedResponseOutsideFailureCodesResetsNothing covers a marked response
// whose status is outside responseFailureCodes (other than a prefill 504
// timeout): it is neither a failure nor a reset for any endpoint.
func TestMarkedResponseOutsideFailureCodesResetsNothing(t *testing.T) {
	f, _ := newTestFilter(t, parameters{})
	decode := &fwkdl.EndpointMetadata{ID: id("decode"), Address: "10.0.0.1", Port: "8000"}
	prefill := &fwkdl.EndpointMetadata{ID: id("prefill"), Address: "10.0.0.2", Port: "8000"}
	request := pdRequest(decode, prefill)
	candidates := []fwksched.Endpoint{endpointAt("decode", "10.0.0.1"), endpointAt("prefill", "10.0.0.2")}

	for range 10 {
		pdRespond(f, request, decode, "500", routing.StagePrefill)
	}
	require.Equal(t, []string{"decode", "prefill"}, names(f.Filter(context.Background(), nil, candidates)),
		"a status outside the failure codes ejects no endpoint")

	for range 4 {
		pdRespond(f, request, decode, "503", routing.StagePrefill)
	}
	for range 10 {
		pdRespond(f, request, decode, "500", routing.StagePrefill)
	}
	pdRespond(f, request, decode, "503", routing.StagePrefill)
	assert.Equal(t, []string{"decode"}, names(f.Filter(context.Background(), nil, candidates)),
		"a status outside the failure codes does not reset the failure run")
}

// TestPrefillTimeoutChargesPrefillEndpoint covers a 504 response attributed to
// the prefill stage: it charges and ejects the prefill endpoint even when 504
// is outside responseFailureCodes, while non-PD 504s and 504s that name no
// failed stage still follow responseFailureCodes.
func TestPrefillTimeoutChargesPrefillEndpoint(t *testing.T) {
	f, _ := newTestFilter(t, parameters{ResponseFailureThreshold: intPtr(3), MaxEjectionPercent: uncapped})
	decode := &fwkdl.EndpointMetadata{ID: id("decode"), Address: "10.0.0.1", Port: "8000"}
	prefill := &fwkdl.EndpointMetadata{ID: id("prefill"), Address: "10.0.0.2", Port: "8000"}
	request := pdRequest(decode, prefill)
	candidates := []fwksched.Endpoint{endpointAt("decode", "10.0.0.1"), endpointAt("prefill", "10.0.0.2")}

	for range 5 {
		f.ResponseHeader(t.Context(), nil,
			&fwkrh.Response{Headers: map[string]string{reqcommon.PseudoHeaderStatus: "504"}}, decode)
	}
	require.Equal(t, []string{"decode", "prefill"}, names(f.Filter(t.Context(), nil, candidates)),
		"non-PD 504s do not eject when 504 is outside responseFailureCodes")
	require.InDelta(t, 0, counterValue(t, ejections, "health", reasonResponse), 0)

	for _, stage := range []string{routing.StageNone, routing.StageNonePrefilled} {
		for range 5 {
			pdRespond(f, request, decode, "504", stage)
		}
		require.Equal(t, []string{"decode", "prefill"}, names(f.Filter(t.Context(), nil, candidates)),
			"stage %q 504s do not eject when 504 is outside responseFailureCodes", stage)
		require.InDelta(t, 0, counterValue(t, ejections, "health", reasonResponse), 0)
	}

	for range 2 {
		pdRespond(f, request, decode, "504", routing.StagePrefill)
	}
	require.Equal(t, []string{"decode", "prefill"}, names(f.Filter(t.Context(), nil, candidates)),
		"two prefill timeouts are below the threshold")

	pdRespond(f, request, decode, "504", routing.StagePrefill)
	assert.Equal(t, []string{"decode"}, names(f.Filter(t.Context(), nil, candidates)),
		"the third prefill 504 ejects the prefill endpoint while decode stays healthy")
	assert.InDelta(t, 1, counterValue(t, ejections, "health", reasonResponse), 0)
}

// TestDecodeTimeoutChargesDecodeEndpoint covers a 504 response attributed to
// the decode stage, which the sidecar answers when the decoder sends no
// response headers in time: it charges and ejects the decode endpoint even when
// 504 is outside responseFailureCodes.
func TestDecodeTimeoutChargesDecodeEndpoint(t *testing.T) {
	f, _ := newTestFilter(t, parameters{ResponseFailureThreshold: intPtr(3)})
	decode := &fwkdl.EndpointMetadata{ID: id("decode"), Address: "10.0.0.1", Port: "8000"}
	prefill := &fwkdl.EndpointMetadata{ID: id("prefill"), Address: "10.0.0.2", Port: "8000"}
	request := pdRequest(decode, prefill)
	candidates := []fwksched.Endpoint{endpointAt("decode", "10.0.0.1"), endpointAt("prefill", "10.0.0.2")}

	for range 2 {
		pdRespond(f, request, decode, "504", routing.StageDecode)
	}
	require.Equal(t, []string{"decode", "prefill"}, names(f.Filter(t.Context(), nil, candidates)),
		"two decode timeouts are below the threshold")

	pdRespond(f, request, decode, "504", routing.StageDecode)
	assert.Equal(t, []string{"prefill"}, names(f.Filter(t.Context(), nil, candidates)),
		"the third decode 504 ejects the decode endpoint while prefill stays healthy")
	assert.InDelta(t, 1, counterValue(t, ejections, "health", reasonResponse), 0)
}

// TestMarkerIgnoredWithoutDisaggregatedStage covers a pool without the sidecar,
// where a model-server-set marker reaches the EPP untouched: the marker is
// ignored and the failure charges the picked endpoint.
func TestMarkerIgnoredWithoutDisaggregatedStage(t *testing.T) {
	f, _ := newTestFilter(t, parameters{})
	decode := &fwkdl.EndpointMetadata{ID: id("decode"), Address: "10.0.0.1", Port: "8000"}
	// A request with a scheduling result but no prefill or encoder target.
	request := &fwksched.InferenceRequest{Headers: map[string]string{}}
	request.SchedulingResult = &fwksched.SchedulingResult{
		PrimaryProfileName: "decode",
		ProfileResults: map[string]*fwksched.ProfileRunResult{
			"decode": {TargetEndpoints: []fwksched.Endpoint{
				fwksched.NewEndpoint(decode, fwkdl.NewMetrics(), fwkdl.NewAttributes()),
			}},
		},
	}
	candidates := []fwksched.Endpoint{endpointAt("decode", "10.0.0.1")}

	for _, stage := range []string{routing.StagePrefill, routing.StageEncode, routing.StageDecode} {
		for range 5 {
			pdRespond(f, request, decode, "503", stage)
		}
	}
	// The only candidate is ejected, so fail-open keeps it; the ejection
	// counter is the observable.
	assert.Equal(t, []string{"decode"}, names(f.Filter(context.Background(), nil, candidates)))
	assert.InDelta(t, 1, counterValue(t, ejections, "health", reasonResponse), 0,
		"markers on a request that ran no disaggregated stage are ignored")
}

// TestPrefillMarkerWithoutMatchingEndpoint covers a prefill marker whose
// address matches no scheduled endpoint, such as a prefill pod that left the
// pool: no endpoint is charged.
func TestPrefillMarkerWithoutMatchingEndpoint(t *testing.T) {
	f, _ := newTestFilter(t, parameters{ResponseFailureThreshold: intPtr(1)})
	decode := &fwkdl.EndpointMetadata{ID: id("decode"), Address: "10.0.0.1", Port: "8000"}
	prefill := &fwkdl.EndpointMetadata{ID: id("prefill"), Address: "10.0.0.2", Port: "8000"}
	request := pdRequest(decode, prefill)
	request.Headers[routing.PrefillEndpointHeader] = "10.0.0.9:8000"
	candidates := []fwksched.Endpoint{endpointAt("decode", "10.0.0.1"), endpointAt("prefill", "10.0.0.2")}

	pdRespond(f, request, decode, "503", routing.StagePrefill)
	assert.Equal(t, []string{"decode", "prefill"}, names(f.Filter(context.Background(), nil, candidates)))
}

// TestMixedRoleCandidates covers the filter running before a role filter, on
// candidates of both roles: a healthy candidate of one role keeps fail-open
// from rescuing an ejected endpoint of the other role. This is why a
// disaggregated profile narrows the candidates by role before this filter.
func TestMixedRoleCandidates(t *testing.T) {
	f, _ := newTestFilter(t, parameters{})
	for range 5 {
		failFrom(f, "decode", "10.0.0.1", "")
	}
	candidates := []fwksched.Endpoint{endpointAt("prefill", "10.0.0.2"), endpointAt("decode", "10.0.0.1")}

	assert.Equal(t, []string{"prefill"}, names(f.Filter(context.Background(), nil, candidates)))
}

func TestFactory(t *testing.T) {
	tests := []struct {
		name    string
		params  string
		wantErr string
		want    config
	}{
		{
			name:   "defaults",
			params: `{}`,
			want: config{
				pollSource:               sourcemetrics.MetricsDataSourceType,
				pollFailureThreshold:     3,
				pollFailureDuration:      10 * time.Second,
				responseFailureThreshold: 5,
				responseFailureCodes:     map[int]struct{}{502: {}, 503: {}},
				ejectionDuration:         30 * time.Second,
				maxEjectionDuration:      5 * time.Minute,
				maxEjectionPercent:       10,
				stallMinRequests:         2,
			},
		},
		{
			name: "all parameters",
			params: `{"pollSource": "vllm-metrics", "pollFailureThreshold": 5, "pollFailureDuration": "30s",
				"responseFailureThreshold": 2, "responseFailureCodes": [500, 502],
				"ejectionDuration": "1m", "maxEjectionDuration": "10m", "maxEjectionPercent": 34,
				"stallDuration": "5s", "stallMinRequests": 3}`,
			want: config{
				pollSource:               "vllm-metrics",
				pollFailureThreshold:     5,
				pollFailureDuration:      30 * time.Second,
				responseFailureThreshold: 2,
				responseFailureCodes:     map[int]struct{}{500: {}, 502: {}},
				ejectionDuration:         time.Minute,
				maxEjectionDuration:      10 * time.Minute,
				maxEjectionPercent:       34,
				stallDuration:            5 * time.Second,
				stallMinRequests:         3,
			},
		},
		{
			name:   "response health disabled skips ejection validation",
			params: `{"responseFailureThreshold": 0, "ejectionDuration": "0s"}`,
			want: config{
				pollSource:           sourcemetrics.MetricsDataSourceType,
				pollFailureThreshold: 3,
				pollFailureDuration:  10 * time.Second,
				responseFailureCodes: map[int]struct{}{502: {}, 503: {}},
				maxEjectionDuration:  5 * time.Minute,
				maxEjectionPercent:   10,
				stallMinRequests:     2,
			},
		},
		{
			name:   "stall health alone validates ejection but not response codes",
			params: `{"pollFailureThreshold": 0, "responseFailureThreshold": 0, "responseFailureCodes": [], "stallDuration": "5s"}`,
			want: config{
				pollSource:           sourcemetrics.MetricsDataSourceType,
				pollFailureDuration:  10 * time.Second,
				responseFailureCodes: map[int]struct{}{},
				ejectionDuration:     30 * time.Second,
				maxEjectionDuration:  5 * time.Minute,
				maxEjectionPercent:   10,
				stallDuration:        5 * time.Second,
				stallMinRequests:     2,
			},
		},
		{
			name:   "stall health disabled skips stallMinRequests validation",
			params: `{"stallMinRequests": 0}`,
			want: config{
				pollSource:               sourcemetrics.MetricsDataSourceType,
				pollFailureThreshold:     3,
				pollFailureDuration:      10 * time.Second,
				responseFailureThreshold: 5,
				responseFailureCodes:     map[int]struct{}{502: {}, 503: {}},
				ejectionDuration:         30 * time.Second,
				maxEjectionDuration:      5 * time.Minute,
				maxEjectionPercent:       10,
			},
		},
		{name: "malformed", params: `{"pollFailureThreshold": "three"}`, wantErr: "failed to parse"},
		{name: "malformed duration", params: `{"pollFailureDuration": "soon"}`, wantErr: "failed to parse"},
		{name: "negative poll threshold", params: `{"pollFailureThreshold": -1}`, wantErr: "pollFailureThreshold must be non-negative"},
		{name: "negative poll duration", params: `{"pollFailureDuration": "-1s"}`, wantErr: "pollFailureDuration must be non-negative"},
		{name: "negative response threshold", params: `{"responseFailureThreshold": -1}`, wantErr: "responseFailureThreshold must be non-negative"},
		{name: "all disabled", params: `{"pollFailureThreshold": 0, "responseFailureThreshold": 0}`, wantErr: "all zero"},
		{name: "negative stall duration", params: `{"stallDuration": "-1s"}`, wantErr: "stallDuration must be non-negative"},
		{name: "zero stall min requests", params: `{"stallDuration": "5s", "stallMinRequests": 0}`, wantErr: "stallMinRequests must be at least 1, got 0"},
		{name: "stall health alone validates ejection", params: `{"pollFailureThreshold": 0, "responseFailureThreshold": 0, "stallDuration": "5s", "ejectionDuration": "0s"}`,
			wantErr: "ejectionDuration must be positive"},
		{name: "non-5xx code", params: `{"responseFailureCodes": [429]}`, wantErr: "must be 5xx statuses, got 429"},
		{name: "empty codes", params: `{"responseFailureCodes": []}`, wantErr: "responseFailureCodes must not be empty"},
		{name: "zero ejection", params: `{"ejectionDuration": "0s"}`, wantErr: "ejectionDuration must be positive"},
		{name: "max below base", params: `{"ejectionDuration": "1m", "maxEjectionDuration": "30s"}`, wantErr: "must be at least ejectionDuration"},
		{name: "zero max ejection percent", params: `{"maxEjectionPercent": 0}`, wantErr: "maxEjectionPercent must be between 1 and 100, got 0"},
		{name: "max ejection percent above 100", params: `{"maxEjectionPercent": 101}`, wantErr: "maxEjectionPercent must be between 1 and 100, got 101"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			p, err := Factory("health", json.NewDecoder(strings.NewReader(tt.params)), nil)
			if tt.wantErr != "" {
				require.ErrorContains(t, err, tt.wantErr)
				return
			}
			require.NoError(t, err)
			f := p.(*EndpointHealthFilter)
			assert.Equal(t, tt.want, f.tracker.cfg)
			assert.Equal(t, EndpointHealthFilterType, f.TypedName().Type)
			assert.Equal(t, "health", f.TypedName().Name)
			assert.Equal(t, fwkdl.PollStatusDataKey(tt.want.pollSource), f.pollStatusKey)
		})
	}
}

func TestFactoryNilParameters(t *testing.T) {
	p, err := Factory("", nil, nil)
	require.NoError(t, err)
	assert.Equal(t, EndpointHealthFilterType, p.TypedName().Name)
}

func TestConsumes(t *testing.T) {
	f, _ := newTestFilter(t, parameters{PollSource: "vllm-metrics"})
	assert.Equal(t, fwkplugin.DataDependencies{
		Required: map[fwkplugin.DataKey]any{fwkdl.PollStatusDataKey("vllm-metrics"): &fwkdl.PollStatus{}},
	}, f.Consumes())

	f, _ = newTestFilter(t, parameters{PollFailureThreshold: intPtr(0)})
	assert.Empty(t, f.Consumes().Required, "nothing is consumed with poll health disabled")
}

func TestProduces(t *testing.T) {
	f, _ := newTestFilter(t, parameters{})
	assert.Equal(t, map[fwkplugin.DataKey]any{
		fwkdl.ResponseStatusDataKey("health"): &fwkdl.ResponseStatus{},
	}, f.Produces())

	f, _ = newTestFilter(t, parameters{ResponseFailureThreshold: intPtr(0)})
	assert.Empty(t, f.Produces(), "nothing is produced with response health disabled")
	rt := datalayer.NewRuntime(0)
	require.NoError(t, f.RegisterDependencies(rt))
	assert.Error(t, rt.Configure(nil, logr.Discard()), "the filter asks for no data source with response health disabled")
}

// joinPool registers f with a data layer, adds an endpoint for each target to
// its pool, and returns the endpoints.
func joinPool(tb testing.TB, f *EndpointHealthFilter, targets ...*fwkdl.EndpointMetadata) []fwkdl.Endpoint {
	tb.Helper()
	rt := datalayer.NewRuntime(0)
	require.NoError(tb, f.RegisterDependencies(rt))
	require.NoError(tb, rt.Configure(nil, logr.Discard()))
	joined := make([]fwkdl.Endpoint, len(targets))
	for i, target := range targets {
		joined[i] = rt.NewEndpoint(tb.Context(), target)
		require.NotNil(tb, joined[i])
	}
	return joined
}

// publishedRun returns the number of failed responses in the run that f
// published on the endpoint, and for how long the run has been going on.
func publishedRun(f *EndpointHealthFilter, ep fwkdl.Endpoint) (int, time.Duration) {
	status, ok := fwkdl.ReadAttribute[*fwkdl.ResponseStatus](ep.GetAttributes(), fwkdl.ResponseStatusDataKey("health"))
	if !ok {
		return 0, 0
	}
	return status.ConsecutiveFailures, f.now().Sub(status.FailingSince)
}

func TestResponseStatusFollowsTheRunThroughAnEjection(t *testing.T) {
	f, clock := newTestFilter(t, parameters{ResponseFailureThreshold: intPtr(2)})
	ep := joinPool(t, f, podA)[0]

	for _, step := range []struct {
		name         string
		status       string
		wantFailures int
		wantFor      time.Duration
	}{
		{name: "working", status: "200"},
		{name: "first_failure", status: "502", wantFailures: 1},
		{name: "second_failure_ejects", status: "502", wantFailures: 2, wantFor: time.Second},
		{name: "late_failure_during_the_ejection", status: "502", wantFailures: 3, wantFor: 2 * time.Second},
		{name: "late_success_during_the_ejection", status: "200"},
		{name: "next_run", status: "502", wantFailures: 1},
	} {
		header(t, f, "", podA, httpHeaders(step.status))

		failures, runningFor := publishedRun(f, ep)
		assert.Equal(t, step.wantFailures, failures, step.name)
		assert.Equal(t, step.wantFor, runningFor, step.name)
		clock.advance(time.Second)
	}
}

func TestResponseStatusBelongsToTheAddressThatFailed(t *testing.T) {
	f, _ := newTestFilter(t, parameters{})
	ep := joinPool(t, f, podA)[0]
	failResponses(t, f, podA)

	ep.UpdateMetadata(&fwkdl.EndpointMetadata{ID: podA.ID, Address: podB.Address, Port: podB.Port})
	failures, _ := publishedRun(f, ep)
	assert.Zero(t, failures, "the endpoint was recreated at another address")

	f.Filter(t.Context(), nil, []fwksched.Endpoint{endpointAt("a", podB.Address)})
	ep.UpdateMetadata(podA)
	failures, _ = publishedRun(f, ep)
	assert.Zero(t, failures, "a later instance got the first address again")
}

func TestResponseStatusCoversEndpointsTheCapKeeps(t *testing.T) {
	f, candidates, targets := healthyPool(t, 10, parameters{})
	joined := joinPool(t, f, targets...)
	f.Filter(t.Context(), nil, candidates)

	for _, target := range targets[:3] {
		failResponses(t, f, target)
	}

	assert.Len(t, f.Filter(t.Context(), nil, candidates), 9, "the default cap ejects one of the three failing endpoints")
	got := make([]int, len(joined))
	for i, ep := range joined {
		got[i], _ = publishedRun(f, ep)
	}
	assert.Equal(t, []int{5, 5, 5, 0, 0, 0, 0, 0, 0, 0}, got)
}

func TestResponseStatusOfAnEndpointThatLeftThePool(t *testing.T) {
	f, _ := newTestFilter(t, parameters{})
	ep := joinPool(t, f, podA)[0]
	failResponses(t, f, podA)

	f.tracker.prune([]fwkdl.ID{podB.ID})

	failures, _ := publishedRun(f, ep)
	assert.Zero(t, failures)
}

// TestResponseStatusConcurrentAccess reads the run, which takes no lock, while
// responses extend it, under the race detector.
func TestResponseStatusConcurrentAccess(t *testing.T) {
	f, _, targets := healthyPool(t, 1, parameters{})
	ep := joinPool(t, f, targets...)[0]

	var wg sync.WaitGroup
	for range 4 {
		wg.Go(func() {
			for range 100 {
				header(t, f, "", targets[0], httpHeaders("502"))
			}
		})
		wg.Go(func() {
			last := 0
			for range 100 {
				failures, _ := publishedRun(f, ep)
				assert.GreaterOrEqual(t, failures, last)
				last = failures
			}
		})
	}
	wg.Wait()

	failures, _ := publishedRun(f, ep)
	assert.Equal(t, 400, failures)
}

func TestPollHealth(t *testing.T) {
	tests := []struct {
		name   string
		status func(now time.Time) *fwkdl.PollStatus
		kept   bool
	}{
		{name: "never failed", status: func(time.Time) *fwkdl.PollStatus { return nil }, kept: true},
		{name: "recovered", status: func(time.Time) *fwkdl.PollStatus { return &fwkdl.PollStatus{} }, kept: true},
		{
			name:   "single failed poll",
			status: func(now time.Time) *fwkdl.PollStatus { return failing(1, now.Add(-time.Minute)) },
			kept:   true,
		},
		{
			name:   "too few failures over a long time",
			status: func(now time.Time) *fwkdl.PollStatus { return failing(2, now.Add(-time.Minute)) },
			kept:   true,
		},
		{
			name:   "burst of failures shorter than the duration",
			status: func(now time.Time) *fwkdl.PollStatus { return failing(100, now.Add(-9*time.Second)) },
			kept:   true,
		},
		{
			name:   "threshold failures over the duration",
			status: func(now time.Time) *fwkdl.PollStatus { return failing(3, now.Add(-10*time.Second)) },
			kept:   false,
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			f, clock := newTestFilter(t, parameters{})
			got := f.Filter(context.Background(), nil, []fwksched.Endpoint{
				endpoint("healthy", nil),
				endpoint("subject", tt.status(clock.now())),
			})
			if tt.kept {
				assert.Equal(t, []string{"healthy", "subject"}, names(got))
			} else {
				assert.Equal(t, []string{"healthy"}, names(got))
			}
		})
	}
}

func TestPollHealthReadsConfiguredSource(t *testing.T) {
	f, clock := newTestFilter(t, parameters{PollSource: "vllm-metrics"})
	attrs := fwkdl.NewAttributes()
	attrs.Put(fwkdl.PollStatusDataKey("vllm-metrics"), failing(3, clock.now().Add(-time.Minute)))
	custom := fwksched.NewEndpoint(&fwkdl.EndpointMetadata{ID: id("custom")}, nil, attrs)
	otherSource := endpoint("other-source", failing(3, clock.now().Add(-time.Minute)))

	got := f.Filter(context.Background(), nil, []fwksched.Endpoint{endpoint("healthy", nil), custom, otherSource})
	assert.Equal(t, []string{"healthy", "other-source"}, names(got))
}

func TestPollHealthDisabled(t *testing.T) {
	f, clock := newTestFilter(t, parameters{PollFailureThreshold: intPtr(0)})
	got := f.Filter(context.Background(), nil, []fwksched.Endpoint{
		endpoint("healthy", nil),
		endpoint("failing", failing(1000, clock.now().Add(-time.Hour))),
	})
	assert.Equal(t, []string{"healthy", "failing"}, names(got))
}

func TestPollHealthReadmitsOnFirstSuccess(t *testing.T) {
	f, clock := newTestFilter(t, parameters{})
	since := clock.now()
	clock.advance(10 * time.Second)
	got := f.Filter(context.Background(), nil, []fwksched.Endpoint{endpoint("a", nil), endpoint("b", failing(200, since))})
	require.Equal(t, []string{"a"}, names(got))

	got = f.Filter(context.Background(), nil, []fwksched.Endpoint{endpoint("a", nil), endpoint("b", &fwkdl.PollStatus{})})
	assert.Equal(t, []string{"a", "b"}, names(got))
}

func TestFailOpen(t *testing.T) {
	f, clock := newTestFilter(t, parameters{})
	since := clock.now().Add(-time.Minute)
	candidates := []fwksched.Endpoint{endpoint("a", failing(5, since)), endpoint("b", failing(5, since))}

	got := f.Filter(context.Background(), nil, candidates)

	assert.Equal(t, []string{"a", "b"}, names(got))
	assert.InDelta(t, 1, counterValue(t, failOpens, "health"), 0)
	assert.InDelta(t, 2, gaugeValue(t, excludedEndpoints, "health"), 0, "fail-open does not readmit endpoints")
	assert.Empty(t, f.Filter(context.Background(), nil, nil))
}

func TestResponseEjection(t *testing.T) {
	f, clock := newTestFilter(t, parameters{})
	candidates := []fwksched.Endpoint{endpoint("a", nil), endpoint("b", nil)}
	filter := func() []string { return names(f.Filter(context.Background(), nil, candidates)) }

	for range 4 {
		respond(f, "b", "502")
	}
	require.Equal(t, []string{"a", "b"}, filter(), "four failures are below the threshold")

	respond(f, "b", "503")
	require.Equal(t, []string{"a"}, filter(), "the fifth consecutive failure ejects")

	clock.advance(30*time.Second - time.Millisecond)
	require.Equal(t, []string{"a"}, filter())
	clock.advance(time.Millisecond)
	require.Equal(t, []string{"a", "b"}, filter(), "the ejection ends after ejectionDuration")
}

// TestUnavailableCountsByOrigin covers which endpoint five failed responses
// eject. Envoy's own 503 names an endpoint it could not reach. A 503 it received
// from the endpoint, or that the P/D sidecar relays, is an engine that answered.
func TestUnavailableCountsByOrigin(t *testing.T) {
	tests := []struct {
		name        string
		status      string
		stage       string
		contentType string
		envoyHeader bool
		want        []string
	}{
		{name: "envoy_503_or_gateway_without_header", status: "503", want: []string{"prefill"}},
		{name: "engine_503", status: "503", envoyHeader: true, want: []string{"decode", "prefill"}},
		{name: "engine_503_in_event_stream", status: "503", contentType: reqcommon.MediaTypeEventStream, envoyHeader: true, want: []string{"decode", "prefill"}},
		{name: "sidecar_502_for_refused_decoder", status: "502", stage: routing.StageNonePrefilled, envoyHeader: true, want: []string{"prefill"}},
		{name: "decode_engine_503", status: "503", stage: routing.StageNonePrefilled, envoyHeader: true, want: []string{"decode", "prefill"}},
		{name: "decode_engine_503_without_header", status: "503", stage: routing.StageNonePrefilled, want: []string{"prefill"}},
		{name: "sidecar_502_for_unreachable_prefill", status: "502", stage: routing.StagePrefill, envoyHeader: true, want: []string{"decode"}},
		{name: "prefill_engine_503", status: "503", stage: routing.StagePrefill, envoyHeader: true, want: []string{"decode", "prefill"}},
		{name: "grpc_unavailable", status: "200", contentType: grpcframe.MediaType, envoyHeader: true, want: []string{"prefill"}},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			f, _ := newTestFilter(t, parameters{MaxEjectionPercent: uncapped})
			decode := &fwkdl.EndpointMetadata{ID: id("decode"), Address: "10.0.0.1", Port: "8000"}
			prefill := &fwkdl.EndpointMetadata{ID: id("prefill"), Address: "10.0.0.2", Port: "8000"}
			request := &fwksched.InferenceRequest{Headers: map[string]string{}}
			headers := map[string]string{reqcommon.PseudoHeaderStatus: tt.status, reqcommon.HeaderContentType: tt.contentType}
			if tt.stage != "" {
				request = pdRequest(decode, prefill)
				headers[routing.FailedStageHeader] = tt.stage
			}
			if tt.envoyHeader {
				headers[reqcommon.HeaderEnvoyUpstreamServiceTime] = "3"
			}
			if tt.contentType == grpcframe.MediaType {
				headers[grpcframe.HeaderStatus] = "14"
			}
			for range 5 {
				f.ResponseHeader(t.Context(), request, &fwkrh.Response{Headers: headers}, decode)
				f.ResponseBody(t.Context(), request, &fwkrh.Response{Headers: headers, EndOfStream: true}, decode)
			}

			candidates := []fwksched.Endpoint{endpointAt("decode", "10.0.0.1"), endpointAt("prefill", "10.0.0.2")}
			assert.Equal(t, tt.want, names(f.Filter(t.Context(), nil, candidates)))
		})
	}
}

func TestResponseEjectionCountsOnlyConsecutiveFailures(t *testing.T) {
	f, _ := newTestFilter(t, parameters{})
	candidates := []fwksched.Endpoint{endpoint("a", nil), endpoint("b", nil)}

	for range 4 {
		respond(f, "b", "502")
	}
	respond(f, "b", "200")
	for range 4 {
		respond(f, "b", "502")
	}
	for _, status := range []string{"500", "504", "429", "400"} {
		respond(f, "b", status)
	}
	assert.Equal(t, []string{"a", "b"}, names(f.Filter(context.Background(), nil, candidates)))
}

// grpcRespond delivers the end of a gRPC response stream whose grpc-status
// the director wrote onto the response headers, mapped to no HTTP status:
// the filter classifies it by the HTTP status the code corresponds to.
func grpcRespond(f *EndpointHealthFilter, name, grpcStatus string) {
	f.ResponseBody(context.Background(), nil,
		&fwkrh.Response{
			Headers: map[string]string{
				reqcommon.HeaderContentType: grpcframe.MediaType,
				grpcframe.HeaderStatus:      grpcStatus,
			},
			EndOfStream: true,
		},
		&fwkdl.EndpointMetadata{ID: id(name)})
}

// grpcHeaders delivers a gRPC response's headers. The stream's status is not
// final yet, so the headers alone must charge nothing.
func grpcHeaders(f *EndpointHealthFilter, name, grpcStatus string) {
	headers := map[string]string{
		reqcommon.PseudoHeaderStatus: "200",
		reqcommon.HeaderContentType:  grpcframe.MediaType,
	}
	if grpcStatus != "" {
		headers[grpcframe.HeaderStatus] = grpcStatus
	}
	f.ResponseHeader(context.Background(), nil,
		&fwkrh.Response{Headers: headers},
		&fwkdl.EndpointMetadata{ID: id(name)})
}

// A gRPC failure ejected at the end of the stream: UNAVAILABLE maps to 503,
// which the default responseFailureCodes count.
func TestGRPCFailureEjectsAtEndOfStream(t *testing.T) {
	f, clock := newTestFilter(t, parameters{})
	candidates := []fwksched.Endpoint{endpoint("a", nil), endpoint("b", nil)}
	filter := func() []string { return names(f.Filter(context.Background(), nil, candidates)) }

	for range 4 {
		grpcRespond(f, "b", "14")
	}
	require.Equal(t, []string{"a", "b"}, filter(), "four failures are below the threshold")

	grpcRespond(f, "b", "14")
	require.Equal(t, []string{"a"}, filter(), "the fifth consecutive failure ejects")

	clock.advance(30 * time.Second)
	require.Equal(t, []string{"a", "b"}, filter(), "the ejection ends after ejectionDuration")
}

// A gRPC response's headers carry :status 200 whatever the stream's outcome,
// and the grpc-status of a trailers-only response is final only once the
// stream ends, so header delivery charges neither a failure nor a reset.
func TestGRPCResponseHeadersChargeNothing(t *testing.T) {
	f, _ := newTestFilter(t, parameters{})
	candidates := []fwksched.Endpoint{endpoint("a", nil), endpoint("b", nil)}

	for range 4 {
		grpcRespond(f, "b", "14")
	}
	for range 10 {
		grpcHeaders(f, "a", "")
		grpcHeaders(f, "b", "")
		grpcHeaders(f, "b", "14")
	}
	grpcRespond(f, "b", "14")
	assert.Equal(t, []string{"a"}, names(f.Filter(context.Background(), nil, candidates)),
		"header deliveries neither eject nor reset the failure run")
}

// A gRPC stream that ends OK resets the failure run, like an HTTP 200.
func TestGRPCSuccessResetsFailureRun(t *testing.T) {
	f, _ := newTestFilter(t, parameters{})
	candidates := []fwksched.Endpoint{endpoint("a", nil), endpoint("b", nil)}

	for range 4 {
		grpcRespond(f, "a", "14")
	}
	grpcRespond(f, "a", grpcframe.StatusOK)
	for range 4 {
		grpcRespond(f, "a", "14")
	}
	assert.Equal(t, []string{"a", "b"}, names(f.Filter(context.Background(), nil, candidates)))
}

// A gRPC status outside responseFailureCodes behaves like the HTTP status it
// maps to: INVALID_ARGUMENT maps to 400, which resets the failure run.
func TestGRPCStatusOutsideFailureCodesResetsRun(t *testing.T) {
	f, _ := newTestFilter(t, parameters{})
	candidates := []fwksched.Endpoint{endpoint("a", nil), endpoint("b", nil)}

	for range 4 {
		grpcRespond(f, "a", "14")
	}
	grpcRespond(f, "a", "3")
	for range 4 {
		grpcRespond(f, "a", "14")
	}
	assert.Equal(t, []string{"a", "b"}, names(f.Filter(context.Background(), nil, candidates)))
}

// A gRPC stream that ends without a status the EPP could see, such as a
// disconnect before the trailers arrived, and a stream still in progress
// both count nothing.
// A gRPC response Envoy served from a fallback endpoint says nothing about the
// endpoint the EPP picked, so its status neither charges nor resets the target.
func TestGRPCResponsesServedByAnotherEndpointAreIgnored(t *testing.T) {
	f, _ := newTestFilter(t, parameters{})
	candidates := []fwksched.Endpoint{endpointAt("a", "10.0.0.1"), endpointAt("b", "10.0.0.2")}
	respondFrom := func(served, grpcStatus string) {
		f.ResponseBody(context.Background(), nil,
			&fwkrh.Response{
				Headers: map[string]string{
					reqcommon.HeaderContentType: grpcframe.MediaType,
					grpcframe.HeaderStatus:      grpcStatus,
				},
				EndOfStream: true,
				ReqMetadata: map[string]any{metadata.DestinationEndpointNamespace: map[string]any{
					metadata.DestinationEndpointServedKey: served,
				}},
			},
			&fwkdl.EndpointMetadata{ID: id("a"), Address: "10.0.0.1", Port: "8000"})
	}

	for range 5 {
		respondFrom("10.0.0.2:8000", "14")
	}
	assert.Equal(t, []string{"a", "b"}, names(f.Filter(context.Background(), nil, candidates)),
		"failures served by a fallback endpoint do not count toward the target")

	for range 5 {
		respondFrom("10.0.0.1:8000", "14")
	}
	assert.Equal(t, []string{"b"}, names(f.Filter(context.Background(), nil, candidates)))
}

func TestGRPCStreamWithoutStatusCountsNothing(t *testing.T) {
	f, _ := newTestFilter(t, parameters{})
	candidates := []fwksched.Endpoint{endpoint("a", nil), endpoint("b", nil)}

	for range 4 {
		grpcRespond(f, "b", "14")
	}
	// An intermediate chunk of a gRPC stream.
	f.ResponseBody(context.Background(), nil,
		&fwkrh.Response{Headers: map[string]string{reqcommon.HeaderContentType: grpcframe.MediaType}},
		&fwkdl.EndpointMetadata{ID: id("b")})
	// The stream ends with no grpc-status the EPP saw.
	f.ResponseBody(context.Background(), nil,
		&fwkrh.Response{Headers: map[string]string{reqcommon.HeaderContentType: grpcframe.MediaType}, EndOfStream: true},
		&fwkdl.EndpointMetadata{ID: id("b")})
	grpcRespond(f, "b", "14")
	assert.Equal(t, []string{"a"}, names(f.Filter(context.Background(), nil, candidates)),
		"the status-less end neither ejects nor resets the failure run")
}

// streamRespond delivers an event-stream response that the model server
// answered with 200 headers: the headers, then the end of the stream carrying
// endStatus, the status the director writes for a stream that ended in an
// error event, or 200.
func streamRespond(f *EndpointHealthFilter, request *fwksched.InferenceRequest,
	target *fwkdl.EndpointMetadata, endStatus, stage string, cause fwkrh.TerminationCause) {
	headers := map[string]string{
		reqcommon.PseudoHeaderStatus: "200",
		reqcommon.HeaderContentType:  "text/event-stream; charset=utf-8",
	}
	if stage != "" {
		headers[routing.FailedStageHeader] = stage
	}
	f.ResponseHeader(context.Background(), request, &fwkrh.Response{Headers: headers}, target)
	end := maps.Clone(headers)
	end[reqcommon.PseudoHeaderStatus] = endStatus
	f.ResponseBody(context.Background(), request, &fwkrh.Response{Headers: end, EndOfStream: true, TerminationCause: cause}, target)
}

// The 200 headers of an event stream do not reset the failure run: a stream
// is counted by its end-of-stream status, so consecutive streams that end in
// an error event eject the endpoint as the same failures without streaming do.
func TestEventStreamFailureEjectsAtEndOfStream(t *testing.T) {
	f, _ := newTestFilter(t, parameters{ResponseFailureThreshold: intPtr(3), ResponseFailureCodes: []int{500}})
	b := &fwkdl.EndpointMetadata{ID: id("b")}
	candidates := []fwksched.Endpoint{endpoint("a", nil), endpoint("b", nil)}

	streamRespond(f, nil, b, "500", "", fwkrh.TerminationCauseNatural)
	streamRespond(f, nil, b, "500", "", fwkrh.TerminationCauseNatural)
	require.Equal(t, []string{"a", "b"}, names(f.Filter(context.Background(), nil, candidates)))
	streamRespond(f, nil, b, "500", "", fwkrh.TerminationCauseNatural)
	assert.Equal(t, []string{"a"}, names(f.Filter(context.Background(), nil, candidates)))
}

// An event stream that ends with its 200 status resets the failure run.
func TestEventStreamSuccessResetsFailureRun(t *testing.T) {
	f, _ := newTestFilter(t, parameters{ResponseFailureThreshold: intPtr(3), ResponseFailureCodes: []int{500}})
	b := &fwkdl.EndpointMetadata{ID: id("b")}
	candidates := []fwksched.Endpoint{endpoint("a", nil), endpoint("b", nil)}

	streamRespond(f, nil, b, "500", "", fwkrh.TerminationCauseNatural)
	streamRespond(f, nil, b, "500", "", fwkrh.TerminationCauseNatural)
	streamRespond(f, nil, b, "200", "", fwkrh.TerminationCauseNatural)
	streamRespond(f, nil, b, "500", "", fwkrh.TerminationCauseNatural)
	streamRespond(f, nil, b, "500", "", fwkrh.TerminationCauseNatural)
	assert.Equal(t, []string{"a", "b"}, names(f.Filter(context.Background(), nil, candidates)))
}

// An event stream cut short after its 200 headers neither succeeded nor
// carried an error status, so it leaves the failure run as it was. An error
// event that arrived before the stream was cut still counts.
func TestAbortedEventStreamKeepsFailureRun(t *testing.T) {
	tests := []struct {
		name      string
		endStatus string
		cause     fwkrh.TerminationCause
		want      []string
	}{
		{"client_disconnect", "200", fwkrh.TerminationCauseClientDisconnect, []string{"a"}},
		{"stream_error", "200", fwkrh.TerminationCauseError, []string{"a"}},
		{"error_event_then_disconnect", "500", fwkrh.TerminationCauseClientDisconnect, []string{"a"}},
		{"natural_success", "200", fwkrh.TerminationCauseNatural, []string{"a", "b"}},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			f, _ := newTestFilter(t, parameters{ResponseFailureThreshold: intPtr(3), ResponseFailureCodes: []int{500}})
			b := &fwkdl.EndpointMetadata{ID: id("b")}
			candidates := []fwksched.Endpoint{endpoint("a", nil), endpoint("b", nil)}

			streamRespond(f, nil, b, "500", "", fwkrh.TerminationCauseNatural)
			streamRespond(f, nil, b, "500", "", fwkrh.TerminationCauseNatural)
			streamRespond(f, nil, b, tt.endStatus, "", tt.cause)
			streamRespond(f, nil, b, "500", "", fwkrh.TerminationCauseNatural)
			assert.Equal(t, tt.want, names(f.Filter(context.Background(), nil, candidates)))
		})
	}
}

// A disaggregated stream that the decode endpoint failed after the prefill
// completed carries the sidecar's none-prefilled marker on its 200 headers,
// so its end-of-stream failure is charged to the decode endpoint.
func TestPrefilledEventStreamFailureChargesDecodeEndpoint(t *testing.T) {
	f, _ := newTestFilter(t, parameters{ResponseFailureThreshold: intPtr(3), ResponseFailureCodes: []int{500}})
	decode := &fwkdl.EndpointMetadata{ID: id("decode"), Address: "10.0.0.1", Port: "8000"}
	prefill := &fwkdl.EndpointMetadata{ID: id("prefill"), Address: "10.0.0.2", Port: "8000"}
	request := pdRequest(decode, prefill)
	candidates := []fwksched.Endpoint{endpointAt("decode", "10.0.0.1"), endpointAt("prefill", "10.0.0.2")}

	for range 3 {
		streamRespond(f, request, decode, "500", routing.StageNonePrefilled, fwkrh.TerminationCauseNatural)
	}
	assert.Equal(t, []string{"prefill"}, names(f.Filter(context.Background(), nil, candidates)))
}

func TestResponseEjectionBackoff(t *testing.T) {
	f, clock := newTestFilter(t, parameters{
		EjectionDuration:    durationPtr(time.Minute),
		MaxEjectionDuration: durationPtr(150 * time.Second),
	})
	candidates := []fwksched.Endpoint{endpoint("a", nil), endpoint("b", nil)}
	excludedFor := func() time.Duration {
		t.Helper()
		eject := func() {
			for range 5 {
				respond(f, "b", "502")
			}
		}
		eject()
		start := clock.now()
		for len(f.Filter(context.Background(), nil, candidates)) < len(candidates) {
			clock.advance(time.Second)
		}
		return clock.now().Sub(start)
	}

	assert.Equal(t, time.Minute, excludedFor())
	assert.Equal(t, 2*time.Minute, excludedFor())
	assert.Equal(t, 150*time.Second, excludedFor(), "capped at maxEjectionDuration")

	respond(f, "b", "200")
	assert.Equal(t, time.Minute, excludedFor(), "a successful response resets the backoff")
}

func TestResponsesDuringEjectionAreIgnored(t *testing.T) {
	f, clock := newTestFilter(t, parameters{})
	candidates := []fwksched.Endpoint{endpoint("a", nil), endpoint("b", nil)}
	for range 5 {
		respond(f, "b", "502")
	}
	clock.advance(15 * time.Second)
	for range 20 {
		respond(f, "b", "502")
	}
	clock.advance(15 * time.Second)
	require.Equal(t, []string{"a", "b"}, names(f.Filter(context.Background(), nil, candidates)))

	for range 4 {
		respond(f, "b", "502")
	}
	assert.Equal(t, []string{"a", "b"}, names(f.Filter(context.Background(), nil, candidates)),
		"failures during the ejection do not count toward the next one")
}

func TestSuccessDuringEjectionKeepsBackoff(t *testing.T) {
	f, clock := newTestFilter(t, parameters{EjectionDuration: durationPtr(time.Minute)})
	candidates := []fwksched.Endpoint{endpoint("a", nil), endpoint("b", nil)}
	eject := func() {
		for range 5 {
			respond(f, "b", "502")
		}
	}
	eject()
	respond(f, "b", "200")
	clock.advance(time.Minute)
	require.Equal(t, []string{"a", "b"}, names(f.Filter(context.Background(), nil, candidates)))

	eject()
	clock.advance(time.Minute)
	assert.Equal(t, []string{"a"}, names(f.Filter(context.Background(), nil, candidates)),
		"a success during the ejection does not reset the backoff")
	clock.advance(time.Minute)
	assert.Equal(t, []string{"a", "b"}, names(f.Filter(context.Background(), nil, candidates)))
}

func TestResponsesServedByAnotherEndpointAreIgnored(t *testing.T) {
	f, _ := newTestFilter(t, parameters{})
	candidates := []fwksched.Endpoint{endpointAt("a", "10.0.0.1"), endpointAt("b", "10.0.0.2")}
	for range 5 {
		failFrom(f, "a", "10.0.0.1", "10.0.0.2:8000")
	}
	assert.Equal(t, []string{"a", "b"}, names(f.Filter(context.Background(), nil, candidates)),
		"failures served by another endpoint do not count toward the target")

	for range 5 {
		failFrom(f, "a", "10.0.0.1", "10.0.0.1:8000")
	}
	assert.Equal(t, []string{"b"}, names(f.Filter(context.Background(), nil, candidates)))
}

func TestRecreatedEndpointStartsHealthy(t *testing.T) {
	f, _ := newTestFilter(t, parameters{})
	for range 5 {
		failFrom(f, "b", "10.0.0.2", "")
	}
	require.Equal(t, []string{"a"}, names(f.Filter(context.Background(), nil,
		[]fwksched.Endpoint{endpointAt("a", "10.0.0.1"), endpointAt("b", "10.0.0.2")})))

	recreated := []fwksched.Endpoint{endpointAt("a", "10.0.0.1"), endpointAt("b", "10.0.0.3")}
	assert.Equal(t, []string{"a", "b"}, names(f.Filter(context.Background(), nil, recreated)),
		"an endpoint recreated at a new address does not inherit the ejection")
	assert.InDelta(t, 0, gaugeValue(t, excludedEndpoints, "health"), 0)

	for range 5 {
		failFrom(f, "b", "10.0.0.2", "")
	}
	assert.Equal(t, []string{"a", "b"}, names(f.Filter(context.Background(), nil, recreated)),
		"failed responses of the previous instance do not count toward the new one")
}

// An endpoint that was healthy at its old address is tracked at the new one
// from the first scheduling cycle, so its failures count.
func TestRecreatedHealthyEndpointIsTrackedAtItsNewAddress(t *testing.T) {
	f, _ := newTestFilter(t, parameters{})
	f.Filter(t.Context(), nil, []fwksched.Endpoint{endpointAt("a", "10.0.0.1"), endpointAt("b", "10.0.0.2")})
	recreated := []fwksched.Endpoint{endpointAt("a", "10.0.0.1"), endpointAt("b", "10.0.0.3")}
	require.Equal(t, []string{"a", "b"}, names(f.Filter(t.Context(), nil, recreated)))

	for range 5 {
		failFrom(f, "b", "10.0.0.3", "")
	}

	assert.Equal(t, []string{"a"}, names(f.Filter(t.Context(), nil, recreated)))
}

// With the default parameters, a scheduling cycle over a healthy pool and a
// successful response only read the state.
func TestHealthyPoolAllocations(t *testing.T) {
	for _, tc := range []struct {
		name      string
		endpoints int
		want      float64
	}{
		{name: "within_the_stack_buffer", endpoints: 64, want: 0},
		{name: "beyond_the_stack_buffer", endpoints: 65, want: 1},
	} {
		t.Run(tc.name, func(t *testing.T) {
			f, candidates, targets := healthyPool(t, tc.endpoints, parameters{})
			ctx := log.IntoContext(t.Context(), logr.Discard())
			response := &fwkrh.Response{Headers: httpHeaders("200")}
			f.Filter(ctx, nil, candidates)

			got := testing.AllocsPerRun(100, func() {
				f.Filter(ctx, nil, candidates)
				f.ResponseHeader(ctx, nil, response, targets[0])
			})

			assert.InDelta(t, tc.want, got, 0)
		})
	}
}

func TestResponseStatusHeader(t *testing.T) {
	tests := []struct {
		name    string
		headers map[string]string
		code    int
		ok      bool
	}{
		{name: "pseudo-header", headers: map[string]string{":status": "502"}, code: 502, ok: true},
		{name: "bare name", headers: map[string]string{"status": "503"}, code: 503, ok: true},
		{name: "pseudo-header wins", headers: map[string]string{":status": "200", "status": "502"}, code: 200, ok: true},
		{name: "missing", headers: map[string]string{"content-type": "application/json"}},
		{name: "not a number", headers: map[string]string{":status": "bad"}},
		{name: "nil", headers: nil},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			code, ok := responseStatus(tt.headers)
			assert.Equal(t, tt.ok, ok)
			assert.Equal(t, tt.code, code)
		})
	}
}

func TestResponseHealthDisabled(t *testing.T) {
	f, _ := newTestFilter(t, parameters{ResponseFailureThreshold: intPtr(0)})
	for range 100 {
		respond(f, "b", "502")
	}
	f.ResponseHeader(context.Background(), nil, nil, &fwkdl.EndpointMetadata{ID: id("b")})
	f.ResponseHeader(context.Background(), nil, &fwkrh.Response{}, nil)
	assert.Equal(t, []string{"a", "b"},
		names(f.Filter(context.Background(), nil, []fwksched.Endpoint{endpoint("a", nil), endpoint("b", nil)})))
}

func TestPollAndResponseExclusionsCombine(t *testing.T) {
	f, clock := newTestFilter(t, parameters{})
	since := clock.now()
	clock.advance(10 * time.Second)
	for range 5 {
		respond(f, "b", "502")
	}
	candidates := func(status *fwkdl.PollStatus) []fwksched.Endpoint {
		return []fwksched.Endpoint{endpoint("a", nil), endpoint("b", status)}
	}

	require.Equal(t, []string{"a"}, names(f.Filter(context.Background(), nil, candidates(failing(200, since)))))
	assert.InDelta(t, 1, gaugeValue(t, excludedEndpoints, "health"), 0)

	// The ejection expires while polls still fail: the endpoint stays out.
	clock.advance(30 * time.Second)
	require.Equal(t, []string{"a"}, names(f.Filter(context.Background(), nil, candidates(failing(800, since)))))

	// Polls recover: the endpoint is readmitted.
	require.Equal(t, []string{"a", "b"}, names(f.Filter(context.Background(), nil, candidates(&fwkdl.PollStatus{}))))
	assert.InDelta(t, 0, gaugeValue(t, excludedEndpoints, "health"), 0)
	assert.InDelta(t, 1, counterValue(t, ejections, "health", reasonPoll), 0)
	assert.InDelta(t, 1, counterValue(t, ejections, "health", reasonResponse), 0)
	assert.InDelta(t, 1, counterValue(t, readmissions, "health", reasonPoll), 0)
	assert.InDelta(t, 1, counterValue(t, readmissions, "health", reasonResponse), 0)
}

// TestTransitionsLogOnceAtInfo confirms each state transition logs one INFO
// line and that evaluations that change nothing log nothing at INFO.
func TestTransitionsLogOnceAtInfo(t *testing.T) {
	var lines []string
	logger := funcr.New(func(_, args string) { lines = append(lines, args) }, funcr.Options{})
	ctx := log.IntoContext(context.Background(), logger)
	f, clock := newTestFilter(t, parameters{})
	since := clock.now()
	clock.advance(10 * time.Second)
	filter := func(b *fwkdl.PollStatus) {
		for range 3 {
			f.Filter(ctx, nil, []fwksched.Endpoint{endpoint("a", nil), endpoint("b", b)})
		}
	}

	filter(failing(200, since))
	require.Len(t, lines, 1)
	assert.Contains(t, lines[0], "marking it unhealthy")

	filter(&fwkdl.PollStatus{})
	require.Len(t, lines, 2)
	assert.Contains(t, lines[1], "polls recovered")

	for range 8 {
		f.ResponseHeader(ctx, nil, &fwkrh.Response{Headers: map[string]string{reqcommon.PseudoHeaderStatus: "502"}},
			&fwkdl.EndpointMetadata{ID: id("b")})
	}
	require.Len(t, lines, 3)
	assert.Contains(t, lines[2], "ejecting it")

	clock.advance(time.Minute)
	filter(nil)
	require.Len(t, lines, 4)
	assert.Contains(t, lines[3], "ejection expired")

	// The only candidate turns unhealthy: its transition is logged, and the
	// fail-open of this and later calls is not logged at INFO.
	f.Filter(ctx, nil, []fwksched.Endpoint{endpoint("a", failing(200, since))})
	require.Len(t, lines, 5)
	f.Filter(ctx, nil, []fwksched.Endpoint{endpoint("a", failing(200, since))})
	assert.Len(t, lines, 5)
}

func TestPrune(t *testing.T) {
	f, clock := newTestFilter(t, parameters{})
	since := clock.now().Add(-time.Minute)
	f.Filter(context.Background(), nil, []fwksched.Endpoint{
		endpoint("a", nil), endpoint("b", failing(5, since)), endpoint("c", failing(5, since)),
	})
	require.InDelta(t, 2, gaugeValue(t, excludedEndpoints, "health"), 0)

	f.tracker.prune([]fwkdl.ID{id("a"), id("b")})

	assert.InDelta(t, 1, gaugeValue(t, excludedEndpoints, "health"), 0)
	assert.Len(t, f.tracker.endpoints, 2)
	assert.NotContains(t, f.tracker.endpoints, id("c"))
}

// TestIncidentReplay replays the failure pattern of an endpoint whose model
// server died behind a proxy: from the moment it died, every metrics poll and
// every request to it returned 502, while three other endpoints stayed healthy.
func TestIncidentReplay(t *testing.T) {
	const tick = 50 * time.Millisecond
	tests := []struct {
		name            string
		params          parameters
		requestsPerTick int
		wantEjectedBy   time.Duration
	}{
		{name: "response health ejects after five failed requests", params: parameters{}, requestsPerTick: 1, wantEjectedBy: 5 * tick},
		{name: "poll health ejects without traffic to the endpoint", params: parameters{ResponseFailureThreshold: intPtr(0)}, wantEjectedBy: 10 * time.Second},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			f, clock := newTestFilter(t, tt.params)
			died := clock.now()
			var status *fwkdl.PollStatus
			candidates := func() []fwksched.Endpoint {
				return []fwksched.Endpoint{endpoint("swan-a", nil), endpoint("swan-b", status), endpoint("swan-c", nil), endpoint("swan-d", nil)}
			}

			var ejectedAt time.Duration = -1
			for elapsed := time.Duration(0); elapsed <= 15*time.Second; elapsed += tick {
				clock.t = died.Add(elapsed)
				// The collector polls once per tick, and the poll fails.
				if status == nil {
					status = failing(0, clock.now())
				}
				status = failing(status.ConsecutiveFailures+1, status.FailingSince)

				kept := names(f.Filter(context.Background(), nil, candidates()))
				if !assert.Contains(t, []int{3, 4}, len(kept)) {
					return
				}
				if len(kept) == 3 {
					assert.NotContains(t, kept, "swan-b")
					if ejectedAt < 0 {
						ejectedAt = elapsed
					}
					continue
				}
				require.Negative(t, ejectedAt, "an ejected endpoint stays out while it keeps failing")
				for range tt.requestsPerTick {
					respond(f, "swan-b", "502")
				}
			}
			require.GreaterOrEqual(t, ejectedAt, time.Duration(0), "the endpoint was never ejected")
			assert.LessOrEqual(t, ejectedAt, tt.wantEjectedBy)

			// The model server comes back: the first successful poll readmits it.
			clock.advance(75 * time.Minute)
			status = &fwkdl.PollStatus{}
			assert.Len(t, f.Filter(context.Background(), nil, candidates()), 4)
		})
	}
}

// TestOneCallerCannotEjectMostOfThePool replays issue 4427: three working
// endpoints, with 500 counted as a failure, and one caller whose requests
// every engine answers with 500. Without a cap the caller ejects two of the
// three endpoints, and every other request goes to the one left.
func TestOneCallerCannotEjectMostOfThePool(t *testing.T) {
	codes := []int{500, 502, 503}
	candidates := []fwksched.Endpoint{endpoint("a", nil), endpoint("b", nil), endpoint("c", nil)}
	failAAndB := func(f *EndpointHealthFilter) []string {
		f.Filter(context.Background(), nil, candidates)
		for _, name := range []string{"a", "b"} {
			for range 5 {
				respond(f, name, "500")
			}
		}
		return names(f.Filter(context.Background(), nil, candidates))
	}

	f, _ := newTestFilter(t, parameters{ResponseFailureCodes: codes, MaxEjectionPercent: intPtr(100)})
	require.Equal(t, []string{"c"}, failAAndB(f), "without a cap two of three endpoints are ejected")

	f, _ = newTestFilter(t, parameters{ResponseFailureCodes: codes})
	require.Equal(t, []string{"b", "c"}, failAAndB(f), "the default of 10% of three endpoints caps the ejections at one")

	f, clock := newTestFilter(t, parameters{ResponseFailureCodes: codes, MaxEjectionPercent: intPtr(50)})
	require.Equal(t, []string{"b", "c"}, failAAndB(f), "50% of three endpoints caps the ejections at one")
	assert.InDelta(t, 1, counterValue(t, ejections, "health", reasonResponse), 0)

	clock.advance(30 * time.Second)
	require.Equal(t, []string{"a", "b", "c"}, names(f.Filter(context.Background(), nil, candidates)))
	respond(f, "b", "500")
	assert.Equal(t, []string{"a", "c"}, names(f.Filter(context.Background(), nil, candidates)),
		"a failure run held back by the cap ejects on its next failure once the cap allows")
}

func TestMaxEjectionPercentAlwaysAllowsOne(t *testing.T) {
	f, _ := newTestFilter(t, parameters{MaxEjectionPercent: intPtr(1)})
	candidates := []fwksched.Endpoint{endpoint("a", nil), endpoint("b", nil), endpoint("c", nil)}
	f.Filter(context.Background(), nil, candidates)
	for _, name := range []string{"a", "b"} {
		for range 5 {
			respond(f, name, "502")
		}
	}
	assert.Equal(t, []string{"b", "c"}, names(f.Filter(context.Background(), nil, candidates)))
}

func TestMaxEjectionPercentIgnoresPollHealth(t *testing.T) {
	f, clock := newTestFilter(t, parameters{MaxEjectionPercent: intPtr(50)})
	since := clock.now().Add(-time.Minute)
	candidates := []fwksched.Endpoint{endpoint("a", failing(5, since)), endpoint("b", nil), endpoint("c", nil), endpoint("d", nil)}
	f.Filter(context.Background(), nil, candidates)
	for _, name := range []string{"b", "c"} {
		for range 5 {
			respond(f, name, "502")
		}
	}
	assert.Equal(t, []string{"d"}, names(f.Filter(context.Background(), nil, candidates)),
		"an endpoint marked unhealthy by poll health does not count toward the cap")
}

// failFive delivers five 502 responses in a row from the endpoint name.
func failFive(f *EndpointHealthFilter, name string) {
	for range 5 {
		respond(f, name, "502")
	}
}

func TestEjectionCapReopensWhenAnEjectionEnds(t *testing.T) {
	for _, filterFirst := range []bool{false, true} {
		name := "before the filter runs"
		if filterFirst {
			name = "after the filter readmits the endpoint"
		}
		t.Run(name, func(t *testing.T) {
			f, clock := newTestFilter(t, parameters{})
			candidates := []fwksched.Endpoint{endpoint("a", nil), endpoint("b", nil)}
			f.Filter(context.Background(), nil, candidates)
			failFive(f, "a")
			failFive(f, "b")
			require.Equal(t, []string{"b"}, names(f.Filter(context.Background(), nil, candidates)),
				"the cap of one holds b back while a is ejected")

			clock.advance(30 * time.Second)
			if filterFirst {
				require.Len(t, f.Filter(context.Background(), nil, candidates), 2)
			}
			respond(f, "b", "502")
			assert.Equal(t, []string{"a"}, names(f.Filter(context.Background(), nil, candidates)),
				"once a's ejection ends, b's next failure ejects it")
		})
	}
}

// The cap tests below keep a marked unhealthy by poll health: it counts as
// excluded but not toward the cap, so the excluded count alone cannot tell
// whether the cap is still reached.

func TestEjectionCapCountsAgainAfterPrune(t *testing.T) {
	f, clock := newTestFilter(t, parameters{MaxEjectionPercent: intPtr(50)})
	since := clock.now().Add(-time.Minute)
	f.Filter(context.Background(), nil, []fwksched.Endpoint{
		endpoint("a", failing(5, since)), endpoint("b", nil), endpoint("c", nil), endpoint("d", nil), endpoint("e", nil),
	})
	failFive(f, "b")
	failFive(f, "c")
	failFive(f, "d") // held back: b and c fill the cap of two

	f.tracker.prune([]fwkdl.ID{id("a"), id("c"), id("d"), id("e")})
	respond(f, "d", "502")
	assert.Equal(t, []string{"e"}, names(f.Filter(context.Background(), nil, []fwksched.Endpoint{
		endpoint("a", failing(5, since)), endpoint("c", nil), endpoint("d", nil), endpoint("e", nil),
	})), "with b gone only c is ejected, so d's next failure ejects it")
}

func TestEjectionCapCountsAgainWhenAnEndpointJoins(t *testing.T) {
	f, clock := newTestFilter(t, parameters{MaxEjectionPercent: intPtr(50)})
	since := clock.now().Add(-time.Minute)
	f.Filter(context.Background(), nil, []fwksched.Endpoint{endpoint("a", failing(5, since)), endpoint("b", nil), endpoint("c", nil)})
	failFive(f, "b")
	failFive(f, "c") // held back: b fills the cap of one

	candidates := []fwksched.Endpoint{endpoint("a", failing(5, since)), endpoint("b", nil), endpoint("c", nil), endpoint("d", nil)}
	f.Filter(context.Background(), nil, candidates)
	respond(f, "c", "502")
	assert.Equal(t, []string{"d"}, names(f.Filter(context.Background(), nil, candidates)),
		"d raises the cap to two, so c's next failure ejects it")
}

func TestEjectionCapCountsAgainWhenAnEndpointIsRecreated(t *testing.T) {
	f, clock := newTestFilter(t, parameters{MaxEjectionPercent: intPtr(50)})
	since := clock.now().Add(-time.Minute)
	f.Filter(context.Background(), nil, []fwksched.Endpoint{
		endpoint("a", failing(5, since)), endpointAt("b", "10.0.0.2"), endpointAt("c", "10.0.0.3"),
		endpointAt("d", "10.0.0.4"), endpointAt("e", "10.0.0.5"),
	})
	// d is held back: b and c fill the cap of two.
	for _, ep := range []struct{ name, address string }{{"b", "10.0.0.2"}, {"c", "10.0.0.3"}, {"d", "10.0.0.4"}} {
		for range 5 {
			failFrom(f, ep.name, ep.address, "")
		}
	}

	recreated := []fwksched.Endpoint{
		endpoint("a", failing(5, since)), endpointAt("b", "10.0.0.9"), endpointAt("c", "10.0.0.3"),
		endpointAt("d", "10.0.0.4"), endpointAt("e", "10.0.0.5"),
	}
	f.Filter(context.Background(), nil, recreated)
	failFrom(f, "d", "10.0.0.4", "")
	assert.Equal(t, []string{"b", "e"}, names(f.Filter(context.Background(), nil, recreated)),
		"b's new instance is not ejected, so d's next failure ejects it")
}

func TestEndpointAddressIs(t *testing.T) {
	tests := []struct {
		name     string
		address  endpointAddress
		hostPort string
		want     bool
	}{
		{name: "ipv4", address: endpointAddress{ip: "10.0.0.1", port: "8000"}, hostPort: "10.0.0.1:8000", want: true},
		{name: "ipv6", address: endpointAddress{ip: "fd00::1", port: "8000"}, hostPort: "[fd00::1]:8000", want: true},
		{name: "other_ip", address: endpointAddress{ip: "10.0.0.1", port: "8000"}, hostPort: "10.0.0.2:8000"},
		{name: "other_port", address: endpointAddress{ip: "10.0.0.1", port: "8000"}, hostPort: "10.0.0.1:8001"},
		{name: "no_port", address: endpointAddress{ip: "10.0.0.1", port: "8000"}, hostPort: "10.0.0.1"},
		{name: "empty", address: endpointAddress{ip: "10.0.0.1", port: "8000"}},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			assert.Equal(t, tt.want, tt.address.is(tt.hostPort))
			if tt.want {
				md := &fwkdl.EndpointMetadata{Address: tt.address.ip, Port: tt.address.port}
				assert.Equal(t, hostPort(md), tt.hostPort, "the form matches the proxy's")
			}
		})
	}
}

func TestEndpointHealthFilter_ResponseBodyEndOfStreamOnly(t *testing.T) {
	defaultFilter, _ := newTestFilter(t, parameters{})
	assert.True(t, defaultFilter.ResponseBodyEndOfStreamOnly())

	stallFilter, _ := newTestFilter(t, parameters{StallDuration: durationPtr(time.Second)})
	assert.False(t, stallFilter.ResponseBodyEndOfStreamOnly())
}
