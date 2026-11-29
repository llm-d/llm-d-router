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

package proxy

import (
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"net/url"
	"strings"
	"testing"

	"sigs.k8s.io/controller-runtime/pkg/log"

	reqcommon "github.com/llm-d/llm-d-router/pkg/common/request"
	"github.com/llm-d/llm-d-router/pkg/common/routing"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/scheduling/profilehandler/e2eprediction"
	"github.com/llm-d/llm-d-router/pkg/sidecar/constants"
)

func TestSerialNIXLExecutionReceipt(t *testing.T) {
	for _, tc := range []struct {
		name, prefill, decode string
		withKV, wantReceipt   bool
	}{
		{"amd_to_nvidia", "amd", "nvidia", true, true},
		{"nvidia_to_amd", "nvidia", "amd", true, true},
		{"missing_kv", "amd", "nvidia", false, false},
	} {
		t.Run(tc.name, func(t *testing.T) {
			p := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				if r.Header.Get(routing.PDExecutionHeader) != "" {
					http.Error(w, "internal header reached prefill", http.StatusBadRequest)
					return
				}
				w.Header().Set("Content-Type", "application/json")
				if tc.withKV {
					_, _ = io.WriteString(w, `{"kv_transfer_params":{"remote_engine_id":"`+tc.prefill+`"}}`)
					return
				}
				_, _ = io.WriteString(w, "{}")
			}))
			defer p.Close()
			d := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				var body map[string]json.RawMessage
				if err := json.NewDecoder(r.Body).Decode(&body); err != nil || r.Header.Get(routing.PDExecutionHeader) != "" {
					http.Error(w, "invalid decode request", http.StatusBadRequest)
					return
				}
				if tc.withKV && !strings.Contains(string(body[reqcommon.FieldKVTransferParams]), tc.prefill) {
					http.Error(w, "missing prefill KV params", http.StatusBadRequest)
					return
				}
				w.Header().Set("Content-Type", "text/event-stream")
				w.Header().Set(routing.PDExecutionHeader, "untrusted")
				_, _ = io.WriteString(w, "data: [DONE]\n\n")
			}))
			defer d.Close()
			pURL, err := url.Parse(p.URL)
			if err != nil {
				t.Fatal(err)
			}
			dURL, err := url.Parse(d.URL)
			if err != nil {
				t.Fatal(err)
			}
			const primary = "default"
			srv := NewProxy(Config{DecoderURL: dURL, KVConnector: constants.KVConnectorNIXLV2})
			srv.logger = log.Log
			srv.allowlistValidator = &AllowlistValidator{}
			prefill := scheduling.NewEndpoint(&datalayer.EndpointMetadata{
				ID: datalayer.ID{Name: tc.prefill}, Address: pURL.Hostname(), Port: pURL.Port(),
			}, nil, nil)
			decode := scheduling.NewEndpoint(&datalayer.EndpointMetadata{
				ID: datalayer.ID{Name: tc.decode}, Address: dURL.Hostname(), Port: dURL.Port(),
			}, nil, nil)
			instance, err := e2eprediction.Factory(e2eprediction.Type,
				json.NewDecoder(strings.NewReader(`{"predictorURL":"http://predictor.example.test","model":"example","runtime":"test"}`)),
				plugin.NewEppHandle(t.Context(), nil))
			if err != nil {
				t.Fatal(err)
			}
			chosen := &scheduling.SchedulingResult{
				PrimaryProfileName: primary, PrefillProfileName: scheduling.DefaultPrefillProfile,
				ProfileResults: map[string]*scheduling.ProfileRunResult{
					primary:                          {TargetEndpoints: []scheduling.Endpoint{decode}},
					scheduling.DefaultPrefillProfile: {TargetEndpoints: []scheduling.Endpoint{prefill}},
				},
			}
			req := &scheduling.InferenceRequest{Headers: map[string]string{}}
			handler, ok := instance.(*e2eprediction.Handler)
			if !ok {
				t.Fatal("factory returned an unexpected plugin")
			}
			if err := handler.PreRequest(t.Context(), req, chosen); err != nil {
				t.Fatal(err)
			}
			httpReq := httptest.NewRequestWithContext(t.Context(), http.MethodPost, reqcommon.PathChatCompletions,
				strings.NewReader(`{"model":"example","messages":[],"stream":true}`))
			for k, v := range req.Headers {
				httpReq.Header.Set(k, v)
			}
			w := httptest.NewRecorder()
			srv.createRoutes().ServeHTTP(w, httpReq)
			if w.Code != http.StatusOK {
				t.Fatalf("status %d: %s", w.Code, w.Body.String())
			}
			want := ""
			if tc.wantReceipt {
				want = routing.PDExecutionConfirmed
			}
			if got := w.Header().Values(routing.PDExecutionHeader); (want == "" && len(got) != 0) ||
				(want != "" && (len(got) != 1 || got[0] != want)) {
				t.Fatalf("got receipt %v, want %q", got, want)
			}
		})
	}
}
