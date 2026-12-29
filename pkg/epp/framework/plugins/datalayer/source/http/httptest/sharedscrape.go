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

package httptest

import (
	"encoding/json"
	"fmt"
	"io"
	"net"
	nethttp "net/http"
	"net/http/httptest"
	"sync/atomic"
	"testing"
	"time"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"k8s.io/apimachinery/pkg/types"

	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	fwkplugin "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
)

// SharedScrapeTTLContract checks opt-in slot sharing for sources that poll
// independently by default. Set portOverride for sources with a fixed port.
func SharedScrapeTTLContract(t *testing.T, factory fwkplugin.FactoryFunc, body string, portOverride bool) {
	t.Helper()
	var hits atomic.Int32
	srv := httptest.NewServer(nethttp.HandlerFunc(func(w nethttp.ResponseWriter, _ *nethttp.Request) {
		hits.Add(1)
		_, _ = io.WriteString(w, body)
	}))
	defer srv.Close()
	host, port, err := net.SplitHostPort(srv.Listener.Addr().String())
	require.NoError(t, err)

	tests := []struct {
		name   string
		params string
		want   int32
	}{
		{name: "omitted", params: ``, want: 24},
		{name: "explicit_auto", params: `"sharedScrapeTTL":"auto"`, want: 3},
		{name: "empty", params: `"sharedScrapeTTL":""`, want: 24},
		{name: "zero", params: `"sharedScrapeTTL":"0s"`, want: 24},
		{name: "duration", params: `"interval":"20s","sharedScrapeTTL":"10s"`, want: 1},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			hits.Store(0)
			fields := tt.params
			if portOverride {
				if fields != "" {
					fields += ","
				}
				fields += `"port":` + port
			}
			params := `{` + fields + `}`
			p, err := factory("shared", fwkplugin.StrictDecoder(json.RawMessage(params)), nil)
			require.NoError(t, err)
			src := p.(fwkdl.PollingDispatcher)
			for slot := range 3 {
				end := time.Now().Add(time.Minute)
				for rank := range 8 {
					meta := &fwkdl.EndpointMetadata{
						ID:           types.NamespacedName{Namespace: "default", Name: fmt.Sprintf("server-rank-%d", rank)},
						Address:      host,
						Port:         port,
						MetricsHost:  srv.Listener.Addr().String(),
						RankIndex:    rank,
						RankByHeader: true,
					}
					ctx := fwkdl.WithScrapeSlot(t.Context(), fwkdl.ScrapeSlot{Index: int64(slot), End: end, Metadata: meta})
					require.NoError(t, src.Dispatch(ctx, fwkdl.NewEndpoint(meta, fwkdl.NewMetrics())))
				}
			}
			assert.Equal(t, tt.want, hits.Load())
		})
	}

	for _, params := range []string{
		`{"interval":"1s","sharedScrapeTTL":"bogus"}`,
		`{"interval":"1s","sharedScrapeTTL":"1s"}`,
		`{"sharedScrapeTTL":"500ms"}`,
		`{"interval":"1s","sharedScrapeTTL":"AUTO"}`,
	} {
		_, err := factory("shared", fwkplugin.StrictDecoder(json.RawMessage(params)), nil)
		assert.Error(t, err, params)
	}
}
