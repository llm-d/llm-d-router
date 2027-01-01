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

package proxy

import (
	"net/http"
	"net/http/httptest"
	"testing"
	"testing/synctest"

	"github.com/stretchr/testify/require"
)

func TestDrainWaitsAcrossRanks(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		s := NewProxy(Config{MetricsPort: 9090})
		rank := s.Clone()
		entered, release := make(chan struct{}), make(chan struct{})
		handler := rank.drain.wrap(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			close(entered)
			<-release
		}))
		go handler.ServeHTTP(httptest.NewRecorder(), httptest.NewRequest(http.MethodPost, "/v1/completions", nil))
		<-entered
		defer func() {
			select {
			case <-release:
			default:
				close(release)
			}
		}()
		request := httptest.NewRequest(http.MethodPost, "http://localhost/drain", nil)
		outside := httptest.NewRecorder()
		s.drain.serve(outside, request)
		require.Equal(t, http.StatusForbidden, outside.Code)
		request.RemoteAddr = "127.0.0.1:5000"
		done := make(chan struct{})
		response := httptest.NewRecorder()
		go func() { s.drain.serve(response, request); close(done) }()
		synctest.Wait()
		select {
		case <-done:
			t.Fatal("drain returned during prefill")
		default:
		}
		rejected := httptest.NewRecorder()
		s.drain.wrap(http.NotFoundHandler()).ServeHTTP(rejected, httptest.NewRequest(http.MethodPost, "/v1/completions", nil))
		require.Equal(t, http.StatusServiceUnavailable, rejected.Code)
		close(release)
		<-done
		require.Equal(t, http.StatusOK, response.Code)
		repeated := httptest.NewRecorder()
		s.drain.serve(repeated, request)
		require.Equal(t, http.StatusOK, repeated.Code)
	})
}
