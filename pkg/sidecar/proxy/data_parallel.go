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
	"context"
	"net"
	"net/http"
	"net/url"
	"os"
	"strconv"

	"golang.org/x/sync/errgroup"
	"sigs.k8s.io/controller-runtime/pkg/log"

	"github.com/llm-d/llm-d-router/pkg/common/observability/logging"
	"github.com/llm-d/llm-d-router/pkg/common/routing"
)

// dataParallelHandler checks if Data Parallel handling is needed.
// Returns true if Data Parallel processing was needed
func (s *Server) dataParallelHandler(w http.ResponseWriter, r *http.Request, beforeDispatch func()) bool {
	logger := log.FromContext(r.Context())
	dataParallelPodHostPort := r.Header.Get(routing.DataParallelEndpointHeader)
	if dataParallelPodHostPort != "" {
		logger.Info("The use of the x-data-parallel-host-port is deprecated. Use Istio >= 1.28.1.")
		handler := s.dataParallelProxies[dataParallelPodHostPort]
		if handler != nil {
			logger.V(logging.DEBUG).Info("Data parallel routing", "to", dataParallelPodHostPort)
			// Missing replicas must not supply evidence of a dispatched request.
			if beforeDispatch != nil {
				beforeDispatch()
			}
			handler.ServeHTTP(w, r)
		} else {
			// Shouldn't happen, send to default server
			logger.V(logging.DEBUG).Info("Didn't find the Data Parallel Proxy", "for", dataParallelPodHostPort)
			if err := sendError(w, r, http.StatusBadRequest, "unknown data parallel endpoint"); err != nil {
				logger.Error(err, "failed to send error response to client")
			}
		}
		return true
	}

	logger.V(logging.DEBUG).Info("skip data parallel")
	return false
}

func (s *Server) startDataParallel(ctx context.Context, grp *errgroup.Group) error {
	podIP := os.Getenv("POD_IP")
	basePort, err := strconv.Atoi(s.config.Port)
	if err != nil {
		return err
	}
	baseDecoderPort, err := strconv.Atoi(s.config.DecoderURL.Port())
	if err != nil {
		return err
	}
	decoderScheme := s.config.DecoderURL.Scheme // capture before goroutines launch
	s.dataParallelProxies[net.JoinHostPort(podIP, s.config.Port)] = s.decoderProxy

	// Fill in map of proxies, thus avoiding locks
	for idx := range s.config.DataParallelSize - 1 {
		decoderPort := strconv.Itoa(baseDecoderPort + idx + 1)
		rankPort := strconv.Itoa(basePort + idx + 1)
		hostPort := net.JoinHostPort(podIP, rankPort)
		decoderURL, err := url.Parse(decoderScheme + "://localhost:" + decoderPort)
		if err != nil {
			return err
		}
		handler := s.createDecoderProxyHandler(decoderURL, s.config.InsecureSkipVerifyForDecoder)
		s.dataParallelProxies[hostPort] = handler
	}

	for idx := range s.config.DataParallelSize - 1 {
		rankPort := strconv.Itoa(basePort + idx + 1)
		decoderPort := strconv.Itoa(baseDecoderPort + idx + 1)
		decoderURL, err := url.Parse(decoderScheme + "://localhost:" + decoderPort)
		if err != nil {
			return err
		}

		clone := s.Clone()
		clone.config.Port = rankPort
		clone.config.DecoderURL = decoderURL
		clone.forwardDataParallel = false
		clone.dataParallelRank = idx + 1
		if idx < len(s.DataParallelListeners) {
			clone.HTTPListener = s.DataParallelListeners[idx]
		}

		grp.Go(func() error {
			clone.logger = log.FromContext(ctx).WithName("proxy server on port " + rankPort)
			// Configure handlers for this rank.
			clone.handler = clone.createRoutes()
			clone.setKVConnector()
			clone.setECConnector()

			return clone.startHTTP(ctx)
		})
	}
	return nil
}
