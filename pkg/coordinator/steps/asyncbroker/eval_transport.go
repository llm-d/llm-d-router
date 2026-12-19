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

package asyncbroker

import (
	"context"
	"fmt"
	"strings"

	"github.com/go-logr/logr"
	"github.com/redis/go-redis/v9"
)

// Built-in evaluation queue transport names. Valkey is wire-compatible with
// Redis and uses the same transport implementation.
const (
	evalTransportTypeRedis  = "redis"
	evalTransportTypeValkey = "valkey"
)

// evalTransport is the internal storage/queue transport backing durable
// evaluation queues (eval:primary and eval:shadow*). Implementations must be
// safe for concurrent use by multiple goroutines.
type evalTransport interface {
	// store persists rec to the named evaluation queue under entryKey
	// (tenant-scoped "<tenant>:<request_id>").
	store(ctx context.Context, queue, entryKey string, rec EvalRecord) error
	// close releases resources owned by the transport.
	close() error
}

type evalTransportDeps struct {
	primaryRedis redis.UniversalClient
	logger       logr.Logger
}

// evalTransportConfig selects and configures the internal evalTransport used
// for durable primary and shadow evaluation queues.
type evalTransportConfig struct {
	Type   string         `json:"type,omitempty"`
	Params map[string]any `json:"params,omitempty"`
}

func normalizeEvalTransportType(transportType string) string {
	t := strings.ToLower(strings.TrimSpace(transportType))
	if t == "" {
		return evalTransportTypeRedis
	}
	return t
}

func validateEvalTransportType(transportType string) error {
	switch normalizeEvalTransportType(transportType) {
	case evalTransportTypeRedis, evalTransportTypeValkey:
		return nil
	default:
		return fmt.Errorf("unknown eval_transport.type %q (supported: %s, %s)",
			transportType, evalTransportTypeRedis, evalTransportTypeValkey)
	}
}

func newEvalTransport(cfg *evalTransportConfig, deps evalTransportDeps) (evalTransport, error) {
	var rawType string
	var params map[string]any
	if cfg != nil {
		rawType = cfg.Type
		params = cfg.Params
	}
	switch normalizeEvalTransportType(rawType) {
	case evalTransportTypeRedis, evalTransportTypeValkey:
		return newRedisEvalTransport(params, deps)
	default:
		return nil, fmt.Errorf("unknown eval_transport.type %q (supported: %s, %s)",
			rawType, evalTransportTypeRedis, evalTransportTypeValkey)
	}
}
