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
	"errors"
	"fmt"
	"slices"
	"strings"
	"sync"

	"github.com/go-logr/logr"
	"github.com/redis/go-redis/v9"
)

// Built-in evaluation queue transport names. Valkey is wire-compatible with
// Redis and uses the same transport implementation.
const (
	evalTransportTypeRedis  = "redis"
	evalTransportTypeValkey = "valkey"
)

// errEvalLookupUnsupported may be returned by evalTransport.exists on
// write-only/append-only transports that cannot query whether an entry key has
// already been stored.
var errEvalLookupUnsupported = errors.New("eval transport does not support entry lookup")

// evalTransport is the internal pluggable storage/queue transport backing
// durable evaluation queues (eval:primary and eval:shadow*). Implementations
// must be safe for concurrent use by multiple goroutines.
type evalTransport interface {
	// store persists rec to the named evaluation queue under entryKey
	// (tenant-scoped "<tenant>:<request_id>").
	store(ctx context.Context, queue, entryKey string, rec EvalRecord) error
	// exists reports whether entryKey has been recorded in queue. Write-only
	// transports may return false, errEvalLookupUnsupported.
	exists(ctx context.Context, queue, entryKey string) (bool, error)
	// close releases resources owned by the transport.
	close() error
}

type evalTransportDeps struct {
	primaryRedis redis.UniversalClient
	logger       logr.Logger
}

type evalTransportFactory func(params map[string]any, deps evalTransportDeps) (evalTransport, error)

// evalTransportConfig selects and configures the internal evalTransport used
// for durable primary and shadow evaluation queues.
type evalTransportConfig struct {
	Type   string         `json:"type,omitempty"`
	Params map[string]any `json:"params,omitempty"`
}

var (
	evalTransportMu       sync.RWMutex
	evalTransportRegistry = map[string]evalTransportFactory{}
)

func registerEvalTransport(name string, factory evalTransportFactory) {
	key := strings.ToLower(strings.TrimSpace(name))
	if key == "" {
		panic("asyncbroker: eval transport name must not be empty")
	}
	if factory == nil {
		panic(fmt.Sprintf("asyncbroker: eval transport %q factory must not be nil", key))
	}
	evalTransportMu.Lock()
	defer evalTransportMu.Unlock()
	evalTransportRegistry[key] = factory
}

func registeredEvalTransports() []string {
	evalTransportMu.RLock()
	defer evalTransportMu.RUnlock()
	names := make([]string, 0, len(evalTransportRegistry))
	for k := range evalTransportRegistry {
		names = append(names, k)
	}
	slices.Sort(names)
	return names
}

func lookupEvalTransportFactory(name string) (evalTransportFactory, bool) {
	evalTransportMu.RLock()
	defer evalTransportMu.RUnlock()
	f, ok := evalTransportRegistry[strings.ToLower(strings.TrimSpace(name))]
	return f, ok
}

func newEvalTransport(cfg *evalTransportConfig, deps evalTransportDeps) (evalTransport, error) {
	transportType := evalTransportTypeRedis
	var params map[string]any
	if cfg != nil {
		if cfg.Type != "" {
			transportType = cfg.Type
		}
		params = cfg.Params
	}
	factory, ok := lookupEvalTransportFactory(transportType)
	if !ok {
		return nil, fmt.Errorf("unknown eval_transport.type %q (supported: %s)",
			transportType, strings.Join(registeredEvalTransports(), ", "))
	}
	return factory(params, deps)
}
