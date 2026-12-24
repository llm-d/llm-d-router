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

package loadsnapshot

import (
	"fmt"
	"time"

	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/labels"
)

const (
	defaultStalenessTTL      = 3 * time.Second
	defaultMinIdleTimeout    = 15 * time.Second
	defaultDialTimeout       = 5 * time.Second
	defaultReconnectMinDelay = 200 * time.Millisecond
	defaultReconnectMaxDelay = 5 * time.Second
)

// Config configures load-snapshot-source.
type Config struct {
	// SocketPort sets the ZMQ PUB base TCP port on each engine pod. Like
	// kv-events-source, each endpoint's target port is offset by its data-parallel
	// rank (socketPort + rankIndex). Must be in [1, 65535].
	SocketPort int `json:"socketPort"`

	// Topic overrides the ZMQ SUB topic filter. Empty defaults to
	// DefaultSGLangLoadTopic ("load").
	Topic string `json:"topic,omitempty"`

	// StalenessTTL sets the freshness lease stamped onto each LoadSnapshot
	// (recommended 3x the engine publish interval). Default: 3s.
	StalenessTTL *metav1.Duration `json:"stalenessTTL,omitempty"`

	// PodLabelSelector optionally restricts subscriptions to endpoints whose
	// labels match this Kubernetes label selector. Empty matches all endpoints.
	PodLabelSelector string `json:"podLabelSelector,omitempty"`
}

type resolvedConfig struct {
	socketPort   int
	topic        string
	stalenessTTL time.Duration
	idleTimeout  time.Duration
	dialTimeout  time.Duration
	selector     labels.Selector
	reconnectMin time.Duration
	reconnectMax time.Duration
}

func (c Config) resolve() (resolvedConfig, error) {
	out := resolvedConfig{
		socketPort:   c.SocketPort,
		topic:        c.Topic,
		stalenessTTL: defaultStalenessTTL,
		dialTimeout:  defaultDialTimeout,
		selector:     labels.Everything(),
		reconnectMin: defaultReconnectMinDelay,
		reconnectMax: defaultReconnectMaxDelay,
	}

	if out.socketPort <= 0 || out.socketPort > 65535 {
		return out, fmt.Errorf("socketPort must be in [1, 65535], got %d", out.socketPort)
	}

	if c.StalenessTTL != nil {
		if c.StalenessTTL.Duration <= 0 {
			return out, fmt.Errorf("stalenessTTL must be > 0, got %v", c.StalenessTTL.Duration)
		}
		out.stalenessTTL = c.StalenessTTL.Duration
	}
	out.idleTimeout = max(5*out.stalenessTTL, defaultMinIdleTimeout)

	if c.PodLabelSelector != "" {
		sel, err := labels.Parse(c.PodLabelSelector)
		if err != nil {
			return out, fmt.Errorf("invalid podLabelSelector %q: %w", c.PodLabelSelector, err)
		}
		out.selector = sel
	}

	return out, nil
}
