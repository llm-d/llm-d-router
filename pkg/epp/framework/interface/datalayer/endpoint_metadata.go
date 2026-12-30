/*
Copyright 2025 The Kubernetes Authors.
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

package datalayer

import (
	"fmt"
	"maps"

	"k8s.io/apimachinery/pkg/types"

	"github.com/llm-d/llm-d-router/pkg/common/routing"
)

// ID uniquely identifies an endpoint. It aliases types.NamespacedName so the identity
// can later move off the Kubernetes-specific type without churning datastore keys.
// Every discovery source must set it uniquely.
type ID = types.NamespacedName

const (
	// DataParallelSizeLocalAnnotation sets the number of data-parallel ranks a
	// model server serves behind its single target port. Discovery that reads
	// it (Pod discovery and endpointslice-discovery) turns each such server
	// into one endpoint per rank, with the rank in RankIndex and RankByHeader
	// set.
	// Example: "4"
	DataParallelSizeLocalAnnotation = "llm-d.ai/data-parallel-size-local"

	// MaxDataParallelSizeLocal is the largest accepted
	// DataParallelSizeLocalAnnotation value. Each rank is an endpoint with its
	// own metrics collector, so a mistyped value must not create thousands of
	// them.
	MaxDataParallelSizeLocal = 64
)

// EndpointMetadata describes an inference endpoint.
type EndpointMetadata struct {
	// ID is the endpoint's unique identity, and the datastore key.
	ID      ID
	Name    string
	Address string
	// NodeAddress is the node IP hosting this pod (pod.Status.HostIP).
	// Empty for non-Kubernetes discovery sources (e.g. file discovery).
	NodeAddress string
	Port        string
	MetricsHost string
	// Labels is the endpoint's matching/filtering vocabulary: selector
	// matching (InferencePool), bylabel filters, and special-purpose keys
	// with producer-level handling (metricsAddress/metricsPort).
	Labels map[string]string
	// Attributes holds discovery-declared request-shaping data for the
	// endpoint (e.g. a file-discovery entry's attributes section: routing
	// hints like pathPrefix/model that plugins stamp onto outgoing
	// requests), surfaced by the attributes-producer extractor. Kept
	// separate from Labels so request-shaping data never becomes a
	// selector key — and selector labels are never stamped onto requests.
	Attributes map[string]string
	// RankIndex is this endpoint's rank: its position in the pool's TargetPorts,
	// or its data-parallel rank when RankByHeader is set (global when a
	// data-parallel group spans pods).
	RankIndex int
	// RankByHeader reports that the model server serves several data-parallel
	// ranks behind Port and runs a request on the rank that the
	// x-data-parallel-rank request header names. The EPP sends RankIndex in
	// that header.
	RankByHeader bool
	// RankSpace declares the coordinate space of RankIndex when RankByHeader is
	// true ("local" or "global"). Empty when a discovery source does not
	// declare a rank space.
	RankSpace routing.DataParallelRankSpace
	// ZMQPort is the exact KV-events socket port, overriding the
	// configured socket port plus RankIndex. Zero means unset.
	ZMQPort int
}

// String returns a string representation of the endpoint.
func (epm *EndpointMetadata) String() string {
	if epm == nil {
		return ""
	}
	return fmt.Sprintf("%+v", *epm)
}

// Clone returns a full copy of the object.
func (epm *EndpointMetadata) Clone() *EndpointMetadata {
	if epm == nil {
		return nil
	}

	clonedLabels := make(map[string]string, len(epm.Labels))
	maps.Copy(clonedLabels, epm.Labels)
	clonedAttributes := make(map[string]string, len(epm.Attributes))
	maps.Copy(clonedAttributes, epm.Attributes)
	return &EndpointMetadata{
		ID: types.NamespacedName{
			Name:      epm.ID.Name,
			Namespace: epm.ID.Namespace,
		},
		Name:         epm.Name,
		Address:      epm.Address,
		NodeAddress:  epm.NodeAddress,
		Port:         epm.Port,
		MetricsHost:  epm.MetricsHost,
		Labels:       clonedLabels,
		Attributes:   clonedAttributes,
		RankIndex:    epm.RankIndex,
		RankByHeader: epm.RankByHeader,
		RankSpace:    epm.RankSpace,
		ZMQPort:      epm.ZMQPort,
	}
}

// Equal reports whether two EndpointMetadata values describe the same endpoint
// metadata. A nil map and an empty map are treated as equal.
func (epm *EndpointMetadata) Equal(other *EndpointMetadata) bool {
	if epm == nil || other == nil {
		return epm == other
	}
	return epm.ID == other.ID &&
		epm.Name == other.Name &&
		epm.Address == other.Address &&
		epm.NodeAddress == other.NodeAddress &&
		epm.Port == other.Port &&
		epm.MetricsHost == other.MetricsHost &&
		epm.RankIndex == other.RankIndex &&
		epm.RankByHeader == other.RankByHeader &&
		epm.RankSpace == other.RankSpace &&
		epm.ZMQPort == other.ZMQPort &&
		maps.Equal(epm.Labels, other.Labels) &&
		maps.Equal(epm.Attributes, other.Attributes)
}

// GetRankIndex returns the rank index of this endpoint within the pool's
// TargetPorts list.
func (epm *EndpointMetadata) GetRankIndex() int {
	if epm == nil {
		return 0
	}
	return epm.RankIndex
}

// GetID returns the endpoint's unique identity.
func (epm *EndpointMetadata) GetID() ID {
	return epm.ID
}

// GetNamespacedName returns the endpoint's unique identity as a types.NamespacedName.
func (epm *EndpointMetadata) GetNamespacedName() types.NamespacedName {
	if epm == nil {
		return types.NamespacedName{}
	}
	return epm.ID
}

// GetIPAddress returns the Endpoint's IP address.
func (epm *EndpointMetadata) GetIPAddress() string {
	return epm.Address
}

// GetNodeAddress returns the IP of the node hosting this endpoint.
func (epm *EndpointMetadata) GetNodeAddress() string {
	if epm == nil {
		return ""
	}
	return epm.NodeAddress
}

// GetPort returns the Endpoint's inference port.
func (epm *EndpointMetadata) GetPort() string {
	return epm.Port
}

// GetMetricsHost returns the Endpoint's metrics host (ip:port)
func (epm *EndpointMetadata) GetMetricsHost() string {
	return epm.MetricsHost
}
