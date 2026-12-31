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

// Package compat declares the transfer compatibility attribute of an endpoint.
package compat

import (
	"slices"

	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
)

const (
	// CompatExtractorType is the plugin type identifier for the compatibility extractor.
	CompatExtractorType = "compat-extractor"
)

// DataKey returns the endpoint-attribute key of the Compat attribute that the compat-extractor
// instance producerName writes under attributeKey. An empty producerName selects the instance
// named compat-extractor.
func DataKey(attributeKey, producerName string) plugin.DataKey {
	return plugin.NewDataKey(attributeKey, CompatExtractorType).WithNonEmptyProducerName(producerName)
}

// Compat is the compatibility of an endpoint for one kind of data that endpoints transfer
// to each other, such as encoder cache or KV cache.
type Compat struct {
	// Key identifies the format of the data the endpoint writes and reads. Endpoints with equal
	// keys can exchange the data. Empty when the endpoint carries no key.
	Key string
	// Accepts lists the keys of the writing endpoints whose data the endpoint reads in addition
	// to its own key.
	Accepts []string
}

// Clone implements fwkdl.Cloneable.
func (c *Compat) Clone() fwkdl.Cloneable {
	if c == nil {
		return nil
	}
	return &Compat{Key: c.Key, Accepts: slices.Clone(c.Accepts)}
}

// CanRead reports whether an endpoint with compatibility c can read the data of an endpoint
// with compatibility writer. An endpoint without a key reads no data, and no endpoint reads the
// data of an endpoint without a key.
func (c *Compat) CanRead(writer *Compat) bool {
	if c == nil || writer == nil || c.Key == "" || writer.Key == "" {
		return false
	}
	return c.Key == writer.Key || slices.Contains(c.Accepts, writer.Key)
}
