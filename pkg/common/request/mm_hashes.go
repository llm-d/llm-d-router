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

package request

import (
	"errors"
	"fmt"
	"strings"
)

const (
	// MMHashesHeaderKey lists the hash of every media item of a native gRPC
	// call, so the EPP can route the call while the proxy sends its body
	// straight to the model server. The Coordinator sets it on encode calls,
	// which generate one token, and drops a client copy on ingress. The EPP
	// honors it only from a trusted caller and removes it before forwarding.
	MMHashesHeaderKey = "x-llm-d-mm-hashes"

	// RequestModelHeaderKey names the model of a call with MMHashesHeaderKey:
	// the LoRA adapter, or the base model without one.
	RequestModelHeaderKey = "x-llm-d-request-model"

	// BodyRequiredHeaderKey is set on the EPP's answer to a call that it cannot
	// route without the body. The Coordinator sends the call again without
	// MMHashesHeaderKey, and the proxy then streams the body to the EPP.
	BodyRequiredHeaderKey = "x-llm-d-body-required"
)

// MMHash is the hash of one media item.
type MMHash struct {
	// Modality of the item.
	Modality Modality
	// Hash is the item's hash in the request, unchanged.
	Hash string
}

// FormatMMHashes encodes hashes as the header value: comma-separated
// modality:hash entries in request order. It rejects what
// FormatMMPlaceholderSpans rejects in these two fields, and a value longer than
// maxBytes before anything is allocated for it.
func FormatMMHashes(hashes []MMHash, maxBytes int) (string, error) {
	size := max(len(hashes)-1, 0) // commas
	for i, h := range hashes {
		size += 1 + len(h.Modality) + len(h.Hash)
		if size > maxBytes {
			return "", fmt.Errorf("%d hashes need more than %d bytes", len(hashes), maxBytes)
		}
		if err := checkMMEntry(h.Modality, h.Hash); err != nil {
			return "", fmt.Errorf("item %d: %w", i, err)
		}
	}
	var b strings.Builder
	b.Grow(size)
	for i, h := range hashes {
		if i > 0 {
			b.WriteByte(',')
		}
		b.WriteString(string(h.Modality))
		b.WriteByte(':')
		b.WriteString(h.Hash)
	}
	return b.String(), nil
}

// ParseMMHashes decodes a header value. It rejects the whole value when an
// entry has no colon or an empty modality or hash.
func ParseMMHashes(value string) ([]MMHash, error) {
	if value == "" {
		return nil, errors.New("empty value")
	}
	hashes := make([]MMHash, 0, strings.Count(value, ",")+1)
	for entry := range strings.SplitSeq(value, ",") {
		// Only the first colon separates fields: a hash can hold colons.
		modality, hash, _ := strings.Cut(entry, ":")
		if modality == "" || hash == "" {
			return nil, fmt.Errorf("item %d: want modality:hash, got %q", len(hashes), entry)
		}
		hashes = append(hashes, MMHash{Modality: Modality(modality), Hash: hash})
	}
	return hashes, nil
}
