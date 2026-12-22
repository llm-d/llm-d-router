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

package server

import (
	"errors"
	"fmt"
	"mime"
	"slices"

	reqcommon "github.com/llm-d/llm-d-router/pkg/common/request"
	"github.com/llm-d/llm-d-router/pkg/coordinator/config"
	"github.com/llm-d/llm-d-router/pkg/coordinator/pipeline"
)

// bodyCodecPaths lists the routes server.body_codecs can name: the steps
// select request and response formats by path, and these paths determine them
// exactly. The generate routes are excluded because the gRPC worker protocol
// converts their body to protobuf.
var bodyCodecPaths = []string{
	reqcommon.PathChatCompletions,
	reqcommon.PathCompletions,
	reqcommon.PathResponses,
	reqcommon.PathMessages,
}

// bodyCodecRoutes maps an inference route to the body codecs configured for
// it. A route has at most one codec per media type.
type bodyCodecRoutes map[string][]pipeline.BodyCodec

func newBodyCodecRoutes(routes []config.BodyCodecRoute, hasSteps bool) (bodyCodecRoutes, error) {
	if len(routes) > 0 && !hasSteps {
		return nil, errors.New("requires at least one pipeline step")
	}
	out := make(bodyCodecRoutes, len(routes))
	for _, route := range routes {
		if !slices.Contains(bodyCodecPaths, route.Path) {
			return nil, fmt.Errorf("path %q is not one of %v", route.Path, bodyCodecPaths)
		}
		if route.Codec == pipeline.JSONBodyCodecName {
			return nil, fmt.Errorf("path %q: codec %q is the default for every request", route.Path, route.Codec)
		}
		codec, ok := pipeline.LookupBodyCodec(route.Codec)
		if !ok {
			return nil, fmt.Errorf("path %q: unknown codec %q", route.Path, route.Codec)
		}
		for _, existing := range out[route.Path] {
			if existing.MediaType() == codec.MediaType() {
				return nil, fmt.Errorf("path %q: more than one codec for media type %q", route.Path, codec.MediaType())
			}
		}
		out[route.Path] = append(out[route.Path], codec)
	}
	return out, nil
}

// codecFor returns the codec configured for path whose media type matches
// contentType, or nil when the request uses the JSON codec.
func (b bodyCodecRoutes) codecFor(path, contentType string) pipeline.BodyCodec {
	codecs := b[path]
	if len(codecs) == 0 || contentType == "" {
		return nil
	}
	mediaType, _, err := mime.ParseMediaType(contentType)
	if err != nil {
		return nil
	}
	for _, codec := range codecs {
		if codec.MediaType() == mediaType {
			return codec
		}
	}
	return nil
}
