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

package pipeline

import (
	"fmt"
	"net/http"

	reqcommon "github.com/llm-d/llm-d-router/pkg/common/request"
)

// JSONBodyCodecName names the built-in JSON body codec. It decodes every
// request on a route that has no other codec configured for the request's
// Content-Type.
const JSONBodyCodecName = "json"

// BodyCodec converts an HTTP inference request body between its wire encoding
// and the map that pipeline steps read and mutate (RequestContext.Body).
//
// Decode returns the API request as the map plus opaque state. Encode receives
// a map that steps may have changed and the same state, and returns the wire
// body. The map holds the API request in the shape of its JSON encoding, and
// the fields that pipeline steps read must have the value types
// DecodeJSONRequestBody produces. Every field a step can read or write lives in
// the map. The state carries only bytes outside the API request, such as large
// binary payloads, that Encode re-emits unchanged.
//
// A codec is shared by concurrent requests and must not keep per-request state
// outside the state value it returns.
type BodyCodec interface {
	// MediaType is the Content-Type media type, lower case and without
	// parameters, of the request bodies the codec decodes.
	MediaType() string
	// Decode parses raw, the request body as the client sent it, with header,
	// the client's request headers. The returned map and state may alias raw;
	// neither the codec nor its callers modify raw.
	Decode(raw []byte, header http.Header) (DecodedBody, error)
	// Encode builds the wire body for body and the state Decode returned.
	Encode(body map[string]any, state any) (EncodedBody, error)
}

// DecodedBody is the result of BodyCodec.Decode.
type DecodedBody struct {
	// Body is the API request. It must not be nil.
	Body map[string]any
	// State is passed unchanged to every Encode call for the request.
	State any
}

// EncodedBody is the result of BodyCodec.Encode.
type EncodedBody struct {
	// Segments concatenate to the wire body. Outbound requests send them with
	// reqcommon.SetSegmentedBody, which also sets the request's Content-Length
	// to their total length, so a segment that aliases the client's body is
	// forwarded without being copied. Callers do not modify segments.
	Segments [][]byte
	// ContentType is the Content-Type header value of the wire body.
	ContentType string
}

var bodyCodecs = map[string]BodyCodec{
	JSONBodyCodecName: jsonBodyCodec{},
}

// RegisterBodyCodec adds a body codec under name. Call it from an init
// function; it panics on an empty name, a nil codec, or a name already
// registered.
func RegisterBodyCodec(name string, codec BodyCodec) {
	if name == "" || codec == nil {
		panic("pipeline: RegisterBodyCodec requires a name and a codec")
	}
	if _, dup := bodyCodecs[name]; dup {
		panic(fmt.Sprintf("pipeline: body codec %q is already registered", name))
	}
	bodyCodecs[name] = codec
}

// LookupBodyCodec returns the body codec registered under name.
func LookupBodyCodec(name string) (BodyCodec, bool) {
	codec, ok := bodyCodecs[name]
	return codec, ok
}

// DefaultBodyCodec returns the built-in JSON body codec.
func DefaultBodyCodec() BodyCodec {
	return jsonBodyCodec{}
}

// inspectedRequestFields lists the top-level request fields the handler and
// the pipeline steps read as Go values; see reqcommon.DecodeRequestBody for why
// every other field stays raw. The steps that read messages or input decode
// them on use (promptItems).
var inspectedRequestFields = map[string]struct{}{
	reqcommon.FieldModel:          {},
	reqcommon.FieldStream:         {},
	"prompt":                      {},
	"token_ids":                   {},
	reqcommon.FieldSamplingParams: {},
	"features":                    {},
}

// DecodeJSONRequestBody parses a JSON object request body into the map that
// pipeline steps read, decoding only the fields they inspect. A codec whose
// wire format embeds a JSON request object decodes it with this function.
func DecodeJSONRequestBody(raw []byte) (map[string]any, error) {
	return reqcommon.DecodeRequestBody(raw, inspectedRequestFields)
}

type jsonBodyCodec struct{}

func (jsonBodyCodec) MediaType() string { return reqcommon.ContentTypeJSON }

func (jsonBodyCodec) Decode(raw []byte, _ http.Header) (DecodedBody, error) {
	body, err := DecodeJSONRequestBody(raw)
	return DecodedBody{Body: body}, err
}

func (jsonBodyCodec) Encode(body map[string]any, _ any) (EncodedBody, error) {
	segments, err := reqcommon.MarshalRequestBodySegments(body)
	if err != nil {
		return EncodedBody{}, err
	}
	return EncodedBody{Segments: segments, ContentType: reqcommon.ContentTypeJSON}, nil
}

// EncodeBody encodes body, the client's API request as a step rebuilt it, with
// the request's body codec, for an outbound request to the client's API path.
func (rc *RequestContext) EncodeBody(body map[string]any) (EncodedBody, error) {
	if rc.BodyCodec == nil {
		return jsonBodyCodec{}.Encode(body, nil)
	}
	return rc.BodyCodec.Encode(body, rc.BodyCodecState)
}

// HasDefaultBodyCodec reports whether the request body uses the JSON codec.
func (rc *RequestContext) HasDefaultBodyCodec() bool {
	if rc.BodyCodec == nil {
		return true
	}
	_, ok := rc.BodyCodec.(jsonBodyCodec)
	return ok
}
