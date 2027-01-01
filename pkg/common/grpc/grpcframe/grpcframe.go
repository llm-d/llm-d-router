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

package grpcframe

import (
	"encoding/binary"
	"errors"
	"fmt"
	"io"
	"math"
	"net/http"
	"net/url"
	"slices"
	"strconv"
	"strings"
	"sync"

	"google.golang.org/grpc/codes"
	"google.golang.org/protobuf/proto"

	reqcommon "github.com/llm-d/llm-d-router/pkg/common/request"
)

const (
	// HeaderLen is the length in bytes of a gRPC length-prefixed message header:
	// a 1-byte compression flag followed by a 4-byte big-endian message length.
	HeaderLen = 5
	// MediaType is the base HTTP Content-Type media type for gRPC over HTTP/2.
	MediaType = "application/grpc"
	// HeaderStatus names the gRPC status code header/trailer.
	HeaderStatus = "grpc-status"
	// HeaderMessage names the percent-encoded gRPC error message header/trailer.
	HeaderMessage = "grpc-message"
	// HeaderStatusDetailsBin names the base64-encoded google.rpc.Status trailer.
	HeaderStatusDetailsBin = "grpc-status-details-bin"
	// HeaderEncoding names the gRPC message compression header.
	HeaderEncoding = "grpc-encoding"
	// HeaderTE names the HTTP TE header; gRPC over HTTP/2 requires "te: trailers".
	HeaderTE = "te"
	// StatusOK is the wire representation of codes.OK ("0").
	StatusOK = "0"
	// MaxPayloadLen is the largest payload a frame can carry: the 4-byte length
	// prefix bounds it, and HeaderLen+MaxPayloadLen must fit in an int.
	MaxPayloadLen = min(math.MaxUint32, math.MaxInt-HeaderLen)
	// readMessageInitialCap bounds the first allocation ReadMessage makes for a
	// frame, so a header that declares a large frame does not reserve the
	// memory before the payload arrives.
	readMessageInitialCap = 1 << 20
)

var (
	// ErrCompressed reports a gRPC frame with the compression flag set.
	ErrCompressed = errors.New("compressed gRPC payload is not supported")
	// ErrTooLarge reports a gRPC request body or frame over the size limit.
	ErrTooLarge = errors.New("gRPC request body too large")
	// ErrMalformed reports a truncated gRPC frame or data after the frame.
	ErrMalformed = errors.New("invalid gRPC frame")

	// statusKeys, messageKeys, and detailsBinKeys are the map keys under
	// which each gRPC status header can appear, computed once so lookups do
	// not allocate per call. http.CanonicalHeaderKey leaves keys containing
	// ':' unchanged, so httputil.ReverseProxy (TrailerPrefix + "Grpc-Status")
	// and direct callers (TrailerPrefix + HeaderStatus) store distinct map
	// keys.
	statusKeys     = headerKeys(HeaderStatus)
	messageKeys    = headerKeys(HeaderMessage)
	detailsBinKeys = headerKeys(HeaderStatusDetailsBin)

	statusHeaders = [...]struct {
		name    string
		trailer string
		keys    *[3]string
	}{
		{HeaderStatus, http.TrailerPrefix + HeaderStatus, &statusKeys},
		{HeaderMessage, http.TrailerPrefix + HeaderMessage, &messageKeys},
		{HeaderStatusDetailsBin, http.TrailerPrefix + HeaderStatusDetailsBin, &detailsBinKeys},
	}
)

func headerKeys(name string) [3]string {
	canonical := http.CanonicalHeaderKey(name)
	return [3]string{canonical, http.TrailerPrefix + canonical, http.TrailerPrefix + name}
}

// IsContentType reports whether contentType is a gRPC media type
// ("application/grpc" or "application/grpc+<subtype>").
func IsContentType(contentType string) bool {
	mediaType, _, _ := strings.Cut(contentType, ";")
	mediaType = strings.TrimSpace(mediaType)
	return len(mediaType) >= len(MediaType) &&
		strings.EqualFold(mediaType[:len(MediaType)], MediaType) &&
		(len(mediaType) == len(MediaType) || mediaType[len(MediaType)] == '+')
}

// HasTETrailers reports whether value contains the "trailers" TE coding
// (case-insensitively, ignoring optional parameters). Python grpcio drops
// content-type without validating it and keys only on te: trailers.
func HasTETrailers(value string) bool {
	for token := range strings.SplitSeq(value, ",") {
		name, _, _ := strings.Cut(token, ";")
		if strings.EqualFold(strings.TrimSpace(name), "trailers") {
			return true
		}
	}
	return false
}

// HasPackageQualifiedMethodPath reports whether path ends with a
// package-qualified gRPC full method suffix "/package.Service/Method" (two
// non-empty trailing segments, with "." inside the service segment). Checking
// the last two segments covers routes where a gateway strips a path prefix
// after ext_proc runs, while keeping HTTP paths such as /v1/models or
// /v1/embeddings with "te: trailers" out of the gRPC allowlist.
func HasPackageQualifiedMethodPath(path string) bool {
	if !strings.HasPrefix(path, "/") {
		return false
	}
	lastSlash := strings.LastIndexByte(path, '/')
	if lastSlash <= 0 || lastSlash == len(path)-1 {
		return false
	}
	prevSlash := strings.LastIndexByte(path[:lastSlash], '/')
	if prevSlash < 0 {
		return false
	}
	service := path[prevSlash+1 : lastSlash]
	return len(service) >= 3 && service[0] != '.' && service[len(service)-1] != '.' && strings.Contains(service, ".")
}

// Status extracts the gRPC status code string from an HTTP header or trailer
// map, including unannounced HTTP/2 trailers prefixed with http.TrailerPrefix.
func Status(h http.Header) (string, bool) {
	v := firstValue(h, &statusKeys)
	return v, v != ""
}

// Message returns the grpc-message value from h, or "" when it is absent. It
// reads the same key forms as Status.
func Message(h http.Header) string {
	return firstValue(h, &messageKeys)
}

// StatusDetailsBin returns the grpc-status-details-bin value from h, or ""
// when it is absent. It reads the same key forms as Status.
func StatusDetailsBin(h http.Header) string {
	return firstValue(h, &detailsBinKeys)
}

func firstValue(h http.Header, keys *[3]string) string {
	for _, key := range keys {
		if v := firstNonEmpty(h[key]); v != "" {
			return v
		}
	}
	return ""
}

// HasErrorStatus reports whether h carries a non-OK gRPC status code.
func HasErrorStatus(h http.Header) bool {
	code, ok := Status(h)
	return ok && code != StatusOK
}

// httpStatuses maps each gRPC status code to the HTTP status a gRPC-to-HTTP
// gateway answers it with, per the mapping the gRPC HTTP/2 specification
// defines (grpc/grpc PROTOCOL-HTTP2.md, "HTTP to gRPC Status Code Mapping",
// read in reverse). The EPP uses it to classify a gRPC model server response
// by the HTTP status its grpc-status corresponds to.
var httpStatuses = [...]int{
	codes.OK:                 http.StatusOK,
	codes.Canceled:           499, // StatusClientClosedRequestName in Envoy; no Go constant
	codes.Unknown:            http.StatusInternalServerError,
	codes.InvalidArgument:    http.StatusBadRequest,
	codes.DeadlineExceeded:   http.StatusGatewayTimeout,
	codes.NotFound:           http.StatusNotFound,
	codes.AlreadyExists:      http.StatusConflict,
	codes.PermissionDenied:   http.StatusForbidden,
	codes.ResourceExhausted:  http.StatusTooManyRequests,
	codes.FailedPrecondition: http.StatusBadRequest,
	codes.Aborted:            http.StatusConflict,
	codes.OutOfRange:         http.StatusBadRequest,
	codes.Unimplemented:      http.StatusNotImplemented,
	codes.Internal:           http.StatusInternalServerError,
	codes.Unavailable:        http.StatusServiceUnavailable,
	codes.DataLoss:           http.StatusInternalServerError,
	codes.Unauthenticated:    http.StatusUnauthorized,
}

// HTTPStatus returns the HTTP status the grpc-status value corresponds to.
// A value that does not name a code maps to 500, the status of INTERNAL and
// UNKNOWN, so an unreadable status is still classified as a server error.
func HTTPStatus(status string) int {
	code, err := strconv.ParseUint(status, 10, 32)
	// The bound is checked on the parsed value: converting to int first could
	// wrap a value above math.MaxInt32 on a 32-bit platform.
	if err != nil || code >= uint64(len(httpStatuses)) || httpStatuses[code] == 0 {
		return http.StatusInternalServerError
	}
	return httpStatuses[code]
}

// CopyTrailers copies gRPC status trailers from src onto dst using
// http.TrailerPrefix so net/http emits them as HTTP/2 trailers after body writes.
func CopyTrailers(dst, src http.Header) {
	for _, sh := range statusHeaders {
		for _, key := range sh.keys {
			for _, val := range src[key] {
				dst.Add(sh.trailer, val)
			}
		}
	}
}

// CopyStatusHeaders copies gRPC status headers and trailers from src onto dst
// as plain response headers, for a trailers-only gRPC response.
func CopyStatusHeaders(dst, src http.Header) {
	for _, sh := range statusHeaders {
		for _, key := range sh.keys {
			for _, val := range src[key] {
				dst.Add(sh.name, val)
			}
		}
	}
}

// WriteError writes a trailers-only gRPC error response to w.
func WriteError(w http.ResponseWriter, code codes.Code, msg string) {
	h := w.Header()
	h.Set(reqcommon.HeaderContentType, MediaType)
	h.Set(HeaderStatus, strconv.FormatUint(uint64(code), 10))
	if msg != "" {
		h.Set(HeaderMessage, EncodeStatusMessage(msg))
	}
	w.WriteHeader(http.StatusOK)
}

func firstNonEmpty(vals []string) string {
	for _, v := range vals {
		if trimmed := strings.TrimSpace(v); trimmed != "" {
			return trimmed
		}
	}
	return ""
}

// EncodeStatusMessage percent-encodes bytes outside unescaped printable ASCII
// per the gRPC over HTTP/2 specification.
func EncodeStatusMessage(msg string) string {
	const hexUpper = "0123456789ABCDEF"
	var b strings.Builder
	b.Grow(len(msg))
	for i := 0; i < len(msg); i++ {
		c := msg[i]
		if c >= 0x20 && c <= 0x7E && c != '%' {
			b.WriteByte(c)
			continue
		}
		b.WriteByte('%')
		b.WriteByte(hexUpper[c>>4])
		b.WriteByte(hexUpper[c&0x0F])
	}
	return b.String()
}

// DecodeStatusMessage decodes a grpc-message value. A value with an invalid
// escape is returned as is, as the gRPC over HTTP/2 specification allows.
func DecodeStatusMessage(msg string) string {
	decoded, err := url.PathUnescape(msg)
	if err != nil {
		return msg
	}
	return decoded
}

func parseFrameHeader(header []byte) (uint32, error) {
	if len(header) < HeaderLen {
		return 0, fmt.Errorf("invalid gRPC frame: expected at least %d bytes for header, got %d", HeaderLen, len(header))
	}
	if header[0] != 0 {
		// TODO(#895): handle compressed payload.
		return 0, ErrCompressed
	}
	return binary.BigEndian.Uint32(header[1:HeaderLen]), nil
}

// ReadFrame reads a single uncompressed gRPC frame from r and returns its
// payload bytes. It returns io.EOF when r ends cleanly on a frame boundary.
// When maxPayloadBytes > 0, frames declaring a larger payload are rejected
// before allocating the payload buffer.
func ReadFrame(r io.Reader, maxPayloadBytes int) ([]byte, error) {
	var header [HeaderLen]byte
	_, err := io.ReadFull(r, header[:])
	if errors.Is(err, io.EOF) {
		return nil, io.EOF
	}
	if err != nil {
		return nil, fmt.Errorf("read gRPC frame header: %w", err)
	}
	msgLen, err := checkFrameHeader(header[:], maxPayloadBytes)
	if err != nil {
		return nil, err
	}
	payload := make([]byte, msgLen)
	if _, err := io.ReadFull(r, payload); err != nil {
		return nil, fmt.Errorf("read gRPC frame payload: %w", truncatedPayload(err))
	}
	return payload, nil
}

// truncatedPayload maps the io.EOF that io.ReadFull returns for a payload read
// that got no bytes to io.ErrUnexpectedEOF. A frame header followed by end of
// stream is a truncated frame, not a clean end, and callers test for io.EOF to
// detect a clean end.
func truncatedPayload(err error) error {
	if errors.Is(err, io.EOF) {
		return io.ErrUnexpectedEOF
	}
	return err
}

// checkFrameHeader parses header and checks the declared payload length
// against maxPayloadBytes (when > 0) and math.MaxInt-HeaderLen.
func checkFrameHeader(header []byte, maxPayloadBytes int) (int, error) {
	msgLen, err := parseFrameHeader(header)
	if err != nil {
		return 0, err
	}
	if maxPayloadBytes > 0 && uint64(msgLen) > uint64(maxPayloadBytes) {
		return 0, fmt.Errorf("gRPC frame payload %d bytes exceeds limit %d: %w", msgLen, maxPayloadBytes, ErrTooLarge)
	}
	if uint64(msgLen) > uint64(MaxPayloadLen) {
		return 0, fmt.Errorf("gRPC frame payload %d bytes overflows int", msgLen)
	}
	return int(msgLen), nil //#nosec G115 -- guarded by MaxPayloadLen check above
}

// Reader reads uncompressed gRPC frames from a stream into one reused
// buffer, so a long server stream does not allocate per frame.
type Reader struct {
	r               io.Reader
	maxPayloadBytes int
	buf             []byte
}

const (
	// readerInitialBuf is the initial frame buffer size of a Reader.
	readerInitialBuf = 4096
	// readerMaxPooledBuf bounds the buffer a released Reader keeps for reuse,
	// so one large frame does not pin its buffer in the pool.
	readerMaxPooledBuf = 1 << 20
)

var readerPool = sync.Pool{
	New: func() any {
		return &Reader{buf: make([]byte, HeaderLen, readerInitialBuf)}
	},
}

// NewReader returns a Reader for r, with a buffer taken from a pool. When
// maxPayloadBytes > 0, frames that declare a larger payload are rejected
// before the buffer grows. Call Release when the stream is done.
func NewReader(r io.Reader, maxPayloadBytes int) *Reader {
	fr := readerPool.Get().(*Reader)
	fr.r = r
	fr.maxPayloadBytes = maxPayloadBytes
	return fr
}

// Release returns the Reader's buffer to the pool. The Reader and any frame
// returned by Next must not be used after Release.
func (fr *Reader) Release() {
	if cap(fr.buf) > readerMaxPooledBuf {
		return
	}
	fr.r = nil
	fr.maxPayloadBytes = 0
	fr.buf = fr.buf[:HeaderLen]
	readerPool.Put(fr)
}

// Next reads the next frame and returns it with its 5-byte header, ready to
// write to another gRPC stream as is. Use frame[HeaderLen:] for the payload.
// The returned slice is valid only until the next call to Next. Next returns
// io.EOF when the stream ends cleanly on a frame boundary.
func (fr *Reader) Next() ([]byte, error) {
	header := fr.buf[:HeaderLen]
	_, err := io.ReadFull(fr.r, header)
	if errors.Is(err, io.EOF) {
		return nil, io.EOF
	}
	if err != nil {
		return nil, fmt.Errorf("read gRPC frame header: %w", err)
	}
	msgLen, err := checkFrameHeader(header, fr.maxPayloadBytes)
	if err != nil {
		return nil, err
	}
	frame := slices.Grow(header, msgLen)[:HeaderLen+msgLen]
	if _, err := io.ReadFull(fr.r, frame[HeaderLen:]); err != nil {
		return nil, fmt.Errorf("read gRPC frame payload: %w", truncatedPayload(err))
	}
	fr.buf = frame
	return frame, nil
}

// ReadMessage reads a request body that must hold exactly one uncompressed
// gRPC frame of at most maxFrameBytes bytes, header included. It returns
// ErrCompressed for a compressed frame and ErrTooLarge for a frame that
// declares more than maxFrameBytes, before it reads the payload. It returns
// ErrMalformed for a truncated frame or trailing data. Other errors come
// from r.
//
// The buffer grows with the bytes received, by doubling from at most
// readMessageInitialCap up to the declared size, so a header that declares a
// large frame and then stalls holds no more memory than it has sent. The last
// allocation is exact, so a frame larger than readMessageInitialCap costs at
// most one extra copy of its bytes.
func ReadMessage(r io.Reader, maxFrameBytes int64) ([]byte, error) {
	var header [HeaderLen]byte
	if _, err := io.ReadFull(r, header[:]); err != nil {
		return nil, malformedOrReadError(err)
	}
	msgLen, err := parseFrameHeader(header[:])
	if err != nil {
		return nil, err
	}
	if int64(HeaderLen)+int64(msgLen) > maxFrameBytes || uint64(msgLen) > uint64(MaxPayloadLen) {
		return nil, ErrTooLarge
	}
	total := HeaderLen + int(msgLen) //#nosec G115 -- guarded by MaxPayloadLen check above
	frame := make([]byte, HeaderLen, min(total, readMessageInitialCap))
	copy(frame, header[:])
	for len(frame) < total {
		if len(frame) == cap(frame) {
			// Double, capped at the declared size, with an exact make so the
			// final buffer carries no size-class slack.
			grown := make([]byte, len(frame), min(total, 2*len(frame)))
			copy(grown, frame)
			frame = grown
		}
		next := frame[len(frame):min(cap(frame), total)]
		if _, err := io.ReadFull(r, next); err != nil {
			return nil, malformedOrReadError(err)
		}
		frame = frame[:len(frame)+len(next)]
	}
	if _, err := io.ReadFull(r, header[:1]); !errors.Is(err, io.EOF) {
		if err != nil {
			return nil, fmt.Errorf("read gRPC request body: %w", err)
		}
		return nil, ErrMalformed
	}
	return frame, nil
}

func malformedOrReadError(err error) error {
	if errors.Is(err, io.EOF) || errors.Is(err, io.ErrUnexpectedEOF) {
		return ErrMalformed
	}
	return fmt.Errorf("read gRPC request body: %w", err)
}

// ReadUnaryRequest checks r's grpc-encoding header, reads one uncompressed
// gRPC request frame of at most maxFrameBytes bytes (header included), and
// closes r.Body. On error it returns the gRPC status code the ingress handler
// should answer with: Unimplemented for compressed requests, ResourceExhausted
// for oversized frames, and InvalidArgument for malformed or unreadable bodies.
func ReadUnaryRequest(r *http.Request, maxFrameBytes int64) ([]byte, codes.Code, error) {
	defer func() { _ = r.Body.Close() }()
	if enc := strings.TrimSpace(r.Header.Get(HeaderEncoding)); enc != "" && !strings.EqualFold(enc, "identity") {
		return nil, codes.Unimplemented, ErrCompressed
	}
	frame, err := ReadMessage(r.Body, maxFrameBytes)
	if err != nil {
		switch {
		case errors.Is(err, ErrTooLarge):
			return nil, codes.ResourceExhausted, err
		case errors.Is(err, ErrCompressed):
			return nil, codes.Unimplemented, err
		default:
			return nil, codes.InvalidArgument, err
		}
	}
	return frame, codes.OK, nil
}

// ReadErrorMessage returns a client-safe gRPC status message for an error
// returned by ReadUnaryRequest, hiding internal network read details.
func ReadErrorMessage(err error) string {
	switch {
	case errors.Is(err, ErrCompressed):
		return ErrCompressed.Error()
	case errors.Is(err, ErrTooLarge):
		return ErrTooLarge.Error()
	case errors.Is(err, ErrMalformed):
		return ErrMalformed.Error()
	default:
		return reqcommon.ReadRequestBodyErrorMessage
	}
}

// UpstreamHTTPStatusToCode maps an HTTP status returned by an upstream proxy or
// gateway leg to a gRPC status code per the gRPC HTTP-to-gRPC specification
// (for example, 404/405 -> Unimplemented and unmapped 5xx -> Unavailable).
func UpstreamHTTPStatusToCode(status int) codes.Code {
	switch status {
	case http.StatusBadRequest, http.StatusUnprocessableEntity:
		return codes.InvalidArgument
	case http.StatusUnauthorized:
		return codes.Unauthenticated
	case http.StatusForbidden:
		return codes.PermissionDenied
	case http.StatusNotFound, http.StatusMethodNotAllowed:
		return codes.Unimplemented
	case http.StatusRequestEntityTooLarge, http.StatusTooManyRequests:
		return codes.ResourceExhausted
	case http.StatusGatewayTimeout:
		return codes.DeadlineExceeded
	default:
		return codes.Unavailable
	}
}

// LocalHTTPStatusToCode maps an HTTP status produced by a local handler error
// helper to a gRPC status code. Local 500 errors map to Internal rather than
// retryable Unavailable, while local 502/503 proxy failures map to Unavailable.
func LocalHTTPStatusToCode(status int) codes.Code {
	switch status {
	case http.StatusBadRequest:
		return codes.InvalidArgument
	case http.StatusForbidden:
		return codes.PermissionDenied
	case http.StatusBadGateway, http.StatusServiceUnavailable:
		return codes.Unavailable
	case http.StatusGatewayTimeout:
		return codes.DeadlineExceeded
	default:
		return codes.Internal
	}
}

// NewH2CAwareTransport wraps base so requests with a gRPC Content-Type use
// unencrypted HTTP/2 (h2c) while standard HTTP requests keep base.
func NewH2CAwareTransport(base *http.Transport) http.RoundTripper {
	h2c := base.Clone()
	h2cProtocols := new(http.Protocols)
	h2cProtocols.SetUnencryptedHTTP2(true)
	h2c.Protocols = h2cProtocols
	return &h2cAwareTransport{http1: base, h2c: h2c}
}

type h2cAwareTransport struct {
	http1 http.RoundTripper
	h2c   http.RoundTripper
}

func (rt *h2cAwareTransport) RoundTrip(req *http.Request) (*http.Response, error) {
	if IsContentType(req.Header.Get(reqcommon.HeaderContentType)) {
		return rt.h2c.RoundTrip(req)
	}
	return rt.http1.RoundTrip(req)
}

// ParsePayload extracts the message payload from a single uncompressed gRPC frame.
func ParsePayload(data []byte) ([]byte, error) {
	msgLen, err := parseFrameHeader(data)
	if err != nil {
		return nil, err
	}
	// Compare in uint64 so HeaderLen+msgLen cannot overflow when msgLen is near
	// math.MaxUint32, which would wrap the check and let the slice below panic.
	if uint64(len(data)) < uint64(HeaderLen)+uint64(msgLen) {
		return nil, fmt.Errorf("incomplete gRPC payload: header indicates %d bytes, but only %d bytes are available", msgLen, len(data)-HeaderLen)
	}
	return data[HeaderLen : HeaderLen+msgLen], nil
}

// ParsePayloads extracts the message payload of every gRPC frame in data.
// When a frame cannot be parsed, the payloads of the frames before it are
// returned together with the error so callers can still inspect earlier frames.
func ParsePayloads(data []byte) ([][]byte, error) {
	var payloads [][]byte
	err := ForEachPayload(data, func(payload []byte) {
		payloads = append(payloads, payload)
	})
	return payloads, err
}

// ForEachPayload calls fn with the message payload of each gRPC frame in
// data, in order, without copying. It stops at the first frame it cannot
// parse and returns that error, so fn sees only the frames before it.
func ForEachPayload(data []byte, fn func(payload []byte)) error {
	for len(data) > 0 {
		payload, err := ParsePayload(data)
		if err != nil {
			return err
		}
		data = data[HeaderLen+len(payload):]
		fn(payload)
	}
	return nil
}

// PutHeader writes an uncompressed 5-byte gRPC frame header for a payload of
// payloadLen bytes into dst[:HeaderLen].
func PutHeader(dst []byte, payloadLen int) error {
	if len(dst) < HeaderLen {
		return fmt.Errorf("gRPC header buffer length %d is less than %d", len(dst), HeaderLen)
	}
	if payloadLen < 0 || payloadLen > MaxPayloadLen {
		return fmt.Errorf("gRPC payload length %d exceeds maximum %d", payloadLen, MaxPayloadLen)
	}
	dst[0] = 0
	binary.BigEndian.PutUint32(dst[1:HeaderLen], uint32(payloadLen)) //#nosec G115 -- guarded by [0, MaxPayloadLen] check above
	return nil
}

// FinishFrame writes the 5-byte header into buf[:HeaderLen] for the payload
// buf[HeaderLen:] and returns buf. A caller that builds a payload in place
// after a reserved header uses it to close the frame in one step.
func FinishFrame(buf []byte) ([]byte, error) {
	if len(buf) < HeaderLen {
		return nil, fmt.Errorf("gRPC frame buffer length %d is less than %d", len(buf), HeaderLen)
	}
	if err := PutHeader(buf, len(buf)-HeaderLen); err != nil {
		return nil, err
	}
	return buf, nil
}

// FramePayload wraps payload in an uncompressed 5-byte gRPC frame.
func FramePayload(payload []byte) ([]byte, error) {
	if len(payload) > MaxPayloadLen {
		return nil, fmt.Errorf("gRPC payload length %d exceeds maximum %d", len(payload), MaxPayloadLen)
	}
	framed := make([]byte, HeaderLen+len(payload))
	if err := PutHeader(framed, len(payload)); err != nil {
		return nil, err
	}
	copy(framed[HeaderLen:], payload)
	return framed, nil
}

// MarshalProto serializes msg and wraps it in an uncompressed 5-byte gRPC
// frame. It encodes directly after the reserved header, so it allocates once.
func MarshalProto(msg proto.Message) ([]byte, error) {
	if msg == nil {
		return nil, errors.New("nil protobuf message")
	}
	size := proto.Size(msg)
	if size < 0 || size > MaxPayloadLen {
		return nil, fmt.Errorf("gRPC payload length %d exceeds maximum %d", size, MaxPayloadLen)
	}
	// UseCachedSize reuses the sizes that proto.Size just computed.
	framed, err := proto.MarshalOptions{UseCachedSize: true}.MarshalAppend(make([]byte, HeaderLen, HeaderLen+size), msg)
	if err != nil {
		return nil, err
	}
	return FinishFrame(framed)
}
