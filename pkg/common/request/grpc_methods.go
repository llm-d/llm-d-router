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
	"fmt"
	"strings"

	healthPb "google.golang.org/grpc/health/grpc_health_v1"

	sglangapiv1 "github.com/llm-d/llm-d-router/pkg/common/grpc/sglang/gen/apiv1"
)

// vllmEngineHealthCheck is the health check of vllm.grpc.engine.VllmEngine. Its
// generated constant is in an EPP parser package, which this package does not
// import.
const vllmEngineHealthCheck = "/vllm.grpc.engine.VllmEngine/HealthCheck"

// defaultGRPCMethods are the health checks that every GRPCMethodAllowlist
// allows.
var defaultGRPCMethods = map[string]struct{}{
	healthPb.Health_Check_FullMethodName:                 {},
	healthPb.Health_Watch_FullMethodName:                 {},
	sglangapiv1.SglangService_HealthCheck_FullMethodName: {},
	vllmEngineHealthCheck:                                {},
}

// GRPCMethodAllowlist names the gRPC methods that a client may call on a path
// that no parser or route handles. A model server serves admin RPCs on its
// generation port (vllm.Control, SglangService/Abort), so the router forwards
// such a path only when the list names the method. The zero value allows the
// health checks.
type GRPCMethodAllowlist struct {
	extra map[string]struct{}
}

// NewGRPCMethodAllowlist returns a list that allows the health checks and
// methods. Each method is a full gRPC method name, "/package.Service/Method".
func NewGRPCMethodAllowlist(methods []string) (GRPCMethodAllowlist, error) {
	if len(methods) == 0 {
		return GRPCMethodAllowlist{}, nil
	}
	extra := make(map[string]struct{}, len(methods))
	for _, method := range methods {
		if !isFullGRPCMethod(method) {
			return GRPCMethodAllowlist{}, fmt.Errorf("invalid gRPC method %q: must have the form %q", method, "/package.Service/Method")
		}
		extra[method] = struct{}{}
	}
	return GRPCMethodAllowlist{extra: extra}, nil
}

// isFullGRPCMethod reports whether method has the form "/service/name".
func isFullGRPCMethod(method string) bool {
	rest, ok := strings.CutPrefix(method, "/")
	if !ok {
		return false
	}
	service, name, ok := strings.Cut(rest, "/")
	return ok && service != "" && name != "" && !strings.ContainsAny(rest, "? ") && !strings.Contains(name, "/")
}

// Allows reports whether path is a method of the list. A gRPC method path has
// no provider prefix, query, or trailing slash, so the match is exact.
func (a GRPCMethodAllowlist) Allows(path string) bool {
	if _, ok := defaultGRPCMethods[path]; ok {
		return true
	}
	_, ok := a.extra[path]
	return ok
}
