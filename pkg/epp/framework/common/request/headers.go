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

package request

import "strings"

// GetRequestPath extracts the request path from headers with fallback priority.
// Query parameters are stripped because the path is used only for parser routing.
func GetRequestPath(headers map[string]string) string {
	if path := headers[":path"]; path != "" {
		return stripQuery(path)
	}
	if path := headers["x-original-path"]; path != "" {
		return stripQuery(path)
	}
	if path := headers["x-forwarded-path"]; path != "" {
		return stripQuery(path)
	}
	// Default to completions API for backward compatibility with existing clients and integration tests
	return "/v1/completions"
}

// HeaderValue returns the value of a header, whose key can have any case. name
// must be in lower case, the case that Envoy sends.
func HeaderValue(headers map[string]string, name string) (string, bool) {
	if value, ok := headers[name]; ok {
		return value, true
	}
	for key, value := range headers {
		if strings.EqualFold(key, name) {
			return value, true
		}
	}
	return "", false
}

func stripQuery(path string) string {
	clean, _, _ := strings.Cut(path, "?")
	return clean
}

// MatchPathSuffix checks if path ends with suffix on a path or gRPC package
// boundary ('/' or '.'). A suffix that starts with ':' names a custom method
// (e.g. ":predict") and is its own boundary.
func MatchPathSuffix(path, suffix string) bool {
	path = strings.TrimSuffix(strings.TrimSpace(path), "/")
	suffix = strings.Trim(strings.TrimSpace(suffix), "/")
	if suffix == "" || !strings.HasSuffix(path, suffix) {
		return false
	}
	if len(path) == len(suffix) {
		return true
	}
	// A custom-method suffix such as ":predict" (AIP-136, e.g.
	// /v1/projects/P/locations/L/endpoints/E:predict) carries its own boundary.
	if suffix[0] == ':' {
		return true
	}
	prev := path[len(path)-len(suffix)-1]
	return prev == '/' || prev == '.'
}
