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

package proxy

import (
	"fmt"
	"net/http"
	"strings"
)

// Path match types for PathRewrite, named as in the Kubernetes Ingress pathType.
const (
	// PathMatchExact matches only the path equal to From, and replaces it with To.
	PathMatchExact = "Exact"
	// PathMatchPrefix matches From and every path under it, element by element
	// on "/" ("/v1" matches "/v1" and "/v1/chat" but not "/v10"), and replaces
	// that prefix with To. A trailing "/" on From or To is ignored.
	PathMatchPrefix = "Prefix"
)

// PathRewrite rewrites the path of a prefill request. The query string is kept.
// From and To are decoded paths: From is compared with the request's decoded
// path, and To is percent-encoded where needed when the request is sent, so
// both are written without percent-encoding ("/" rather than "%2F"). Neither
// may contain "?" or "#".
type PathRewrite struct {
	// Type is PathMatchExact or PathMatchPrefix, case-insensitive.
	Type string `json:"type"`
	From string `json:"from"`
	To   string `json:"to"`
}

// rewrite returns the rewritten path and true when the rule matches path.
func (p PathRewrite) rewrite(path string) (string, bool) {
	switch {
	case strings.EqualFold(p.Type, PathMatchExact):
		if path == p.From {
			return p.To, true
		}
	case strings.EqualFold(p.Type, PathMatchPrefix):
		from := strings.TrimSuffix(p.From, "/")
		if path == from || strings.HasPrefix(path, from+"/") {
			return strings.TrimSuffix(p.To, "/") + path[len(from):], true
		}
	}
	return "", false
}

// parsePathRewrite parses a --prefiller-path-rewrite value,
// "<exact|prefix>:<from>=<to>". The type ends at the first ":" and from at the
// first "=", so to may contain "=" and both paths may contain ":", as in
// /v1/projects/P/locations/L/endpoints/E:rawPredict.
func parsePathRewrite(s string) (PathRewrite, error) {
	matchType, rest, ok := strings.Cut(s, ":")
	if !ok {
		return PathRewrite{}, fmt.Errorf("want <exact|prefix>:<from>=<to>, got %q", s)
	}
	from, to, ok := strings.Cut(rest, "=")
	if !ok {
		return PathRewrite{}, fmt.Errorf("want <exact|prefix>:<from>=<to>, got %q", s)
	}
	return PathRewrite{Type: matchType, From: from, To: to}, nil
}

// validatePathRewrites checks that each rule has a known type and absolute
// decoded paths without "?" or "#". Rules are not checked against each other:
// a rule that an earlier one always matches first never applies.
func validatePathRewrites(rules []PathRewrite) error {
	for i, r := range rules {
		if !strings.EqualFold(r.Type, PathMatchExact) && !strings.EqualFold(r.Type, PathMatchPrefix) {
			return fmt.Errorf("rule %d: type must be %s or %s, got %q", i, PathMatchExact, PathMatchPrefix, r.Type)
		}
		if !strings.HasPrefix(r.From, "/") || !strings.HasPrefix(r.To, "/") {
			return fmt.Errorf("rule %d (%s %s=%s): from and to must start with \"/\"", i, r.Type, r.From, r.To)
		}
		// To is sent as a path, so a "?" or "#" in it would be escaped into
		// the path rather than start a query or fragment. A From with them
		// could only match a request that percent-encodes them, which is
		// almost certainly a mistake.
		if strings.ContainsAny(r.From, "?#") || strings.ContainsAny(r.To, "?#") {
			return fmt.Errorf("rule %d (%s %s=%s): from and to are paths and must not contain \"?\" or \"#\"; the request's query string is kept",
				i, r.Type, r.From, r.To)
		}
	}
	return nil
}

// rewritePrefillPath returns a handler that serves each request on next with
// its path rewritten by the first matching rule, or unchanged when none
// matches. The caller's request is not modified.
func rewritePrefillPath(next http.Handler, rules []PathRewrite) http.Handler {
	return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		for _, rule := range rules {
			if path, ok := rule.rewrite(r.URL.Path); ok {
				r = r.Clone(r.Context())
				r.URL.Path = path
				r.URL.RawPath = ""
				break
			}
		}
		next.ServeHTTP(w, r)
	})
}
