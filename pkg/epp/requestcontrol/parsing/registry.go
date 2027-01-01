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

package parsing

import (
	"fmt"
	"strings"

	"github.com/go-logr/logr"

	"github.com/llm-d/llm-d-router/pkg/common/grpc/grpcframe"
	reqcommon "github.com/llm-d/llm-d-router/pkg/common/request"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/common/request"
	fwkrh "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/requesthandling"
)

type parserEntry struct {
	parser          fwkrh.Parser
	normalizedPaths []string
	// segments holds the parser's PathSegments claims, each as "/<segment>/".
	segments []string
}

// ParserRegistry handles the resolution of incoming requests to the appropriate Parser.
type ParserRegistry struct {
	entries        []parserEntry
	fallbackParser fwkrh.Parser
	parsers        []fwkrh.Parser
	// grpcMethods names the gRPC methods that the fallback parser may take.
	grpcMethods reqcommon.GRPCMethodAllowlist
	httpPaths   reqcommon.HTTPPathAllowlist
}

// NewParserRegistry builds a central resolution table from a list of active parsers.
// See Resolve for the matching order. Identical claims made by different parsers
// are logged at startup, since only the first registered of them can ever match.
func NewParserRegistry(parsers []fwkrh.Parser, logger logr.Logger) *ParserRegistry {
	registry := &ParserRegistry{}
	seenTypes := make(map[string]bool)
	logger = logger.WithName("ParserRegistry")
	claimedBy := make(map[string]string) // "<kind>:<claim>" -> parser name

	for i, parser := range parsers {
		claims := parser.Claims()
		paths := claims.Paths
		typeName := parser.TypedName().Type
		if len(paths) == 0 && len(claims.PathSegments) == 0 {
			// A parser with no paths acts as a fallback. Stop processing subsequent
			// parsers once a fallback is registered, as it will capture all remaining traffic.
			registry.fallbackParser = parser
			if !seenTypes[typeName] {
				seenTypes[typeName] = true
				registry.parsers = append(registry.parsers, parser)
			} else {
				logger.Info("Parser type is already registered, skipping duplicate type configuration", "severity", "warning", "type", typeName, "parser", parser.TypedName().Name)
			}
			for _, skipped := range parsers[i+1:] {
				logger.Info("Parser is skipped because it is configured after fallback parser", "severity", "warning", "skippedParser", skipped.TypedName().Name, "fallbackParser", parser.TypedName().Name)
			}
			break
		}
		if !seenTypes[typeName] {
			seenTypes[typeName] = true
			registry.parsers = append(registry.parsers, parser)
			name := parser.TypedName().Name
			normalizedPaths := make([]string, 0, len(paths))
			for _, suffix := range paths {
				normalized := normalizeSuffix(suffix)
				warnDuplicateClaim(logger, claimedBy, "path", normalized, name)
				normalizedPaths = append(normalizedPaths, normalized)
			}
			segments := make([]string, 0, len(claims.PathSegments))
			for _, segment := range claims.PathSegments {
				normalized := normalizeSuffix(segment)
				if normalized == "" || strings.Contains(normalized, "/") {
					logger.Info("Ignoring invalid path segment claim; it must be a single non-empty path segment",
						"severity", "warning", "parser", name, "segment", segment)
					continue
				}
				warnDuplicateClaim(logger, claimedBy, "segment", normalized, name)
				segments = append(segments, "/"+normalized+"/")
			}
			registry.entries = append(registry.entries, parserEntry{
				parser:          parser,
				normalizedPaths: normalizedPaths,
				segments:        segments,
			})
		} else {
			logger.Info("Parser type is already registered, skipping duplicate type configuration", "severity", "warning", "type", typeName, "parser", parser.TypedName().Name)
		}
	}
	return registry
}

// Parsers returns all unique active parsers registered in the registry.
func (pr *ParserRegistry) Parsers() []fwkrh.Parser {
	return pr.parsers
}

// Resolve resolves an incoming request path to the matching Parser, in this order:
//
//  1. A PathSegments claim. A segment claim owns everything below it, so a path
//     under it is never resolved by the suffix of its caller-defined remainder.
//     If segments of several parsers match, the one that occurs first in the
//     path wins.
//  2. The longest matching Paths suffix, so more-specific suffix claims take
//     priority regardless of registration order.
//  3. The fallback parser, if any.
func (pr *ParserRegistry) Resolve(path string) (fwkrh.Parser, error) {
	if claiming := pr.claiming(path); claiming != nil {
		return claiming, nil
	}
	if pr.fallbackParser != nil {
		return pr.fallbackParser, nil
	}

	return nil, fmt.Errorf("no parser registered matching path suffix for: %s", path)
}

// claiming returns the parser whose claims match path, or nil. See Resolve.
func (pr *ParserRegistry) claiming(path string) fwkrh.Parser {
	if segmentParser := pr.claimingSegment(path); segmentParser != nil {
		return segmentParser
	}
	var longestMatched fwkrh.Parser
	var longestMatchLen int
	for _, entry := range pr.entries {
		for _, suffix := range entry.normalizedPaths {
			if request.MatchPathSuffix(path, suffix) && len(suffix) > longestMatchLen {
				longestMatched = entry.parser
				longestMatchLen = len(suffix)
			}
		}
	}
	return longestMatched
}

// claimingSegment returns the parser with a PathSegments claim on path, or nil.
// A segment matches only when something follows it.
func (pr *ParserRegistry) claimingSegment(path string) fwkrh.Parser {
	path, _, _ = strings.Cut(path, "?")
	var matched fwkrh.Parser
	firstAt := -1
	for _, entry := range pr.entries {
		for _, segment := range entry.segments {
			at := strings.Index(path, segment)
			if at < 0 || at+len(segment) == len(path) {
				continue
			}
			if firstAt < 0 || at < firstAt {
				matched, firstAt = entry.parser, at
			}
		}
	}
	return matched
}

// warnDuplicateClaim logs a claim already made by another parser. Only the first
// registered parser can ever match it, which is rarely intended.
func warnDuplicateClaim(logger logr.Logger, claimedBy map[string]string, kind, claim, parser string) {
	key := kind + ":" + claim
	if first, ok := claimedBy[key]; ok && first != parser {
		logger.Info("Parser claim duplicates another parser's claim; only the first registered parser will match it",
			"severity", "warning", "kind", kind, "claim", claim, "parser", parser, "firstParser", first)
		return
	}
	claimedBy[key] = parser
}

// SetHTTPPathAllowlist replaces the extra paths the fallback parser may take.
func (pr *ParserRegistry) SetHTTPPathAllowlist(paths reqcommon.HTTPPathAllowlist) {
	pr.httpPaths = paths
}

// AllowsHTTPPath accepts client APIs and explicit parser claims. A fallback
// parser has no claims and cannot authorize an arbitrary path.
func (pr *ParserRegistry) AllowsHTTPPath(path string) bool {
	if pr == nil {
		return (reqcommon.HTTPPathAllowlist{}).Allows(path)
	}
	return pr.httpPaths.Allows(path) || (reqcommon.IsLiteralHTTPPath(path) && pr.claiming(path) != nil)
}

// SetGRPCMethodAllowlist replaces the gRPC methods that the fallback parser
// may take. The default list holds the health checks.
func (pr *ParserRegistry) SetGRPCMethodAllowlist(methods reqcommon.GRPCMethodAllowlist) {
	pr.grpcMethods = methods
}

// AllowsGRPCMethod accepts exact allowlist entries and literal, package-qualified
// method paths claimed by a parser. A fallback parser has no claims.
func (pr *ParserRegistry) AllowsGRPCMethod(path string) bool {
	if pr == nil {
		return false
	}
	return pr.grpcMethods.Allows(path) ||
		(reqcommon.IsLiteralHTTPPath(path) && grpcframe.HasPackageQualifiedMethodPath(path) && pr.claiming(path) != nil)
}

// normalizeSuffix cleans up a suffix by removing leading and trailing slashes.
func normalizeSuffix(suffix string) string {
	return strings.Trim(strings.TrimSpace(suffix), "/")
}
