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

package requestcontrol

import (
	"context"

	fwksched "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
	sessionidconstants "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/dataproducer/sessionid/constants"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/scheduling/util/sessionaffinity"
)

// DefaultConversationIDSources is the order used to resolve
// gen_ai.conversation.id on the request span: derived-root, agent-identity,
// session-id-producer, then x-session-id. First non-empty wins. The fairness
// ID is never a source, so tenant fairness and a client session can coexist.
func DefaultConversationIDSources() []sessionaffinity.SessionIDSource {
	return []sessionaffinity.SessionIDSource{
		{Attribute: "derived-root"},
		{Attribute: "agent-identity"},
		{
			Attribute: "SessionIDDataKey",
			Producer:  sessionidconstants.SessionIDProducerType,
		},
		{Header: sessionaffinity.DefaultSessionIDHeader},
	}
}

// ResolveConversationID returns the session for gen_ai.conversation.id, or ""
// when none of the sources has a value. The router never invents an ID.
func ResolveConversationID(ctx context.Context, request *fwksched.InferenceRequest) string {
	return ResolveConversationIDWithSources(ctx, request, DefaultConversationIDSources())
}

// ResolveConversationIDWithSources resolves a conversation ID with an explicit
// source list. An empty sources slice uses DefaultConversationIDSources.
func ResolveConversationIDWithSources(ctx context.Context, request *fwksched.InferenceRequest, sources []sessionaffinity.SessionIDSource) string {
	if len(sources) == 0 {
		sources = DefaultConversationIDSources()
	}
	return sessionaffinity.ResolveSessionID(ctx, request, sources)
}
