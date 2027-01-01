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
	"testing"

	fwksched "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
	attrsession "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/attribute/session"
	sessionidconstants "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/dataproducer/sessionid/constants"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/requestheader/agentidentity"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/requestheader/agentlineage"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/scheduling/util/sessionaffinity"
)

func TestResolveConversationIDOrder(t *testing.T) {
	ctx := context.Background()

	tests := []struct {
		name string
		prep func(*fwksched.InferenceRequest)
		want string
	}{
		{
			name: "derived-root wins over agent-identity",
			prep: func(req *fwksched.InferenceRequest) {
				req.PutAttribute(agentlineage.DerivedRootKey, "root-1")
				req.PutAttribute(agentidentity.AgentIdentityKey, "agent-7")
				req.Headers[sessionaffinity.DefaultSessionIDHeader] = "header-session"
			},
			want: "root-1",
		},
		{
			name: "agent-identity when no derived-root",
			prep: func(req *fwksched.InferenceRequest) {
				req.PutAttribute(agentidentity.AgentIdentityKey, "agent-7")
				req.Headers[sessionaffinity.DefaultSessionIDHeader] = "header-session"
			},
			want: "agent-7",
		},
		{
			name: "session-id-producer when no agent attributes",
			prep: func(req *fwksched.InferenceRequest) {
				key := attrsession.SessionIDDataKey.WithNonEmptyProducerName(sessionidconstants.SessionIDProducerType)
				req.PutAttribute(key, attrsession.SessionID("producer-session"))
				req.Headers[sessionaffinity.DefaultSessionIDHeader] = "header-session"
			},
			want: "producer-session",
		},
		{
			name: "x-session-id when no attributes",
			prep: func(req *fwksched.InferenceRequest) {
				req.Headers[sessionaffinity.DefaultSessionIDHeader] = "header-session"
			},
			want: "header-session",
		},
		{
			name: "empty when no sources",
			prep: func(*fwksched.InferenceRequest) {},
			want: "",
		},
		{
			name: "fairness id alone is not a conversation",
			prep: func(req *fwksched.InferenceRequest) {
				req.FairnessID = "tenant-a"
			},
			want: "",
		},
		{
			name: "tenant fairness with agent-identity session",
			prep: func(req *fwksched.InferenceRequest) {
				req.FairnessID = "tenant-a"
				req.PutAttribute(agentidentity.AgentIdentityKey, "claude-session")
			},
			want: "claude-session",
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			req := &fwksched.InferenceRequest{Headers: map[string]string{}}
			tc.prep(req)
			if got := ResolveConversationID(ctx, req); got != tc.want {
				t.Errorf("ResolveConversationID() = %q, want %q", got, tc.want)
			}
		})
	}
}

func TestDefaultConversationIDSourcesShape(t *testing.T) {
	sources := DefaultConversationIDSources()
	if len(sources) != 4 {
		t.Fatalf("len(DefaultConversationIDSources) = %d, want 4", len(sources))
	}
	want := []sessionaffinity.SessionIDSource{
		{Attribute: "derived-root"},
		{Attribute: "agent-identity"},
		{Attribute: "SessionIDDataKey", Producer: sessionidconstants.SessionIDProducerType},
		{Header: sessionaffinity.DefaultSessionIDHeader},
	}
	for i := range want {
		if sources[i] != want[i] {
			t.Errorf("sources[%d] = %+v, want %+v", i, sources[i], want[i])
		}
	}
}
