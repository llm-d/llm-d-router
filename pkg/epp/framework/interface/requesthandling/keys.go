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

package requesthandling

import "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"

// The keys below let a RequestHeaderProcessor change the request priority and
// tenant that flow control uses, and publish the service class the request is
// served at. A processor declares the key in Produces() and writes it with
// PutAttribute. After each processor the Director copies the priority and the
// tenant value onto the request, so later processors and flow control see it.
// Writing the request fields directly has no effect: each processor works on a
// copy. The class name has no request field: a scheduling plugin reads it from
// the attribute store.
// The keys carry no producer name, so any plugin may produce them. At most one
// RequestHeaderProcessor may declare each key in Produces(): the EPP rejects a
// configuration with two producers at startup, since the last one to run would
// otherwise win silently.
var (
	// PriorityKey holds the int priority that replaces Objectives.Priority.
	// It is also a ceiling on a resolved band (the "resolved-band" attribute):
	// when a processor publishes a band, the Director applies the lower of the
	// two, so a declared downgrade is never undone by band inheritance.
	PriorityKey = plugin.NewDataKey("request-priority", "")
	// TenantKey holds the string tenant used as the FairnessID of a request
	// that arrived without a fairness-ID header. The header takes precedence.
	TenantKey = plugin.NewDataKey("request-tenant", "")
	// QoSClassKey holds the string name of the service class the request is
	// served at.
	QoSClassKey = plugin.NewDataKey("request-qos-class", "")
)
