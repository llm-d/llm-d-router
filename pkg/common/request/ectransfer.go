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

// ECDescriptor returns the descriptor for key in ec_transfer_params. ok is
// false when key is empty or params[key] is missing, not an object, empty, or
// marked unavailable.
func ECDescriptor(params map[string]any, key string) (desc map[string]any, ok bool) {
	if key == "" {
		return nil, false
	}
	desc, _ = params[key].(map[string]any)
	if len(desc) == 0 || ECDescriptorUnavailable(desc) {
		return nil, false
	}
	return desc, true
}

// ECDescriptorUnavailable reports whether desc is marked unavailable: vLLM's
// ECCPUConnector sends such an entry, with empty metadata and no transfer
// handle, for an item whose encoding it cannot serve, so that the consumer keeps
// the original media for the item.
func ECDescriptorUnavailable(desc map[string]any) bool {
	unavailable, _ := desc[FieldECDescriptorUnavailable].(bool)
	return unavailable
}
