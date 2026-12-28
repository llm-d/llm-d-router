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
// false when key is empty or params[key] is missing, not an object, or empty.
func ECDescriptor(params map[string]any, key string) (desc map[string]any, ok bool) {
	if key == "" {
		return nil, false
	}
	desc, _ = params[key].(map[string]any)
	if len(desc) == 0 {
		return nil, false
	}
	return desc, true
}

// NIXLECDescriptor returns the ec-nixl descriptor for key in
// ec_transfer_params. ok is false when ECDescriptor finds no descriptor, or
// when the descriptor's peer_host is missing, empty, or not a string. vLLM
// omits peer_host when the encoder cannot serve the encoding.
func NIXLECDescriptor(params map[string]any, key string) (desc map[string]any, ok bool) {
	desc, ok = ECDescriptor(params, key)
	if !ok {
		return nil, false
	}
	if host, _ := desc[FieldECDescriptorPeerHost].(string); host == "" {
		return nil, false
	}
	return desc, true
}
