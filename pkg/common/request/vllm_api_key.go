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

import "os"

// VLLMAPIKeyEnvVar names the EPP environment variable holding the model
// servers' API key (vLLM or SGLang --api-key). EPP calls that have no inbound
// request to take an Authorization header from send it as a Bearer token.
const VLLMAPIKeyEnvVar = "VLLM_API_KEY" //#nosec G101 -- environment variable name, not a credential value

// VLLMAPIKeyAuthorization returns the Authorization header value built from
// VLLMAPIKeyEnvVar, or "" when the variable is unset or empty.
func VLLMAPIKeyAuthorization() string {
	if key := os.Getenv(VLLMAPIKeyEnvVar); key != "" {
		return "Bearer " + key
	}
	return ""
}
