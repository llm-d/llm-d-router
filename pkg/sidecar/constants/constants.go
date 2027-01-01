/*
Copyright 2025 The llm-d Authors.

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

package constants

const (
	// PortFlag names the flag for the port that the sidecar listens on.
	PortFlag = "port"
	// DefaultPort is the value of PortFlag when it is not set.
	DefaultPort = "8000"
	// ModelServerPortFlag names the flag for the port of the model server.
	ModelServerPortFlag = "model-server-port"
	// DataParallelSizeFlag names the flag for the data-parallel size of the
	// model server. The sidecar listens on one port for each rank, counted up
	// from PortFlag, and forwards it to the port counted up from
	// ModelServerPortFlag.
	DataParallelSizeFlag = "data-parallel-size"

	// KVConnectorNIXLV2 enables the P/D KV NIXL v2 protocol
	KVConnectorNIXLV2 = "nixlv2"

	// KVConnectorSharedStorage enables the P/D KV Shared Storage protocol
	KVConnectorSharedStorage = "shared-storage"

	// KVConnectorSGLang enables SGLang the P/D KV disaggregation protocol
	KVConnectorSGLang = "sglang"

	// KVConnectorMooncake enables mooncake the P/D KV disaggregation protocol
	KVConnectorMooncake = "mooncake"

	// KVConnectorOffloading enables the OffloadingConnector P/D KV disaggregation protocol
	KVConnectorOffloading = "offloading"

	// ECExampleConnector enables the Encoder disaggregation protocol (E/PD, E/P/D)
	ECExampleConnector = "ec-example"

	// ECConnectorNIXL enables the Encoder disaggregation NIXL protocol (E/PD, E/P/D)
	ECConnectorNIXL = "ec-nixl"

	// ECConnectorMooncake enables the Encoder disaggregation protocol for
	// vLLM's ECMooncakeConnector, where the encoder pushes embeddings to the
	// consumer over Mooncake Transfer Engine (E/PD, E/P/D)
	ECConnectorMooncake = "ec-mooncake"
)
