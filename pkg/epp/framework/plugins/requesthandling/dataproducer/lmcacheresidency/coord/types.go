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

// Package coord holds the wire types of the LMCache coordinator
// (coordinator-controllers v0.5.6) and an HTTP client for the read
// endpoints the residency producer uses.
package coord

// Tier is a cache tier as the coordinator reports it.
type Tier string

const (
	TierL1 Tier = "l1"
	TierL2 Tier = "l2"
)

// ObjectKey is the JSON-safe form of an LMCache object key
// (EncodedObjectKey). chunk_hash_hex is the chunk hash in hex. kv_rank packs
// (world_size << 24) | (global_rank << 16) | (local_world_size << 8) |
// local_rank. One key exists for each chunk, rank and object group.
type ObjectKey struct {
	ChunkHashHex  string `json:"chunk_hash_hex"`
	ModelName     string `json:"model_name"`
	KVRank        int    `json:"kv_rank"`
	ObjectGroupID int    `json:"object_group_id"`
	CacheSalt     string `json:"cache_salt"`
}

// Placement is one copy of a key on one server.
type Placement struct {
	InstanceID  string `json:"instance_id"`
	Incarnation int64  `json:"incarnation"`
	Tier        Tier   `json:"tier"`
	Backend     string `json:"backend"`
	SizeBytes   int64  `json:"size_bytes"`
	Shared      bool   `json:"shared"`
}

// KeyPlacements is one entry of GET /directory/keys.
type KeyPlacements struct {
	Key         ObjectKey   `json:"key"`
	Placements  []Placement `json:"placements"`
	NumTokens   int         `json:"num_tokens"`
	AccessCount int         `json:"access_count"`
}

// KeysSnapshot is the body of GET /directory/keys.
type KeysSnapshot struct {
	Total int             `json:"total"`
	Keys  []KeyPlacements `json:"keys"`
}

// Instance is one entry of GET /instances.
type Instance struct {
	InstanceID       string         `json:"instance_id"`
	IP               string         `json:"ip"`
	HTTPPort         int            `json:"http_port"`
	RegistrationTime float64        `json:"registration_time"`
	Metadata         map[string]any `json:"metadata"`
	P2PAdvertisedURL string         `json:"p2p_advertised_url"`
	MQPort           int            `json:"mq_port"`
}

// Instances is the body of GET /instances.
type Instances struct {
	Instances []Instance `json:"instances"`
}

// UsageModule is one compartment of an instance in GET /instances/usage.
type UsageModule struct {
	Tier          Tier    `json:"tier"`
	Backend       string  `json:"backend"`
	Shared        bool    `json:"shared"`
	UsedBytes     int64   `json:"used_bytes"`
	CapacityBytes int64   `json:"capacity_bytes"`
	UsageRatio    float64 `json:"usage_ratio"`
}

// InstanceUsage is one instance in GET /instances/usage.
type InstanceUsage struct {
	InstanceID       string        `json:"instance_id"`
	Registered       bool          `json:"registered"`
	DeclaredCapacity bool          `json:"declared_capacity"`
	Modules          []UsageModule `json:"modules"`
}

// Usage is the body of GET /instances/usage.
type Usage struct {
	Instances []InstanceUsage `json:"instances"`
}

// KVRank packs the parallel layout the way LMCache does
// (lmcache/v1/distributed/api.py ComputeKVRank).
func KVRank(worldSize, globalRank, localWorldSize, localRank int) int {
	return (worldSize << 24) | (globalRank << 16) | (localWorldSize << 8) | localRank
}
