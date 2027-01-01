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

package utils

import "strings"

// p2pLogErrorMarkers intentionally omits "p2p-syncer: dropped a message".
// A terminating v1 replica draining while a newly Ready peer excludes it from
// peerAddrs fills the uncoalesced v1 send queue and logs "send queue full".
// Suites that run only v2 (where snapshots coalesce per key and endpoint)
// check that line directly.
var p2pLogErrorMarkers = []string{
	"cannot marshal", "cannot unmarshal", "error while marshaling", "no codec registered",
	"decode message failed", "decode value failed", "failed to unmarshal", "failed to decode",
	"create sequenced value failed", "trim sequenced value failed", "advance sequenced value failed",
	"v2 handshake timed out", "first v2 message must be hello", "first v2 response must be hello_ack",
	"peer does not support v2, falling back to v1", "skipped oversized value for v1 peer",
	"p2p-syncer: dropped a delete batch", "p2p-syncer: dropped sequenced window",
	"rejected reloaded tls certificate", "certwatcher stopped unexpectedly",
	"rejected unauthenticated v2 stream", "rejected v2 hello with mismatched identity",
	"rejected unauthenticated stream", "rejected envelope with mismatched identity",
	"cross-replica publish failed", "cross-replica batch publish failed",
	"cross-replica batch delete failed", "cross-replica batch republish failed",
	"cross-replica read after publish failed", "failed to delete cross-replica state",
	"open peer link failed", "panic:", "runtime error:",
}

// P2PLogError returns the first line in logs that indicates a p2p-syncer,
// cross-replica publisher, TLS/identity, or runtime error, or an empty string.
func P2PLogError(logs string) string {
	for line := range strings.SplitSeq(logs, "\n") {
		lower := strings.ToLower(line)
		if strings.Contains(lower, "unmarshal") && strings.Contains(lower, "error") {
			return line
		}
		for _, marker := range p2pLogErrorMarkers {
			if strings.Contains(lower, marker) {
				return line
			}
		}
	}
	return ""
}
