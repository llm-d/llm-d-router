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

package feed

import (
	"testing"

	"github.com/go-logr/logr"

	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/dataproducer/lmcacheresidency/index"
)

func TestKafkaRecordDecodeAndApply(t *testing.T) {
	ix := index.New()
	k := &KafkaConsumer{ix: ix, log: logr.Discard()}
	hex := "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef"
	// the record KafkaCacheEventSink.publish writes: CacheEventsRequest with one batch
	rec := `{"batches":[{"instance_id":"ns:e:n1","incarnation":7,"seq":1,"event_type":"store","tier":"l1","backend":"dram","entries":[{"key":{"chunk_hash_hex":"` + hex + `","model_name":"m","kv_rank":16777472,"object_group_id":0,"cache_salt":""},"size_bytes":36,"token_ids":[1,2],"token_offset":0}],"shared":false,"ts":1.5,"capacity_bytes":0,"capacity_revision":0}]}`
	k.handle([]byte(rec))
	k.handle([]byte(rec)) // duplicate seq
	k.handle([]byte(`not json`))
	records, batches, bad, results := k.Counters()
	if records != 3 || batches != 2 || bad != 1 {
		t.Fatalf("records=%d batches=%d bad=%d", records, batches, bad)
	}
	if results[index.Applied] != 1 || results[index.Duplicate] != 1 {
		t.Fatalf("results=%v", results)
	}
	if st := ix.Stats(); st.Keys != 1 || st.Servers != 1 {
		t.Fatalf("index %+v", st)
	}
	if s := ix.Server("ns:e:n1"); s.Incarnation != 7 || s.LastSeq != 1 {
		t.Fatalf("server %+v", s)
	}
	if k.LastReceived().IsZero() {
		t.Fatal("LastReceived must be set")
	}
}
