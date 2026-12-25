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

package coord

import (
	"fmt"
	"net/http"
	"net/http/httptest"
	"strconv"
	"strings"
	"sync/atomic"
	"testing"
	"time"
)

func TestKVRank(t *testing.T) {
	if got := KVRank(1, 0, 1, 0); got != 0x01000100 {
		t.Fatalf("KVRank(1,0,1,0) = %#x, want 0x01000100", got)
	}
	if got := KVRank(2, 1, 2, 1); got != 0x02010201 {
		t.Fatalf("KVRank(2,1,2,1) = %#x", got)
	}
}

func TestClientDecodesCoordinatorShapes(t *testing.T) {
	// bodies as observed on coordinator-controllers v0.5.6
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch r.URL.Path {
		case "/directory/keys":
			// two pages: 10,000 keys then 3 more, like a 10,003-key directory
			offset, _ := strconv.Atoi(r.URL.Query().Get("offset"))
			limit, _ := strconv.Atoi(r.URL.Query().Get("limit"))
			if limit != PageLimit {
				w.WriteHeader(422)
				return
			}
			n := 0
			switch offset {
			case 0:
				n = PageLimit
			case PageLimit:
				n = 3
			}
			var sb strings.Builder
			sb.WriteString(`{"total":10003,"keys":[`)
			for i := 0; i < n; i++ {
				if i > 0 {
					sb.WriteString(",")
				}
				sb.WriteString(`{"key":{"chunk_hash_hex":"c0af","model_name":"/models/x","kv_rank":16777472,"object_group_id":0,"cache_salt":""},"placements":[{"instance_id":"ns:eng:node1","incarnation":1793159645,"tier":"l2","backend":"fs_native","size_bytes":37748736,"shared":false}],"num_tokens":256,"access_count":8}`)
			}
			sb.WriteString("]}")
			_, _ = w.Write([]byte(sb.String()))
		case "/instances":
			_, _ = w.Write([]byte(`{"instances":[{"instance_id":"ns:eng:node1","ip":"10.0.0.1","http_port":8080,"registration_time":1.5,"metadata":{},"p2p_advertised_url":"","mq_port":0}]}`))
		case "/instances/usage":
			_, _ = w.Write([]byte(`{"instances":[{"instance_id":"ns:eng:node1","registered":true,"declared_capacity":true,"modules":[{"tier":"l1","backend":"dram","shared":false,"used_bytes":10,"capacity_bytes":20,"usage_ratio":0.5}]}]}`))
		default:
			w.WriteHeader(404)
		}
	}))
	defer srv.Close()
	c := NewClient(srv.URL, time.Second)
	ctx := t.Context()
	s, err := c.Keys(ctx)
	if err != nil || s.Total != 10003 || len(s.Keys) != 10003 || s.Keys[0].Placements[0].Tier != TierL2 || s.Keys[0].Key.KVRank != 0x01000100 {
		t.Fatalf("Keys: total=%d n=%d err=%v", s.Total, len(s.Keys), err)
	}
	in, err := c.Instances(ctx)
	if err != nil || len(in) != 1 || in[0].InstanceID != "ns:eng:node1" {
		t.Fatalf("Instances: %+v err=%v", in, err)
	}
	u, err := c.Usage(ctx)
	if err != nil || len(u) != 1 || u[0].Modules[0].CapacityBytes != 20 {
		t.Fatalf("Usage: %+v err=%v", u, err)
	}
	if _, err := c.Keys(ctx); err != nil {
		t.Fatal(err)
	}
	if _, err := NewClient(srv.URL+"/nope", time.Second).Keys(ctx); err == nil {
		t.Fatal("expected an error for a 404")
	}
}

// A directory whose total changes on each request must still be read to the
// last page: a read that stops at the first change holds a part of the keys.
func TestKeysReadsAllPagesOfAChangingDirectory(t *testing.T) {
	const keys = 2*PageLimit + 500
	var requests atomic.Int64
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		n := requests.Add(1)
		offset, _ := strconv.Atoi(r.URL.Query().Get("offset"))
		count := min(PageLimit, max(0, keys-offset))
		var sb strings.Builder
		// the total moves by one key on each request
		fmt.Fprintf(&sb, `{"total":%d,"keys":[`, keys+int(n%2))
		for i := range count {
			if i > 0 {
				sb.WriteString(",")
			}
			fmt.Fprintf(&sb, `{"key":{"chunk_hash_hex":"%08x","model_name":"/models/x","kv_rank":16777472,"object_group_id":0,"cache_salt":""},"placements":[{"instance_id":"ns:eng:node1","incarnation":1,"tier":"l2","backend":"fs_native","size_bytes":1,"shared":true}],"num_tokens":256,"access_count":1}`, offset+i)
		}
		sb.WriteString("]}")
		_, _ = w.Write([]byte(sb.String()))
	}))
	defer srv.Close()
	s, err := NewClient(srv.URL, 5*time.Second).Keys(t.Context())
	if err != nil {
		t.Fatal(err)
	}
	if len(s.Keys) != keys {
		t.Fatalf("Keys returned %d keys of a %d-key directory", len(s.Keys), keys)
	}
	if got := requests.Load(); got != 3*keysReadAttempts {
		t.Fatalf("requests = %d, want %d (3 pages, %d attempts)", got, 3*keysReadAttempts, keysReadAttempts)
	}
}
