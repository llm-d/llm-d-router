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
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"time"
)

// Client reads the coordinator's directory and registry.
type Client struct {
	base string
	http *http.Client
}

// NewClient returns a client for the coordinator at base (for example
// http://lmcache-coordinator:9300).
func NewClient(base string, timeout time.Duration) *Client {
	return &Client{base: base, http: &http.Client{Timeout: timeout}}
}

func (c *Client) get(ctx context.Context, path string, out any) error {
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, c.base+path, nil)
	if err != nil {
		return err
	}
	resp, err := c.http.Do(req)
	if err != nil {
		return err
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		b, _ := io.ReadAll(io.LimitReader(resp.Body, 512))
		return fmt.Errorf("coordinator %s: %s: %s", path, resp.Status, string(b))
	}
	return json.NewDecoder(resp.Body).Decode(out)
}

// PageLimit is the largest page GET /directory/keys serves (its default is
// 1,000; more than 10,000 is a 422).
const PageLimit = 10000

// Keys returns the whole directory (GET /directory/keys), page by page.
// The coordinator documents that pages of a changing directory may skip or
// repeat keys. A repeat replaces in the index; a skip would hide a chunk
// until the next snapshot, so when the directory's total changes while the
// pages are read, the read starts over (up to keysReadAttempts times). Each
// read goes to the last page, so the read that is accepted after the last
// attempt holds all pages.
func (c *Client) Keys(ctx context.Context) (*KeysSnapshot, error) {
	var out *KeysSnapshot
	for attempt := 0; attempt < keysReadAttempts; attempt++ {
		snap, consistent, err := c.readKeys(ctx)
		if err != nil {
			return nil, err
		}
		out = snap
		if consistent {
			break
		}
	}
	return out, nil
}

// keysReadAttempts bounds the restarts of a directory read whose total
// changed between pages.
const keysReadAttempts = 3

// readKeys reads all pages of the directory. The second result is false when
// the total changed between pages.
func (c *Client) readKeys(ctx context.Context) (*KeysSnapshot, bool, error) {
	out := &KeysSnapshot{}
	consistent := true
	for offset := 0; ; offset += PageLimit {
		var page KeysSnapshot
		if err := c.get(ctx, fmt.Sprintf("/directory/keys?limit=%d&offset=%d", PageLimit, offset), &page); err != nil {
			return nil, false, err
		}
		if offset > 0 && page.Total != out.Total {
			consistent = false
		}
		out.Total = page.Total
		out.Keys = append(out.Keys, page.Keys...)
		if len(page.Keys) < PageLimit || offset+PageLimit >= page.Total {
			return out, consistent, nil
		}
	}
}

// KeyCount returns the number of keys in the directory. It reads one page of
// one key from GET /directory/keys and returns the total of that page, so
// its cost does not increase with the size of the directory.
func (c *Client) KeyCount(ctx context.Context) (int, error) {
	var page KeysSnapshot
	if err := c.get(ctx, "/directory/keys?limit=1&offset=0", &page); err != nil {
		return 0, err
	}
	return page.Total, nil
}

// Instances returns the server registry (GET /instances).
func (c *Client) Instances(ctx context.Context) ([]Instance, error) {
	var s Instances
	if err := c.get(ctx, "/instances", &s); err != nil {
		return nil, err
	}
	return s.Instances, nil
}

// Usage returns used and capacity bytes per server compartment
// (GET /instances/usage).
func (c *Client) Usage(ctx context.Context) ([]InstanceUsage, error) {
	var s Usage
	if err := c.get(ctx, "/instances/usage", &s); err != nil {
		return nil, err
	}
	return s.Instances, nil
}
