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

// Package mpmetrics reads the load an LMCache server reports on its HTTP
// metrics endpoint (--http-port). Submitted minus finished retrieves is the
// number of requests the server is loading KV for at this moment, from every
// pod on its node, whichever EPP replica or pool sent them. The TTFT scorer
// uses it as the observed fetch load of the node.
package mpmetrics

import (
	"bufio"
	"context"
	"errors"
	"fmt"
	"io"
	"net"
	"net/http"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
	"time"

	"github.com/go-logr/logr"

	"github.com/llm-d/llm-d-router/pkg/common/observability/logging"
)

// Load is one server's in-flight work at the time of the scrape.
type Load struct {
	// Retrieves is submitted minus finished retrieves over all devices: the
	// requests the server is loading KV for right now.
	Retrieves int `json:"retrieves"`
	// Stores is submitted minus finished stores: KV going into L1 after a
	// prefill, which shares the server's workers with the retrieves.
	Stores int       `json:"stores"`
	At     time.Time `json:"at"`
}

// Target is one server to scrape.
type Target struct {
	ID string // instance_id
	IP string // the IP the server registered with the coordinator
}

// Poller scrapes the targets at a fixed interval and keeps the last load of
// each. A failed scrape drops the server's value, so a consumer never acts
// on a stale number.
type Poller struct {
	port     int
	interval time.Duration
	client   *http.Client
	targets  func() []Target
	log      logr.Logger
	now      func() time.Time

	mu      sync.RWMutex
	loads   map[string]Load
	scrapes atomic.Int64
	errors  atomic.Int64
}

// New returns a poller. targets is called before every round, so servers
// that register later are picked up.
func New(port int, interval time.Duration, targets func() []Target, log logr.Logger) *Poller {
	timeout := interval
	if timeout < 200*time.Millisecond {
		timeout = 200 * time.Millisecond
	}
	if timeout > 2*time.Second {
		timeout = 2 * time.Second
	}
	return &Poller{port: port, interval: interval, client: &http.Client{Timeout: timeout}, targets: targets, log: log, now: time.Now, loads: map[string]Load{}}
}

// Run scrapes until ctx ends.
func (p *Poller) Run(ctx context.Context) {
	t := time.NewTicker(p.interval)
	defer t.Stop()
	for {
		p.ScrapeOnce(ctx)
		select {
		case <-ctx.Done():
			return
		case <-t.C:
		}
	}
}

// ScrapeOnce scrapes every target, concurrently, and waits for all.
func (p *Poller) ScrapeOnce(ctx context.Context) {
	var wg sync.WaitGroup
	for _, tg := range p.targets() {
		if tg.IP == "" {
			continue
		}
		wg.Add(1)
		go func(tg Target) {
			defer wg.Done()
			l, err := p.scrape(ctx, tg)
			p.scrapes.Add(1)
			p.mu.Lock()
			defer p.mu.Unlock()
			if err != nil {
				p.errors.Add(1)
				delete(p.loads, tg.ID)
				p.log.V(logging.DEBUG).Info("LMCache server metrics scrape failed", "server", tg.ID, "ip", tg.IP, "err", err.Error())
				return
			}
			p.loads[tg.ID] = l
		}(tg)
	}
	wg.Wait()
}

func (p *Poller) scrape(ctx context.Context, tg Target) (Load, error) {
	url := "http://" + net.JoinHostPort(tg.IP, strconv.Itoa(p.port)) + "/metrics"
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, url, nil)
	if err != nil {
		return Load{}, err
	}
	resp, err := p.client.Do(req)
	if err != nil {
		return Load{}, err
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		return Load{}, fmt.Errorf("%s: %s", url, resp.Status)
	}
	l, err := Parse(resp.Body)
	if err != nil {
		return Load{}, err
	}
	l.At = p.now()
	return l, nil
}

// Load returns the last scraped load of a server, if the last scrape of it
// succeeded.
func (p *Poller) Load(id string) (Load, bool) {
	p.mu.RLock()
	defer p.mu.RUnlock()
	l, ok := p.loads[id]
	return l, ok
}

// Snapshot returns the last load of every server.
func (p *Poller) Snapshot() map[string]Load {
	p.mu.RLock()
	defer p.mu.RUnlock()
	out := make(map[string]Load, len(p.loads))
	for k, v := range p.loads {
		out[k] = v
	}
	return out
}

// Counters returns the number of scrapes and of failed scrapes.
func (p *Poller) Counters() (scrapes, failures int64) {
	return p.scrapes.Load(), p.errors.Load()
}

// ErrNoCounters says the exposition has none of the retrieve or store
// counters (an LMCache server version that does not export them).
var ErrNoCounters = errors.New("no lmcache_mp retrieve or store counters in the exposition")

// Parse sums the retrieve and store counters of a Prometheus text
// exposition over all label sets (one series per device) and returns the
// in-flight counts.
func Parse(r io.Reader) (Load, error) {
	var subR, finR, subS, finS float64
	found := false
	sc := bufio.NewScanner(r)
	sc.Buffer(make([]byte, 64*1024), 4<<20)
	for sc.Scan() {
		line := sc.Text()
		if line == "" || line[0] == '#' {
			continue
		}
		var dst *float64
		switch name := metricName(line); name {
		case "lmcache_mp_num_submitted_retrieves_total":
			dst = &subR
		case "lmcache_mp_num_finished_retrieves_total":
			dst = &finR
		case "lmcache_mp_num_submitted_stores_total":
			dst = &subS
		case "lmcache_mp_num_finished_stores_total":
			dst = &finS
		default:
			continue
		}
		v, ok := sampleValue(line)
		if !ok {
			continue
		}
		found = true
		*dst += v
	}
	if err := sc.Err(); err != nil {
		return Load{}, err
	}
	if !found {
		return Load{}, ErrNoCounters
	}
	return Load{Retrieves: clamp(subR - finR), Stores: clamp(subS - finS)}, nil
}

// metricName is the series name before the labels or the first space.
func metricName(line string) string {
	end := strings.IndexAny(line, "{ ")
	if end < 0 {
		return line
	}
	return line[:end]
}

// sampleValue is the value after the labels (a timestamp may follow it).
func sampleValue(line string) (float64, bool) {
	rest := line
	if i := strings.IndexByte(line, '{'); i >= 0 {
		j := strings.LastIndexByte(line, '}')
		if j < i {
			return 0, false
		}
		rest = line[j+1:]
	} else if i := strings.IndexByte(line, ' '); i >= 0 {
		rest = line[i:]
	}
	fields := strings.Fields(rest)
	if len(fields) == 0 {
		return 0, false
	}
	v, err := strconv.ParseFloat(fields[0], 64)
	return v, err == nil
}

func clamp(v float64) int {
	if v < 0 {
		return 0
	}
	return int(v + 0.5)
}
