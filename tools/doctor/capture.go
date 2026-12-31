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

package main

import (
	"bufio"
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"net/http"
	"net/url"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"sync"
	"text/tabwriter"
	"time"

	"github.com/llm-d/llm-d-router/pkg/epp/scheduling/capture"
)

// callTimeout bounds each call that starts or stops a capture or reads its
// status. The call that reads the records lasts as long as the capture.
const callTimeout = 30 * time.Second

// startFlags maps the flags of capture to the query parameters of the start
// endpoint, which holds their defaults and limits.
var startFlags = []struct{ name, parameter, usage string }{
	{"duration", "duration", "how long to capture, for example 2m"},
	{"sample-rate", "sampleRate", "fraction of the scheduling decisions to record"},
	{"max-bytes", "maxBytes", "size at which a replica stops its capture"},
	{"block-size", "blockSize", "tokens per block of the prompt hashes"},
	{"prefix-producer", "prefixMatchInfoProducerName", "prefix producer whose match is recorded as the prediction"},
}

// replica is the metrics server of one router replica.
type replica struct {
	name  string // As given in --replicas.
	base  string
	token string
	path  string // Of the file for its records.
}

// captureReplicas runs one capture on every router replica at the same time
// and writes the records of each to a file. When ctx ends, it stops the
// captures and keeps the records they have.
func captureReplicas(ctx context.Context, args []string, out io.Writer) error {
	replicas, params, err := parseCaptureArgs(args)
	if err != nil {
		return err
	}
	if err := os.MkdirAll(filepath.Dir(replicas[0].path), 0o750); err != nil {
		return err
	}
	// The calls outlive ctx, so that an interrupt ends each capture through its
	// stop endpoint and not by closing a connection in the middle of a record.
	callCtx := context.WithoutCancel(ctx)
	statuses := make([]capture.Status, len(replicas))
	stop := func() {
		_ = forEach(replicas, func(i int, r replica) error {
			if statuses[i].State != capture.StateRunning {
				return nil
			}
			return r.call(callCtx, http.MethodPost, "stop", nil, &capture.Status{})
		})
	}
	err = forEach(replicas, func(i int, r replica) error {
		return r.call(callCtx, http.MethodPost, "start", params, &statuses[i])
	})
	if err != nil {
		stop()
		return err
	}
	fmt.Fprintf(out, "capturing on %d replicas for up to %s, an interrupt stops earlier\n", len(replicas), statuses[0].Duration)
	defer context.AfterFunc(ctx, stop)()

	final := make([]capture.Status, len(replicas))
	err = forEach(replicas, func(i int, r replica) error {
		if err := r.saveRecords(callCtx); err != nil {
			return err
		}
		return r.call(callCtx, http.MethodGet, "status", nil, &final[i])
	})
	return errors.Join(err, writeCaptures(out, replicas, final))
}

// writeCaptures prints a table of the captures that have ended.
func writeCaptures(out io.Writer, replicas []replica, statuses []capture.Status) error {
	w := tabwriter.NewWriter(out, 0, 0, 2, ' ', 0)
	header := "replica\trecords\tdropped\tunfinished\tstopped by\tfile\n"
	for i, r := range replicas {
		s := statuses[i]
		if s.State != capture.StateStopped {
			continue
		}
		fmt.Fprintf(w, "%s%s\t%d\t%d\t%d\t%s\t%s\n", header, r.name, s.Records, s.Dropped, s.Unfinished, s.StopReason, r.path)
		header = ""
	}
	return w.Flush()
}

func parseCaptureArgs(args []string) ([]replica, url.Values, error) {
	fs := flag.NewFlagSet("capture", flag.ContinueOnError)
	fs.SetOutput(io.Discard)
	list := fs.String("replicas", "", "comma-separated host:port or URL of each router replica's metrics server")
	dir := fs.String("out", ".", "directory for the captures, one file per replica")
	tokenFile := fs.String("token-file", "", "file with a bearer token that may use the capture endpoints")
	params := url.Values{}
	for _, f := range startFlags {
		fs.Func(f.name, f.usage, func(value string) error {
			params.Set(f.parameter, value)
			return nil
		})
	}
	if err := fs.Parse(args); err != nil {
		return nil, nil, fmt.Errorf("%w\n%s", err, usage)
	}
	if *list == "" || fs.NArg() > 0 {
		return nil, nil, errors.New(usage)
	}
	var token string
	if *tokenFile != "" {
		b, err := os.ReadFile(filepath.Clean(*tokenFile))
		if err != nil {
			return nil, nil, err
		}
		token = strings.TrimSpace(string(b))
	}
	var replicas []replica
	for name := range strings.SplitSeq(*list, ",") {
		r := replica{name: strings.TrimSpace(name), token: token}
		r.base = r.name
		if !strings.Contains(r.base, "://") {
			r.base = "http://" + r.base
		}
		u, err := url.Parse(r.base)
		if err != nil {
			return nil, nil, err
		}
		if u.Host == "" {
			return nil, nil, fmt.Errorf("replica %q has no host", r.name)
		}
		r.path = filepath.Join(*dir, fileName(u.Host+u.Path)+".ndjson")
		if slices.ContainsFunc(replicas, func(other replica) bool { return other.path == r.path }) {
			return nil, nil, fmt.Errorf("replica %q is listed twice", r.name)
		}
		replicas = append(replicas, r)
	}
	return replicas, params, nil
}

// fileName replaces every character of an address that is not a letter, a
// digit, a dot or a hyphen.
func fileName(address string) string {
	return strings.Map(func(c rune) rune {
		if c == '.' || c == '-' || '0' <= c && c <= '9' || 'a' <= c && c <= 'z' || 'A' <= c && c <= 'Z' {
			return c
		}
		return '_'
	}, address)
}

// forEach calls f for every replica at the same time and joins the errors.
func forEach(replicas []replica, f func(int, replica) error) error {
	errs := make([]error, len(replicas))
	var wg sync.WaitGroup
	for i, r := range replicas {
		wg.Go(func() {
			if err := f(i, r); err != nil {
				errs[i] = fmt.Errorf("%s: %w", r.name, err)
			}
		})
	}
	wg.Wait()
	return errors.Join(errs...)
}

// call calls a capture endpoint that answers with the status of the capture.
func (r replica) call(ctx context.Context, method, endpoint string, params url.Values, status *capture.Status) error {
	ctx, cancel := context.WithTimeout(ctx, callTimeout)
	defer cancel()
	resp, err := r.open(ctx, method, endpoint, params)
	if err != nil {
		return err
	}
	defer func() { _ = resp.Body.Close() }()
	return json.NewDecoder(resp.Body).Decode(status)
}

// open sends a request to a capture endpoint and returns the response, whose
// status is 200.
func (r replica) open(ctx context.Context, method, endpoint string, params url.Values) (*http.Response, error) {
	target := strings.TrimSuffix(r.base, "/") + "/debug/capture/" + endpoint
	if len(params) > 0 {
		target += "?" + params.Encode()
	}
	req, err := http.NewRequestWithContext(ctx, method, target, nil)
	if err != nil {
		return nil, err
	}
	if r.token != "" {
		req.Header.Set("Authorization", "Bearer "+r.token)
	}
	resp, err := http.DefaultClient.Do(req)
	if err != nil {
		return nil, err
	}
	if resp.StatusCode == http.StatusOK {
		return resp, nil
	}
	defer func() { _ = resp.Body.Close() }()
	body, _ := io.ReadAll(io.LimitReader(resp.Body, 1<<10))
	return nil, fmt.Errorf("%s: %s: %s", endpoint, resp.Status, bytes.TrimSpace(body))
}

// saveRecords writes the records of the running capture to the replica's file
// until the capture stops. The file holds whole records only, also when the
// connection breaks. The replica ends a capture whose reader leaves, but not one
// that never had a reader.
func (r replica) saveRecords(ctx context.Context) (err error) {
	resp, err := r.open(ctx, http.MethodGet, "records", nil)
	if err != nil {
		return errors.Join(err, r.call(ctx, http.MethodPost, "stop", nil, &capture.Status{}))
	}
	defer func() { _ = resp.Body.Close() }()
	f, err := os.Create(r.path)
	if err != nil {
		return err
	}
	defer func() { err = errors.Join(err, f.Close()) }()
	reader := bufio.NewReader(resp.Body)
	for {
		line, err := reader.ReadBytes('\n')
		if errors.Is(err, io.EOF) && len(line) == 0 {
			return nil
		}
		if err != nil {
			return fmt.Errorf("records: %w", err)
		}
		if _, err := f.Write(line); err != nil {
			return err
		}
	}
}
