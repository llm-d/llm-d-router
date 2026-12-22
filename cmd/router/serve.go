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
	"context"
	"errors"
	"fmt"
	"net"
	"net/http"
	"sync"
	"time"

	"github.com/llm-d/llm-d-router/pkg/coordinator/config"
	"github.com/llm-d/llm-d-router/pkg/coordinator/server"
)

// metricsShutdownTimeout bounds the shutdown of the file-discovery metrics
// server, so a scraper holding a connection cannot block exit.
const metricsShutdownTimeout = 5 * time.Second

// component is a background loop that runs until its context ends.
type component struct {
	name string
	run  func(context.Context) error
}

// stage is a set of components that stop together.
type stage []component

// serve runs srv and the stages until ctx ends or any of them fails, then
// stops them in this order:
//
//  1. onDrain runs and srv starts draining: /readyz answers 503 and every
//     response closes its connection.
//  2. After cfg.DrainTimeout, srv shuts down within cfg.ShutdownTimeout. A srv
//     that never opened its listener skips the drain window.
//  3. Each stage stops, in the order given, and serve waits for it.
//
// srv opens its listener once ready is closed; a nil ready opens it at once.
// lis, when non-nil, is the bound listener of srv.
// serve returns the first failure, the next failure, and the errors of the
// shutdown, joined. Failures beyond those two are logged.
func serve(ctx context.Context, srv *server.Server, cfg config.ServerConfig, lis net.Listener, ready <-chan struct{}, onDrain func(), stages ...stage) error {
	failed := make(chan error, 1)
	fail := func(err error) {
		select {
		case failed <- err:
		default:
			setupLog.Error(err, "Component failed after an earlier failure")
		}
	}

	type running struct {
		cancel context.CancelFunc
		wg     sync.WaitGroup
		mu     sync.Mutex
		errs   []error
	}
	runs := make([]*running, len(stages))
	for i, st := range stages {
		r := &running{}
		var sctx context.Context
		sctx, r.cancel = context.WithCancel(context.Background())
		runs[i] = r
		for _, c := range st {
			r.wg.Go(func() {
				err := c.run(sctx)
				if sctx.Err() != nil {
					if err != nil && !errors.Is(err, context.Canceled) {
						r.mu.Lock()
						r.errs = append(r.errs, fmt.Errorf("%s: %w", c.name, err))
						r.mu.Unlock()
					}
					return
				}
				if err == nil {
					err = errors.New("stopped")
				}
				fail(fmt.Errorf("%s: %w", c.name, err))
			})
		}
	}

	// srvCtx bounds the certificate reloader of srv, so it ends after Shutdown.
	srvCtx, cancelSrv := context.WithCancel(context.Background())
	defer cancelSrv()
	stopping := make(chan struct{})
	srvDone := make(chan struct{})
	go func() {
		defer close(srvDone)
		if ready != nil {
			select {
			case <-ready:
			case <-stopping:
				if lis != nil {
					_ = lis.Close()
				}
				return
			}
		}
		var err error
		if lis != nil {
			err = srv.Serve(srvCtx, lis)
		} else {
			err = srv.ListenAndServe(srvCtx)
		}
		if !errors.Is(err, http.ErrServerClosed) {
			fail(fmt.Errorf("server: %w", err))
		}
	}()

	var cause error
	select {
	case <-ctx.Done():
		setupLog.Info("Shutdown signal received, draining", "drain_timeout", cfg.DrainTimeout)
	case cause = <-failed:
		setupLog.Error(cause, "Component failed, shutting down", "drain_timeout", cfg.DrainTimeout)
	}

	onDrain()
	srv.StartDrain()
	listening := ready == nil
	if !listening {
		select {
		case <-ready:
			listening = true
		default:
		}
	}
	if cfg.DrainTimeout > 0 && listening {
		select {
		case <-time.After(cfg.DrainTimeout):
		case <-srvDone:
		}
	}
	close(stopping)
	shutdownCtx, cancel := context.WithTimeout(context.Background(), cfg.ShutdownTimeout)
	errs := []error{cause}
	if err := srv.Shutdown(shutdownCtx); err != nil {
		errs = append(errs, fmt.Errorf("server shutdown: %w", err))
	}
	cancel()
	<-srvDone
	cancelSrv()

	for _, r := range runs {
		r.cancel()
		r.wg.Wait()
		errs = append(errs, r.errs...)
	}
	// A failure after the shutdown trigger can still be buffered.
	select {
	case err := <-failed:
		errs = append(errs, err)
	default:
	}
	return errors.Join(errs...)
}

// serveMetrics serves mux on addr until ctx ends.
func serveMetrics(ctx context.Context, addr string, mux http.Handler) error {
	srv := &http.Server{Addr: addr, Handler: mux, ReadHeaderTimeout: 10 * time.Second}
	stop := context.AfterFunc(ctx, func() {
		shutdownCtx, cancel := context.WithTimeout(context.Background(), metricsShutdownTimeout)
		defer cancel()
		_ = srv.Shutdown(shutdownCtx)
	})
	defer stop()
	if err := srv.ListenAndServe(); err != nil && !errors.Is(err, http.ErrServerClosed) {
		return fmt.Errorf("metrics server: %w", err)
	}
	return nil
}
