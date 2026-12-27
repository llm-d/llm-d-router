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
	"time"

	"golang.org/x/sync/errgroup"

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

// serve runs srv and the components until ctx ends or any of them fails, then
// stops them in this order:
//
//  1. onDrain runs and srv.StartDrain is called.
//  2. After cfg.DrainTimeout, srv shuts down within cfg.ShutdownTimeout. A srv
//     that never opened its listener skips the drain window.
//  3. The components stop together, and serve waits for them.
//
// srv opens its listener once ready is closed; a nil ready opens it at once.
// lis, when non-nil, is the bound listener of srv.
// serve returns the first failure and the error of the server shutdown, joined.
func serve(ctx context.Context, srv *server.Server, cfg config.ServerConfig, lis net.Listener, ready <-chan struct{}, onDrain func(), components ...component) error {
	runCtx, stopComponents := context.WithCancel(context.Background())
	defer stopComponents()
	// failed ends at the first failure. It does not stop the other components.
	g, failed := errgroup.WithContext(context.Background())
	for _, c := range components {
		g.Go(func() error {
			err := c.run(runCtx)
			if runCtx.Err() != nil && (err == nil || errors.Is(err, context.Canceled)) {
				return nil
			}
			if err == nil {
				err = errors.New("stopped")
			}
			return fmt.Errorf("%s: %w", c.name, err)
		})
	}

	// srvCtx bounds the certificate reloader of srv, so it ends after Shutdown.
	srvCtx, cancelSrv := context.WithCancel(context.Background())
	defer cancelSrv()
	stopping := make(chan struct{})
	srvDone := make(chan struct{})
	g.Go(func() error {
		defer close(srvDone)
		if ready != nil {
			select {
			case <-ready:
			case <-stopping:
				if lis != nil {
					_ = lis.Close()
				}
				return nil
			}
		}
		var err error
		if lis != nil {
			err = srv.Serve(srvCtx, lis)
		} else {
			err = srv.ListenAndServe(srvCtx)
		}
		if errors.Is(err, http.ErrServerClosed) {
			return nil
		}
		return fmt.Errorf("server: %w", err)
	})

	select {
	case <-ctx.Done():
		setupLog.Info("Shutdown signal received, draining", "drain_timeout", cfg.DrainTimeout)
	case <-failed.Done():
		setupLog.Error(context.Cause(failed), "Component failed, shutting down", "drain_timeout", cfg.DrainTimeout)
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
	shutdownErr := srv.Shutdown(shutdownCtx)
	cancel()
	if shutdownErr != nil {
		shutdownErr = fmt.Errorf("server shutdown: %w", shutdownErr)
	}
	<-srvDone
	cancelSrv()

	stopComponents()
	return errors.Join(g.Wait(), shutdownErr)
}

// serveMetrics serves mux on addr until ctx ends.
func serveMetrics(ctx context.Context, addr string, mux http.Handler) error {
	return serveMetricsWithTimeout(ctx, addr, nil, mux, metricsShutdownTimeout)
}

// serveMetricsWithTimeout serves mux on lis, or listens on addr when lis is
// nil, and drains active requests for up to shutdownTimeout after ctx ends.
func serveMetricsWithTimeout(ctx context.Context, addr string, lis net.Listener, mux http.Handler, shutdownTimeout time.Duration) error {
	srv := &http.Server{Addr: addr, Handler: mux, ReadHeaderTimeout: 10 * time.Second}

	// Shutdown runs when ctx ends or when cancel runs after Serve returns.
	shutdownCtx, cancel := context.WithCancel(ctx)
	defer cancel()

	shutdownDone := make(chan struct{})
	go func() {
		defer close(shutdownDone)
		<-shutdownCtx.Done()
		graceCtx, graceCancel := context.WithTimeout(context.WithoutCancel(ctx), shutdownTimeout)
		defer graceCancel()
		_ = srv.Shutdown(graceCtx)
	}()

	var err error
	if lis != nil {
		err = srv.Serve(lis)
	} else {
		err = srv.ListenAndServe()
	}
	cancel()
	<-shutdownDone

	if err != nil && (!errors.Is(err, http.ErrServerClosed) || ctx.Err() == nil) {
		return fmt.Errorf("metrics server: %w", err)
	}
	return nil
}
