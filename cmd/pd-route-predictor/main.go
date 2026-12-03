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
	"flag"
	"log/slog"
	"net/http"
	"os"
	"os/signal"
	"syscall"
	"time"

	"github.com/llm-d/llm-d-router/pkg/pdroutepredictor"
)

func main() {
	os.Exit(run())
}

func run() int {
	address := flag.String("listen", ":8080", "HTTP listen address")
	seed := flag.String("calibration", "", "optional calibration observation JSONL")
	state := flag.String("state-dir", "/state", "persisted observations and models")
	interval := flag.Duration("train-interval", time.Minute, "interval between model updates")
	flag.Parse()
	if *interval <= 0 {
		slog.Error("train-interval must be positive")
		return 1
	}
	service, err := pdroutepredictor.New(*seed, *state)
	if err != nil {
		slog.Error("start predictor", "error", err)
		return 1
	}
	ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt, syscall.SIGTERM)
	defer stop()
	server := &http.Server{Addr: *address, Handler: service.Handler(), ReadHeaderTimeout: 2 * time.Second, ReadTimeout: 5 * time.Second, WriteTimeout: 5 * time.Second}
	go func() {
		timer := time.NewTicker(*interval)
		defer timer.Stop()
		for {
			select {
			case <-ctx.Done():
				return
			case <-timer.C:
				if err := service.Train(); err != nil {
					slog.Error("update predictor", "error", err)
				}
			}
		}
	}()
	serveResult := make(chan error, 1)
	go func() {
		serveResult <- server.ListenAndServe()
	}()
	select {
	case err := <-serveResult:
		if err != nil && !errors.Is(err, http.ErrServerClosed) {
			slog.Error("serve predictor", "error", err)
			return 1
		}
	case <-ctx.Done():
		shutdown, cancel := context.WithTimeout(context.Background(), 5*time.Second)
		defer cancel()
		if err := server.Shutdown(shutdown); err != nil {
			slog.Error("shut down predictor", "error", err)
			return 1
		}
	}
	return 0
}
