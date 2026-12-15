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

	"golang.org/x/sync/errgroup"

	"github.com/llm-d/llm-d-router/pkg/coordinator/config"
	"github.com/llm-d/llm-d-router/pkg/coordinator/server"
)

func runWithFrontend(ctx context.Context, srv *server.Server, cfg config.ServerConfig, publicListener, callbackListener net.Listener) error {
	if callbackListener == nil {
		var err error
		callbackListener, err = (&net.ListenConfig{}).Listen(ctx, "tcp4", cfg.Loopback.CallbackAddr)
		if err != nil {
			return fmt.Errorf("generation listener: %w", err)
		}
	}
	protocols := new(http.Protocols)
	protocols.SetUnencryptedHTTP2(true)
	callback := &http.Server{
		Handler:     srv.VLLMGenerationHandler(),
		Protocols:   protocols,
		ReadTimeout: cfg.ReadTimeout,
	}

	group, groupCtx := errgroup.WithContext(ctx)
	group.Go(func() error {
		if err := callback.Serve(callbackListener); !errors.Is(err, http.ErrServerClosed) {
			return fmt.Errorf("generation listener: %w", err)
		}
		return nil
	})
	group.Go(func() error {
		// Keep the callback available until public requests finish draining.
		err := run(groupCtx, srv, cfg, publicListener)
		return errors.Join(err, callback.Close())
	})
	return group.Wait()
}
