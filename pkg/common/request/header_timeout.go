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

package request

import (
	"context"
	"fmt"
	"io"
	"net/http"
	"time"
)

// SendWithHeaderTimeout calls send, which returns at the response headers as
// http.RoundTripper does, and cancels its context when it has not returned
// within d. The error then wraps timeoutErr. The timer stops at the headers, so
// the body that follows is not bounded. A d that is not positive sets no timer.
func SendWithHeaderTimeout(ctx context.Context, d time.Duration, timeoutErr error, send func(context.Context) (*http.Response, error)) (*http.Response, error) {
	if d <= 0 {
		return send(ctx)
	}
	sendCtx, cancel := context.WithCancelCause(ctx)
	timer := time.AfterFunc(d, func() { cancel(timeoutErr) })
	resp, err := send(sendCtx)
	if !timer.Stop() {
		// The timer fired before the headers arrived.
		if err == nil {
			_ = resp.Body.Close()
		}
		// A caller that went away as the timer fired is not a header timeout.
		// The transport returns the cause of sendCtx, timeoutErr once the timer
		// fired, so the caller's error is returned instead of err.
		if callerErr := ctx.Err(); callerErr != nil {
			return nil, callerErr
		}
		return nil, fmt.Errorf("%w after %v", timeoutErr, d)
	}
	if err != nil {
		cancel(nil)
		return nil, err
	}
	resp.Body = &cancelOnClose{ReadCloser: resp.Body, cancel: cancel}
	return resp, nil
}

// cancelOnClose releases the context of a response when its body is closed.
type cancelOnClose struct {
	io.ReadCloser
	cancel context.CancelCauseFunc
}

func (b *cancelOnClose) Close() error {
	err := b.ReadCloser.Close()
	b.cancel(nil)
	return err
}
