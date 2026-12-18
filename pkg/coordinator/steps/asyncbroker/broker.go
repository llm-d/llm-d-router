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

package asyncbroker

import (
	"context"
	"errors"
	"fmt"
	"net/http"
	"strconv"
	"strings"
	"time"

	"github.com/go-logr/logr"
	"github.com/llm-d/llm-d-async/api"
	"github.com/llm-d/llm-d-async/producer"
	"github.com/redis/go-redis/v9"
	ctrl "sigs.k8s.io/controller-runtime"
	"sigs.k8s.io/controller-runtime/pkg/log"

	"github.com/llm-d/llm-d-router/pkg/common/clamp"
	logutil "github.com/llm-d/llm-d-router/pkg/common/observability/logging"
	reqcommon "github.com/llm-d/llm-d-router/pkg/common/request"

	"github.com/llm-d/llm-d-router/pkg/coordinator/gateway"
	coordmetrics "github.com/llm-d/llm-d-router/pkg/coordinator/metrics"
	"github.com/llm-d/llm-d-router/pkg/coordinator/pipeline"
)

// StepName is the step's type string in the pipeline config.
const StepName = "async-broker"

func init() {
	pipeline.Register(StepName, New)
}

// asyncSubmitter is the subset of producer.Producer the step needs.
type asyncSubmitter interface {
	SubmitRequest(ctx context.Context, req api.Request) error
	CancelRequests(ctx context.Context, requestIDs []string) error
}

// maxTimeoutSeconds is the largest timeout that fits in a time.Duration without
// overflowing. Enqueue mode sets no MaxSeconds, so a client value above this
// would wrap to a negative or tiny deadline that the producer rejects as a
// transport failure.
const maxTimeoutSeconds = clamp.MaxDurationSeconds

// waitPollInterval is the poll cadence when the multiplexed wake-up is
// unavailable (Redis without keyspace notifications, or wakeup_mode: poll).
const waitPollInterval = 200 * time.Millisecond

// waitBackupPollInterval is the slow safety poll under the notify wake-up:
// keyspace notifications are fire and forget, so a lost notification is
// recovered on the next backup tick rather than never.
const waitBackupPollInterval = 2 * time.Second

// waitGraceFloor is the shortest mailbox TTL a wait delivery sets. It
// exceeds waitBackupPollInterval, so a waiter attached to the same id that
// missed the wake-up still reads the result on its next poll.
const waitGraceFloor = 5 * time.Second

// Step bridges the coordinator to the llm-d-async broker. A
// request that carries the mode header opts into async serving: passthrough
// labels it (quota classification, objective and fairness headers) and lets
// the pipeline continue; enqueue and wait hand it to the async processor via
// the broker queue and serve the response themselves; without the header the
// step is a no-op (see Execute). The step must run first in the pipeline
// (enforced by the builder), and it registers the result retrieval routes
// (GET/DELETE /v1/requests/{id}) on the coordinator listener.
type Step struct {
	cfg           *asyncBrokerConfig
	rdb           redis.UniversalClient
	sub           asyncSubmitter
	quota         *asyncQuotaClassifier
	waiter        *asyncResultWaiter // nil = poll mode
	waiterCancel  context.CancelFunc
	evalTransport evalTransport
	mirrors       *mirrorManager
	// logger serves construction-time messages and the registered route
	// handlers, which run outside a pipeline request context.
	logger logr.Logger
}

var _ pipeline.Step = (*Step)(nil)

// New builds the step from its params block. It connects to
// the Redis broker at construction; wakeup_mode auto probes the server's
// keyspace-notification support once at startup.
func New(_ *gateway.Client, params map[string]any) (pipeline.Step, error) {
	cfg, err := parseAsyncBrokerConfig(params)
	if err != nil {
		return nil, fmt.Errorf("async-broker: %w", err)
	}
	rdb, db, err := newRedisUniversalClient(cfg.RedisURL, cfg.RedisMode, cfg.RedisAddrs, cfg.RedisMasterName, false)
	if err != nil {
		return nil, fmt.Errorf("async-broker: invalid redis_url: %w", err)
	}

	prod, err := producer.NewRedisSortedSetProducer(producer.RedisSortedSetConfig{
		RequestQueueName: cfg.DefaultQueue,
		// Placeholder: every message sets its own per-request result key.
		ResultQueueName: resultKeyPrefix + "unrouted",
	}, producer.WithRedisClient(rdb))
	if err != nil {
		_ = rdb.Close()
		return nil, fmt.Errorf("async-broker: failed to create producer: %w", err)
	}

	logger := ctrl.Log.WithName(StepName)
	s := &Step{
		cfg:    cfg,
		rdb:    rdb,
		sub:    prod,
		quota:  &asyncQuotaClassifier{rdb: rdb, cfg: cfg.Quota, logger: logger},
		logger: logger,
	}
	if len(cfg.MirroringConfig) > 0 {
		evalTransport, err := newEvalTransport(cfg.EvalTransport, evalTransportDeps{
			primaryRedis: rdb,
			logger:       logger.WithName("eval-transport"),
		})
		if err != nil {
			_ = rdb.Close()
			return nil, fmt.Errorf("async-broker: %w", err)
		}
		mirrors, err := newMirrorManager(cfg.MirroringConfig, cfg.EvalQueue, evalTransport, rdb, logger)
		if err != nil {
			_ = evalTransport.close()
			_ = rdb.Close()
			return nil, fmt.Errorf("async-broker: %w", err)
		}
		s.evalTransport = evalTransport
		s.mirrors = mirrors
	}
	switch cfg.WakeupMode {
	case "poll":
	case "notify":
		wCtx, wCancel := context.WithCancel(context.Background())
		s.waiterCancel = wCancel
		s.waiter = newAsyncResultWaiter(wCtx, rdb, db, logger)
	default: // auto
		if isClusterClient(rdb) {
			logger.Info("wait mode using polling in Redis cluster mode")
		} else {
			detectCtx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
			enabled := asyncNotificationsEnabled(detectCtx, rdb)
			cancel()
			if enabled {
				wCtx, wCancel := context.WithCancel(context.Background())
				s.waiterCancel = wCancel
				s.waiter = newAsyncResultWaiter(wCtx, rdb, db, logger)
				logger.Info("wait mode using keyspace-notification wake-up")
			} else {
				logger.Info("Redis keyspace notifications not enabled (notify-keyspace-events needs K and l), wait mode falls back to polling")
			}
		}
	}
	return s, nil
}

// Close releases background goroutines, eval transport, and Redis connections owned by the step.
func (s *Step) Close() error {
	if s.waiterCancel != nil {
		s.waiterCancel()
	}
	var mirrorErr error
	if s.mirrors != nil {
		mirrorErr = s.mirrors.close()
	}
	var evalErr error
	if s.evalTransport != nil {
		evalErr = s.evalTransport.close()
	}
	rdbErr := s.rdb.Close()
	return errors.Join(mirrorErr, evalErr, rdbErr)
}

func (s *Step) Name() string { return StepName }

func (s *Step) Execute(ctx context.Context, reqCtx *pipeline.RequestContext) error {
	// Async serving applies to JSON HTTP requests only. A native gRPC Generate
	// request cannot receive an OpenAI JSON error, so the step leaves it
	// untouched even when it carries the mode header.
	if reqCtx.IsNativeGRPC() {
		return nil
	}
	headerVal := reqCtx.OriginalHeaders.Get(s.cfg.ModeHeader)
	if headerVal == "" {
		// No mode header means the request did not opt into async serving:
		// leave it untouched. AP dispatches re-enter the pipeline this way,
		// since the step never forwards the mode header onto queued messages.
		return nil
	}

	w := reqCtx.ResponseWriter
	mode := asyncMode(strings.ToLower(headerVal))
	switch mode {
	case asyncModePassthrough, asyncModeEnqueue, asyncModeWait:
	default:
		writeOpenAIError(w, http.StatusBadRequest, "invalid_request_error", api.ErrCodeInvalidRequest,
			fmt.Sprintf("unknown %s value", s.cfg.ModeHeader))
		return responded(http.StatusBadRequest, pipeline.ErrBadRequest)
	}
	if reqCtx.Stream && mode != asyncModePassthrough {
		writeOpenAIError(w, http.StatusBadRequest, "invalid_request_error", api.ErrCodeInvalidRequest,
			"stream is only supported in passthrough mode")
		return responded(http.StatusBadRequest, pipeline.ErrBadRequest)
	}
	if reqCtx.Model == "" {
		writeOpenAIError(w, http.StatusBadRequest, "invalid_request_error", api.ErrCodeInvalidRequest,
			"model is required")
		return responded(http.StatusBadRequest, pipeline.ErrBadRequest)
	}
	// The result key joins tenant and id with ":", so a ":" in the tenant
	// would alias another (tenant, id) pair's key and leak results across
	// tenants. The request id is server-validated to alphanumerics and
	// dashes, so it cannot collide.
	tenant := reqCtx.OriginalHeaders.Get(s.cfg.TenantHeader)
	if tenant == "" {
		tenant = defaultAsyncTenant
	}
	if strings.Contains(tenant, ":") {
		writeOpenAIError(w, http.StatusBadRequest, "invalid_request_error", api.ErrCodeInvalidRequest,
			fmt.Sprintf("%s must not contain %q", s.cfg.TenantHeader, ":"))
		return responded(http.StatusBadRequest, pipeline.ErrBadRequest)
	}

	if mode == asyncModePassthrough {
		return s.passthrough(ctx, reqCtx, tenant)
	}
	w.Header().Set(reqcommon.RequestIDHeaderKey, reqCtx.RequestID)
	return s.serveQueued(ctx, reqCtx, mode, tenant)
}

// passthrough labels the request and lets the pipeline serve it: quota
// classification against the shared Redis counters selects the reserved or
// overflow objective for the request's tier, and the fairness header carries
// the tenant. The stamped headers reach the EPP on every phase call via
// ForwardedHeaders.
func (s *Step) passthrough(ctx context.Context, reqCtx *pipeline.RequestContext, tenant string) error {
	classification, release, err := s.quota.classify(ctx, tenant)
	if err != nil {
		log.FromContext(ctx).WithName(StepName).Error(err, "quota classification failed open", "tenant", tenant)
	}
	if release != nil {
		// Hold the reserved slot until the request finishes: the request
		// context is canceled when the handler returns or the client
		// disconnects, mirroring the redis-quota gate's release-on-completion
		// semantics.
		go func() {
			<-ctx.Done()
			release()
		}()
	}

	_, tier := s.cfg.route(reqCtx.Model, tenant)
	// Identity headers are step-owned: strip client-supplied values
	// unconditionally so priority cannot be self-assigned, even for tiers
	// without a configured objective mapping.
	reqCtx.OriginalHeaders.Del(s.cfg.ObjectiveHeader)
	reqCtx.OriginalHeaders.Del(s.cfg.FairnessHeader)
	if pair, ok := s.cfg.Objectives[tier]; ok {
		objective := pair.Reserved
		if classification == asyncClassificationOverflow {
			objective = pair.Overflow
		}
		if objective != "" {
			reqCtx.OriginalHeaders.Set(s.cfg.ObjectiveHeader, objective)
		}
	}
	reqCtx.OriginalHeaders.Set(s.cfg.FairnessHeader, tenant)

	if reqPayload, mirrored := s.mirrorRequest(ctx, reqCtx, asyncModePassthrough, tenant, 0, nil); mirrored {
		rec := newPassthroughResponseRecorder(reqCtx.ResponseWriter, maxMirrorPayloadBytes)
		reqCtx.ResponseWriter = rec
		reqID := reqCtx.RequestID
		model := reqCtx.Model
		entryKey := envelopeID(tenant, reqID)
		reqCtx.Defer(func() {
			if !rec.wroteHdr {
				return
			}
			if rec.overflowed {
				s.logger.V(logutil.DEFAULT).Info("skipping primary eval record: response exceeded buffer cap",
					"id", reqID, "max_bytes", rec.maxBytes)
				coordmetrics.IncMirrorResultsStored(coordmetrics.MirrorPoolPrimary, coordmetrics.MirrorStoreSkippedOversize)
				return
			}
			s.mirrors.enqueuePrimaryEval(entryKey, EvalRecord{
				RequestID:      reqID,
				Tenant:         tenant,
				Model:          model,
				TargetModel:    model,
				Mode:           string(asyncModePassthrough),
				Pool:           coordmetrics.MirrorPoolPrimary,
				RequestPayload: reqPayload,
				StatusCode:     rec.statusCode,
				Payload:        rec.body.String(),
				RecordedAt:     time.Now().Unix(),
			})
		})
	}
	return nil
}

// serveQueued enqueues onto the broker with a per-request result key. Mode
// enqueue responds 202 immediately. Mode wait holds the connection up to the
// wait cap, then falls back to the 202 response.
func (s *Step) serveQueued(ctx context.Context, reqCtx *pipeline.RequestContext, mode asyncMode, tenant string) error {
	w := reqCtx.ResponseWriter

	bounds := s.cfg.timeoutBounds(mode)
	timeoutSecs := bounds.DefaultSeconds
	if v := reqCtx.OriginalHeaders.Get(s.cfg.TimeoutHeader); v != "" {
		if parsed, err := strconv.ParseInt(v, 10, 64); err == nil && parsed > 0 {
			timeoutSecs = parsed
		}
	}
	if bounds.MaxSeconds > 0 && timeoutSecs > bounds.MaxSeconds {
		timeoutSecs = bounds.MaxSeconds
	}
	if timeoutSecs > maxTimeoutSeconds {
		timeoutSecs = maxTimeoutSeconds
	}
	timeout := time.Duration(timeoutSecs) * time.Second

	// A client-chosen id names a logical request, so a re-POST reattaches
	// to any live copy or stored result instead of enqueueing a duplicate.
	if reqCtx.OriginalHeaders.Get(reqcommon.RequestIDHeaderKey) != "" {
		if err := s.reattachRetry(ctx, reqCtx, mode, tenant, timeout); err != nil {
			return err
		}
	}

	queue, _ := s.cfg.route(reqCtx.Model, tenant)
	now := time.Now()

	metadata := map[string]string{s.cfg.Quota.Attribute: tenant}
	if tp := reqCtx.OriginalHeaders.Get("traceparent"); tp != "" {
		metadata["traceparent"] = tp
	}
	var fwd map[string]string
	for _, h := range s.cfg.ForwardHeaders {
		if v := reqCtx.OriginalHeaders.Get(h); v != "" {
			if fwd == nil {
				fwd = map[string]string{}
			}
			fwd[h] = v
		}
	}
	if s.mirrors != nil {
		if fwd == nil {
			fwd = map[string]string{}
		}
		fwd[reqcommon.RequestIDHeaderKey] = reqCtx.RequestID
	}

	// Body is the parsed request as earlier steps left it (render and decode
	// rewrite it), so it is re-marshalled here rather than taken from
	// OriginalBody; the producer stores the payload as raw JSON.
	payload, err := reqcommon.MarshalRequestBody(reqCtx.Body)
	if err != nil {
		log.FromContext(ctx).WithName(StepName).Error(err, "failed to encode request body", "id", reqCtx.RequestID)
		writeOpenAIError(w, http.StatusBadRequest, "invalid_request_error", api.ErrCodeInvalidRequest,
			"request body is not encodable as JSON")
		return responded(http.StatusBadRequest, pipeline.ErrBadRequest)
	}
	msg := &api.RedisRequest{
		RequestMessage: api.RequestMessage{
			ID:       envelopeID(tenant, reqCtx.RequestID),
			Created:  now.Unix(),
			Deadline: now.Add(timeout).Unix(),
			Payload:  payload,
			Model:    reqCtx.Model,
			Metadata: metadata,
			Headers:  fwd,
			Endpoint: reqCtx.OriginalPath,
		},
		RequestQueueName: queue,
		ResultQueueName:  resultKey(tenant, reqCtx.RequestID),
	}
	// A client gone before the submit has nothing queued under this
	// submission, and the cancel below could hit a live copy of a retried id.
	if err := ctx.Err(); err != nil {
		return fmt.Errorf("%s: enqueue: %w", StepName, err)
	}
	call := coordmetrics.StartUpstreamCall(coordmetrics.UpstreamAsyncBroker)
	err = s.sub.SubmitRequest(ctx, msg)
	call.Done(ctx)
	if err != nil {
		if ctx.Err() != nil {
			// go-redis retries the enqueue after a failed reply read, and the
			// wait before the retry returns the context error, so the submit
			// can have landed.
			s.cancelAbandoned(ctx, tenant, reqCtx.RequestID)
			return fmt.Errorf("%s: enqueue: %w", StepName, ctx.Err())
		}
		log.FromContext(ctx).WithName(StepName).Error(err, "failed to enqueue request", "id", reqCtx.RequestID)
		writeOpenAIError(w, http.StatusServiceUnavailable, "api_error", "ENQUEUE_FAILED",
			"failed to enqueue request")
		return responded(http.StatusServiceUnavailable, &pipeline.UpstreamError{Step: StepName, StatusCode: 0})
	}

	if mode == asyncModeEnqueue {
		if ctx.Err() != nil {
			// The client left before the 202, so it may not hold the id: a
			// gateway can mint one for a client that sent none.
			s.cancelAbandoned(ctx, tenant, reqCtx.RequestID)
			return fmt.Errorf("%s: enqueue: %w", StepName, ctx.Err())
		}
		_, _ = s.mirrorRequest(ctx, reqCtx, mode, tenant, timeout, payload)
		if ctx.Err() != nil {
			s.cancelAbandoned(ctx, tenant, reqCtx.RequestID)
			return fmt.Errorf("%s: enqueue: %w", StepName, ctx.Err())
		}
		writePending(w, reqCtx.RequestID)
		return pipeline.ErrPipelineDone
	}

	reqPayload, mirrored := s.mirrorRequest(ctx, reqCtx, mode, tenant, timeout, payload)
	return s.waitForResultWithMirror(ctx, reqCtx, tenant, timeout, true, mirrored, reqPayload)
}

// cancelAbandoned cancels, pre-dispatch and best effort, a request whose
// client disconnected. A later retry with the same id reattaches:
// reattachRetry revives a still-queued copy, and an already-dropped one
// leaves a cancelled tombstone that routes the retry to a fresh enqueue.
// CancelRequests skips an id with no active token, so it is safe when the
// submit did not land.
func (s *Step) cancelAbandoned(ctx context.Context, tenant, id string) {
	cancelCtx, cancelFn := context.WithTimeout(context.Background(), 5*time.Second)
	defer cancelFn()
	eid := envelopeID(tenant, id)
	if err := s.sub.CancelRequests(cancelCtx, []string{eid}); err != nil {
		log.FromContext(ctx).WithName(StepName).Error(err, "failed to cancel abandoned request", "id", id)
	}
	if s.mirrors != nil {
		s.mirrors.removePendingPrimary(cancelCtx, eid)
	}
}

// unCancelScript revives a cancelled request that is still queued. The
// marker is deleted only while it matches the active token, so a marker
// left by an older submission of the same id is not cleared by mistake.
var unCancelScript = redis.NewScript(`
local cancel = redis.call("GET", KEYS[1])
if cancel and cancel == redis.call("GET", KEYS[2]) then
  redis.call("DEL", KEYS[1])
  return 1
end
return 0
`)

// unCancelClusterScript deletes a cancellation marker only while it still holds
// the token matched against the active key. Operating on a single key avoids
// CROSSSLOT errors in Redis Cluster while preventing a race from deleting a
// newer submission's cancellation marker.
var unCancelClusterScript = redis.NewScript(`
if redis.call("GET", KEYS[1]) == ARGV[1] then
  return redis.call("DEL", KEYS[1])
end
return 0
`)

// reviveCancelled clears a cancellation marker matching the active token and
// reports whether a cancellation marker was removed. In cluster mode the two
// llm-d-async keys do not share a hash tag, so it reads them individually and
// compares-and-deletes the cancellation key to avoid CROSSSLOT errors without
// clobbering a newer submission's cancellation marker.
func (s *Step) reviveCancelled(ctx context.Context, eid string) (bool, error) {
	cancelKey := api.RequestCancellationKey(eid)
	activeKey := api.RequestActiveTokenKey(eid)
	if !isClusterClient(s.rdb) {
		n, err := unCancelScript.Run(ctx, s.rdb, []string{cancelKey, activeKey}).Int()
		return n == 1, err
	}
	cancelTok, err := s.rdb.Get(ctx, cancelKey).Result()
	if errors.Is(err, redis.Nil) {
		return false, nil
	}
	if err != nil {
		return false, err
	}
	if cancelTok == "" {
		return false, nil
	}
	activeTok, err := s.rdb.Get(ctx, activeKey).Result()
	if errors.Is(err, redis.Nil) {
		return false, nil
	}
	if err != nil {
		return false, err
	}
	if activeTok != cancelTok {
		return false, nil
	}
	n, err := unCancelClusterScript.Run(ctx, s.rdb, []string{cancelKey}, cancelTok).Int()
	return n == 1, err
}

// reattachRetry resolves a client-chosen id against the broker before
// enqueueing. A stored result or live copy answers without a new enqueue
// (a still-queued cancelled copy is revived via unCancelScript), while a
// cancelled tombstone is cleared so the retry runs fresh. The revive can
// lose its race with the AP dropping the copy, in which case the tombstone
// it writes ends the hold with 499 and the next retry lands on the fresh
// path. A wait that attached without reviving does not cancel on
// disconnect, since the request belongs to the client that submitted or
// revived it. Returns the error that ends the pipeline when the response was
// written here; nil sends the caller to the fresh enqueue, which is also the
// fallback on lookup errors.
func (s *Step) reattachRetry(ctx context.Context, reqCtx *pipeline.RequestContext, mode asyncMode, tenant string, timeout time.Duration) error {
	logger := log.FromContext(ctx).WithName(StepName)
	id := reqCtx.RequestID
	state, res, err := lookupResult(ctx, s.rdb, tenant, id)
	if err != nil {
		if ctx.Err() != nil {
			return fmt.Errorf("%s: reattach: %w", StepName, ctx.Err())
		}
		logger.Error(err, "retry state lookup failed, enqueueing fresh", "id", id)
		return nil
	}
	var revived bool
	switch state {
	case asyncStateUnknown:
		return nil
	case asyncStateReady:
		if res.StatusCode == 0 && res.ErrorCode == api.ErrCodeCancelled {
			if err := s.rdb.Del(ctx, resultKey(tenant, id)).Err(); err != nil {
				logger.Error(err, "failed to clear cancelled result before retry", "id", id)
			}
			return nil
		}
	case asyncStatePending:
		eid := envelopeID(tenant, id)
		var err error
		revived, err = s.reviveCancelled(ctx, eid)
		if err != nil {
			logger.Error(err, "failed to revive cancelled request on retry", "id", id)
		}
	}
	if mode == asyncModeEnqueue {
		writePending(reqCtx.ResponseWriter, id)
		return pipeline.ErrPipelineDone
	}
	return s.waitForResult(ctx, reqCtx, tenant, timeout, revived)
}

// expireDelivered bounds the mailbox after a wait delivery. A success keeps
// the wait grace, restarted by every delivery as on fetch. An error keeps at
// most waitGraceFloor from its first delivery, so a client retrying by id
// faster than the floor is still enqueued again once it has passed. EXPIRE
// with LT would cap the TTL in one command but needs Redis 7.0.
func (s *Step) expireDelivered(ctx context.Context, key string, pipelineResult error) error {
	if errors.Is(pipelineResult, pipeline.ErrPipelineDone) {
		return s.rdb.Expire(ctx, key, s.cfg.waitGrace()).Err()
	}
	ttl, err := s.rdb.PTTL(ctx, key).Result()
	if err == nil && ttl >= 0 && ttl <= waitGraceFloor {
		return nil
	}
	return errors.Join(err, s.rdb.Expire(ctx, key, waitGraceFloor).Err())
}

func (s *Step) waitForResult(ctx context.Context, reqCtx *pipeline.RequestContext, tenant string, timeout time.Duration, cancelOnDisconnect bool) error {
	return s.waitForResultWithMirror(ctx, reqCtx, tenant, timeout, cancelOnDisconnect, false, "")
}

func (s *Step) waitForResultWithMirror(
	ctx context.Context,
	reqCtx *pipeline.RequestContext,
	tenant string,
	timeout time.Duration,
	cancelOnDisconnect bool,
	mirrored bool,
	requestPayload string,
) error {
	logger := log.FromContext(ctx).WithName(StepName)
	w := reqCtx.ResponseWriter
	id := reqCtx.RequestID

	// The hold runs to the request deadline, or the configured wait cap if
	// that is shorter. holdIsDeadline selects the ending: 504 at the
	// deadline, 202 fallback at the cap.
	waitCap := timeout
	holdIsDeadline := true
	if capDur := s.cfg.waitCap(); capDur > 0 && capDur < waitCap {
		waitCap = capDur
		holdIsDeadline = false
	}
	waitCtx, cancel := context.WithTimeout(ctx, waitCap)
	defer cancel()

	// Multiplexed wake-up: subscribe before checking so a result landing
	// between check and park still notifies. Falls back to polling when the
	// waiter is unavailable, or per registration error.
	var wake <-chan struct{}
	pollEvery := waitPollInterval
	if s.waiter != nil {
		if ch, cleanup, err := s.waiter.register(waitCtx, resultKey(tenant, id)); err == nil {
			defer cleanup()
			wake = ch
			pollEvery = waitBackupPollInterval
		} else {
			logger.Error(err, "wake-up registration failed, polling instead")
		}
	}

	deliverPrimary := func(res *api.ResultMessage) error {
		pipelineResult, writeErr := writeResult(w, res)
		if mirrored {
			s.enqueuePrimaryEvalFromResult(id, tenant, reqCtx.Model, requestPayload, asyncModeWait, res)
		}
		if writeErr != nil {
			logger.Error(writeErr, "failed to deliver result, retaining mailbox", "id", id)
		} else {
			// Delivery confirmed: bound the mailbox (see expireDelivered)
			// instead of letting it sit out the full result TTL. Deleting
			// outright would take the result from other waiters attached
			// to the same id. On write failure the key stays, as the
			// client may still fetch by id.
			graceCtx, graceCancel := context.WithTimeout(context.Background(), 5*time.Second)
			defer graceCancel()
			if err := s.expireDelivered(graceCtx, resultKey(tenant, id), pipelineResult); err != nil {
				logger.Error(err, "failed to shrink result ttl after wait delivery", "id", id)
			}
		}
		return pipelineResult
	}

	ticker := time.NewTicker(pollEvery)
	defer ticker.Stop()
	lookupErrLogged := false
	for {
		state, res, err := lookupResult(waitCtx, s.rdb, tenant, id)
		if err != nil && !errors.Is(err, context.Canceled) && !errors.Is(err, context.DeadlineExceeded) && !lookupErrLogged {
			// Log the first failure only: the loop retries every tick, and a
			// Redis outage would otherwise repeat this for every held wait.
			lookupErrLogged = true
			logger.Error(err, "result lookup failed during wait, retrying until the deadline", "id", id)
		}
		if err == nil && state == asyncStateReady {
			return deliverPrimary(res)
		}
		select {
		case <-waitCtx.Done():
			if ctx.Err() != nil {
				if cancelOnDisconnect {
					s.cancelAbandoned(ctx, tenant, id)
				}
				return fmt.Errorf("%s: wait: %w", StepName, ctx.Err())
			}
			if holdIsDeadline {
				// Past the deadline the AP refuses the work at gate, pop,
				// and send, so no result can arrive: answer 504 after a
				// final mailbox check for a boundary arrival.
				finalCtx, finalCancel := context.WithTimeout(context.Background(), 5*time.Second)
				defer finalCancel()
				state, res, err := lookupResult(finalCtx, s.rdb, tenant, id)
				if err != nil {
					logger.Error(err, "final result lookup failed, answering 504", "id", id)
				}
				if err == nil && state == asyncStateReady {
					pipelineResult, writeErr := writeResult(w, res)
					if mirrored {
						s.enqueuePrimaryEvalFromResult(id, tenant, reqCtx.Model, requestPayload, asyncModeWait, res)
					}
					if writeErr != nil {
						logger.Error(writeErr, "failed to deliver result, retaining mailbox", "id", id)
					} else if err := s.expireDelivered(finalCtx, resultKey(tenant, id), pipelineResult); err != nil {
						logger.Error(err, "failed to shrink result ttl after wait delivery", "id", id)
					}
					return pipelineResult
				}
				writeOpenAIError(w, http.StatusGatewayTimeout, "timeout_error", api.ErrCodeDeadlineExceeded,
					"request deadline exceeded before a result was produced")
				return upstreamFailure(http.StatusGatewayTimeout)
			}
			// Cap reached: fall back to the enqueue response, the request
			// stays queued and fetchable.
			if mirrored && s.mirrors != nil {
				s.mirrors.trackPendingPrimary(ctx, envelopeID(tenant, id), tenant, reqCtx.Model, timeout, requestPayload)
			}
			writePending(w, id)
			return pipeline.ErrPipelineDone
		case <-wake:
		case <-ticker.C:
		}
	}
}
