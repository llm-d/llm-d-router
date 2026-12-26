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
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"math/rand/v2"
	"net/http"
	"strconv"
	"strings"
	"sync"
	"time"

	"github.com/go-logr/logr"
	"github.com/llm-d/llm-d-async/api"
	"github.com/llm-d/llm-d-async/producer"
	"github.com/redis/go-redis/v9"

	logutil "github.com/llm-d/llm-d-router/pkg/common/observability/logging"
	reqcommon "github.com/llm-d/llm-d-router/pkg/common/request"
	coordmetrics "github.com/llm-d/llm-d-router/pkg/coordinator/metrics"
	"github.com/llm-d/llm-d-router/pkg/coordinator/pipeline"
)

const (
	shadowClaimReclaimInterval = 50 * time.Millisecond
	evalStoreTimeout           = 5 * time.Second
	mirrorDrainTimeout         = 5 * time.Second
	mirrorSubmitQueueSize      = 1024
	mirrorSubmitWorkers        = 4
	evalWriteQueueSize         = 1024
	evalWriteWorkers           = 2
	evalWriteMaxAttempts       = 3
	primarySweepInterval       = 5 * time.Second
	primarySweepBatchSize      = 100
	primaryPendingGrace        = 10 * time.Second
	mirrorMetaGrace            = 10 * time.Minute
	maxMirrorPayloadBytes      = 1 << 20 // 1 MiB cap for buffered passthrough responses and temporary enqueue prompts
	mirrorMetaKeyPrefix        = "mirror:meta:"
	mirrorPrimaryReqKeyPrefix  = "mirror:primary:req:"
	mirrorPrimaryPendingKey    = "mirror:primary:pending"
)

// EvalRecord is the durable evaluation entry stored per tenant-scoped request
// ID in each model version's evaluation queue (eval:primary and eval:shadow*).
type EvalRecord struct {
	RequestID      string `json:"request_id"`
	Tenant         string `json:"tenant,omitempty"`
	Model          string `json:"model,omitempty"`
	TargetModel    string `json:"target_model,omitempty"`
	Mode           string `json:"mode"`
	Pool           string `json:"pool"`
	RequestPayload string `json:"request_payload,omitempty"`
	StatusCode     int    `json:"status_code,omitempty"`
	Payload        string `json:"payload"`
	ErrorCode      string `json:"error_code,omitempty"`
	ErrorMessage   string `json:"error_message,omitempty"`
	RecordedAt     int64  `json:"recorded_at"`
}

// mirroredReqMeta is stored in primary Redis under mirror:meta:<tenant>:<id>
// with a TTL so any coordinator replica claiming a shadow result or sweeping
// a pending primary enqueue result can recover model, mode, and enqueue time.
// Request payloads are omitted here to keep primary Redis memory bounded;
// primary passthrough/wait records carry the prompt in-process, while enqueue
// mode stores a size-capped temporary copy in mirror:primary:req:<tenant>:<id>
// that is deleted on completion, cancellation, or expiry.
type mirroredReqMeta struct {
	Tenant           string    `json:"tenant,omitempty"`
	Model            string    `json:"model,omitempty"`
	Mode             asyncMode `json:"mode,omitempty"`
	EnqueuedAtUnixMs int64     `json:"enqueued_at_ms,omitempty"`
}

func mirrorMetaKey(entryKey string) string {
	return mirrorMetaKeyPrefix + entryKey
}

func mirrorPrimaryReqKey(entryKey string) string {
	return mirrorPrimaryReqKeyPrefix + entryKey
}

// shadowBrokerProducer combines enqueue submission with durable result popping
// (ReceiveResult / AckResult) from llm-d-async's RedisSortedSetProducer.
type shadowBrokerProducer interface {
	asyncSubmitter
	ReceiveResult(ctx context.Context) (*producer.ResultDelivery, error)
	AckResult(ctx context.Context, delivery *producer.ResultDelivery) error
}

// mirrorTarget holds the runtime state for a single shadow mirror destination.
type mirrorTarget struct {
	cfg           asyncMirroringConfig
	evalTransport evalTransport
	primaryRDB    redis.UniversalClient
	rdb           redis.UniversalClient
	prod          shadowBrokerProducer
	logger        logr.Logger
}

func (t *mirrorTarget) shouldSample() bool {
	frac := t.cfg.trafficFraction()
	if frac >= 1.0 {
		return true
	}
	if frac <= 0.0 {
		return false
	}
	return rand.Float64() < frac //#nosec G404 -- traffic sampling, not security-sensitive
}

// collectShadowResults continuously claims completed shadow responses from
// this target's llm-d-async result queue via ReceiveResult, enriches them with
// shared Redis metadata (without deleting the metadata before ack so retries
// preserve model and mode), stores them via evalTransport, and acknowledges
// the delivery.
func (t *mirrorTarget) collectShadowResults(ctx context.Context) {
	backoff := 100 * time.Millisecond
	for {
		if ctx.Err() != nil {
			return
		}
		delivery, err := t.prod.ReceiveResult(ctx)
		if err != nil {
			if ctx.Err() != nil {
				return
			}
			if errors.Is(err, context.Canceled) || errors.Is(err, context.DeadlineExceeded) {
				continue
			}
			t.logger.Error(err, "failed to receive shadow result")
			select {
			case <-ctx.Done():
				return
			case <-time.After(backoff):
			}
			continue
		}
		if delivery == nil || delivery.Result == nil {
			continue
		}

		res := delivery.Result
		tenant, reqID := parseEnvelopeID(res.ID)
		entryKey := envelopeID(tenant, reqID)

		var meta mirroredReqMeta
		metaCtx, metaCancel := context.WithTimeout(context.Background(), evalStoreTimeout)
		if loaded, ok := loadMirrorMeta(metaCtx, t.primaryRDB, entryKey); ok {
			meta = loaded
			if tenant == "" {
				tenant = meta.Tenant
			}
		}
		metaCancel()

		rec := EvalRecord{
			RequestID:    reqID,
			Tenant:       tenant,
			Model:        meta.Model,
			TargetModel:  t.cfg.targetModel(meta.Model),
			Mode:         string(meta.Mode),
			Pool:         coordmetrics.MirrorPoolShadow,
			StatusCode:   res.StatusCode,
			Payload:      res.Payload,
			ErrorCode:    res.ErrorCode,
			ErrorMessage: res.ErrorMessage,
			RecordedAt:   time.Now().Unix(),
		}

		storeCtx, storeCancel := context.WithTimeout(context.Background(), evalStoreTimeout)
		storeErr := t.evalTransport.store(storeCtx, t.cfg.EvalQueue, entryKey, rec)
		storeCancel()
		if storeErr != nil {
			t.logger.Error(storeErr, "failed to store shadow evaluation record", "id", reqID)
			coordmetrics.IncMirrorResultsStored(coordmetrics.MirrorPoolShadow, coordmetrics.MirrorStoreError)
			// Leave unacknowledged so lease expiry requeues the result; Redis
			// metadata remains intact via TTL so retries keep full context.
			continue
		}

		if meta.EnqueuedAtUnixMs > 0 {
			coordmetrics.RecordMirrorShadowDuration(meta.Model, time.Since(time.UnixMilli(meta.EnqueuedAtUnixMs)))
		}
		if resStatusIsSuccess(res.StatusCode) {
			coordmetrics.IncMirrorResultsStored(coordmetrics.MirrorPoolShadow, coordmetrics.MirrorStoreSuccess)
		} else {
			coordmetrics.IncMirrorResultsStored(coordmetrics.MirrorPoolShadow, coordmetrics.MirrorStoreUpstreamError)
		}

		ackCtx, ackCancel := context.WithTimeout(context.Background(), evalStoreTimeout)
		if err := t.prod.AckResult(ackCtx, delivery); err != nil {
			t.logger.Error(err, "failed to acknowledge shadow result delivery", "id", reqID)
		}
		ackCancel()
	}
}

type mirrorSubmitJob struct {
	entryKey       string
	reqID          string
	tenant         string
	model          string
	mode           asyncMode
	endpoint       string
	payload        json.RawMessage
	baseHeaders    map[string]string
	metaMap        map[string]string
	primaryTimeout time.Duration
	metaWritten    bool
	targets        []*mirrorTarget
	enqueuedAt     time.Time
}

type evalWriteJob struct {
	entryKey     string
	reqID        string
	tenant       string
	claimPending bool
	rec          EvalRecord
	fetchResult  *api.ResultMessage
}

// mirrorManager coordinates asynchronous shadow submission, background shadow
// result collection across one or more mirror targets, batched sweeping of
// pending primary enqueue results, and asynchronous primary eval writes.
type mirrorManager struct {
	targets          []*mirrorTarget
	primaryRDB       redis.UniversalClient
	primaryEvalQueue string
	evalTransport    evalTransport
	logger           logr.Logger

	submitCh    chan mirrorSubmitJob
	evalWriteCh chan evalWriteJob

	stopOnce      sync.Once
	bgCancel      context.CancelFunc
	bgWG          sync.WaitGroup
	draining      chan struct{}
	workerCancel  context.CancelFunc
	workerWG      sync.WaitGroup
	drainTimeout  time.Duration
	sweepInterval time.Duration
	sweepMu       sync.Mutex
	sweepOffset   int64
}

func newMirrorManager(
	cfgs []asyncMirroringConfig,
	primaryEvalQueue string,
	evalTransport evalTransport,
	primaryRDB redis.UniversalClient,
	logger logr.Logger,
) (*mirrorManager, error) {
	targets := make([]*mirrorTarget, 0, len(cfgs))
	for i := range cfgs {
		cfg := cfgs[i]
		shadowRdb, _, err := newRedisUniversalClient(cfg.RedisURL, cfg.RedisMode, cfg.RedisAddrs, cfg.RedisMasterName, true)
		if err != nil {
			for _, created := range targets {
				_ = created.rdb.Close()
			}
			return nil, fmt.Errorf("invalid mirroring_config[%d].redis_url: %w", i, err)
		}

		prod, err := producer.NewRedisSortedSetProducer(
			producer.RedisSortedSetConfig{
				RequestQueueName: cfg.DefaultQueue,
				ResultQueueName:  cfg.ResultQueue,
			},
			producer.WithRedisClient(shadowRdb),
			producer.WithResultClaimReclaimInterval(shadowClaimReclaimInterval),
		)
		if err != nil {
			_ = shadowRdb.Close()
			for _, created := range targets {
				_ = created.rdb.Close()
			}
			return nil, fmt.Errorf("failed to create shadow producer[%d]: %w", i, err)
		}
		targets = append(targets, &mirrorTarget{
			cfg:           cfg,
			evalTransport: evalTransport,
			primaryRDB:    primaryRDB,
			rdb:           shadowRdb,
			prod:          prod,
			logger:        logger.WithName("mirror").WithValues("mirror", i, "eval_queue", cfg.EvalQueue),
		})
	}

	bgCtx, bgCancel := context.WithCancel(context.Background())
	workerCtx, workerCancel := context.WithCancel(context.Background())
	m := &mirrorManager{
		targets:          targets,
		primaryRDB:       primaryRDB,
		primaryEvalQueue: primaryEvalQueue,
		evalTransport:    evalTransport,
		logger:           logger.WithName("mirror"),
		submitCh:         make(chan mirrorSubmitJob, mirrorSubmitQueueSize),
		evalWriteCh:      make(chan evalWriteJob, evalWriteQueueSize),
		bgCancel:         bgCancel,
		draining:         make(chan struct{}),
		workerCancel:     workerCancel,
		drainTimeout:     mirrorDrainTimeout,
		sweepInterval:    primarySweepInterval,
	}

	for _, t := range targets {
		target := t
		m.bgWG.Add(1)
		go func() {
			defer m.bgWG.Done()
			target.collectShadowResults(bgCtx)
		}()
	}
	m.bgWG.Add(1)
	go func() {
		defer m.bgWG.Done()
		m.sweepPrimaryPending(bgCtx)
	}()
	for range mirrorSubmitWorkers {
		m.workerWG.Add(1)
		go func() {
			defer m.workerWG.Done()
			m.runSubmitWorker(workerCtx)
		}()
	}
	for range evalWriteWorkers {
		m.workerWG.Add(1)
		go func() {
			defer m.workerWG.Done()
			m.runEvalWriteWorker(workerCtx)
		}()
	}

	return m, nil
}

func (m *mirrorManager) close() error {
	var errs []error
	m.stopOnce.Do(func() {
		// 1. Stop shadow collectors and the pending sweeper so no further
		// background jobs are enqueued onto evalWriteCh.
		m.bgCancel()
		m.bgWG.Wait()

		// 2. Signal submit and eval-write workers to drain queued items,
		// bounded by m.drainTimeout before cancelling in-flight worker ops.
		close(m.draining)
		drained := make(chan struct{})
		go func() {
			m.workerWG.Wait()
			close(drained)
		}()
		timer := time.NewTimer(m.drainTimeout)
		defer timer.Stop()
		select {
		case <-drained:
		case <-timer.C:
			m.logger.Info("mirror worker drain timed out, cancelling remaining background writes", "timeout", m.drainTimeout)
			m.workerCancel()
			<-drained
		}
		m.workerCancel()

		for _, t := range m.targets {
			if err := t.rdb.Close(); err != nil {
				errs = append(errs, err)
			}
		}
	})
	return errors.Join(errs...)
}

func (m *mirrorManager) runSubmitWorker(ctx context.Context) {
	for {
		select {
		case job := <-m.submitCh:
			m.executeSubmitJob(ctx, job)
		case <-m.draining:
			for {
				if ctx.Err() != nil {
					return
				}
				select {
				case job := <-m.submitCh:
					m.executeSubmitJob(ctx, job)
				default:
					return
				}
			}
		case <-ctx.Done():
			return
		}
	}
}

func (m *mirrorManager) maxMetaDeadline(primaryTimeout time.Duration, targets []*mirrorTarget) time.Duration {
	maxDeadline := primaryTimeout
	for _, t := range targets {
		if d := t.cfg.copyDeadline(); d > maxDeadline {
			maxDeadline = d
		}
	}
	if maxDeadline <= 0 {
		maxDeadline = defaultShadowTimeoutSecs * time.Second
	}
	return maxDeadline
}

func (m *mirrorManager) executeSubmitJob(ctx context.Context, job mirrorSubmitJob) {
	defer func() {
		for range job.targets {
			coordmetrics.DecMirrorInflight()
		}
	}()

	if !job.metaWritten {
		maxDeadline := m.maxMetaDeadline(job.primaryTimeout, job.targets)
		// Persist shared request metadata in primary Redis before submitting to
		// shadow brokers so any coordinator replica claiming a shadow result
		// recovers model, mode, and enqueue timestamp.
		meta := mirroredReqMeta{
			Tenant:           job.tenant,
			Model:            job.model,
			Mode:             job.mode,
			EnqueuedAtUnixMs: job.enqueuedAt.UnixMilli(),
		}
		if rawMeta, err := json.Marshal(meta); err == nil {
			metaCtx, cancel := context.WithTimeout(ctx, evalStoreTimeout)
			if err := m.primaryRDB.Set(metaCtx, mirrorMetaKey(job.entryKey), rawMeta, maxDeadline+mirrorMetaGrace).Err(); err != nil && ctx.Err() == nil {
				m.logger.Error(err, "failed to store mirror request metadata", "id", job.reqID)
			}
			cancel()
		}
	}

	for _, t := range job.targets {
		queue, _ := t.cfg.route(job.model, job.tenant)
		headers := make(map[string]string, len(job.baseHeaders)+len(t.cfg.Headers))
		for k, v := range job.baseHeaders {
			headers[k] = v
		}
		for k, v := range t.cfg.Headers {
			headers[k] = v
		}
		deadline := t.cfg.copyDeadline()
		msg := &api.RedisRequest{
			RequestMessage: api.RequestMessage{
				ID:       job.entryKey,
				Created:  job.enqueuedAt.Unix(),
				Deadline: job.enqueuedAt.Add(deadline).Unix(),
				Payload:  job.payload,
				Model:    job.model,
				Metadata: job.metaMap,
				Headers:  headers,
				Endpoint: job.endpoint,
			},
			RequestQueueName: queue,
			ResultQueueName:  t.cfg.ResultQueue,
		}
		submitCtx, cancel := context.WithTimeout(ctx, evalStoreTimeout)
		err := t.prod.SubmitRequest(submitCtx, msg)
		cancel()
		if err != nil {
			if ctx.Err() == nil {
				t.logger.Error(err, "failed to enqueue mirrored shadow request", "id", job.reqID)
			}
			coordmetrics.IncMirrorRequests(job.model, string(job.mode), coordmetrics.MirrorStatusEnqueueError)
			continue
		}
		coordmetrics.IncMirrorRequests(job.model, string(job.mode), coordmetrics.MirrorStatusMirrored)
	}
}

func (m *mirrorManager) runEvalWriteWorker(ctx context.Context) {
	for {
		select {
		case job := <-m.evalWriteCh:
			m.executeEvalWriteJob(ctx, job)
		case <-m.draining:
			for {
				if ctx.Err() != nil {
					return
				}
				select {
				case job := <-m.evalWriteCh:
					m.executeEvalWriteJob(ctx, job)
				default:
					return
				}
			}
		case <-ctx.Done():
			return
		}
	}
}

func (m *mirrorManager) executeEvalWriteJob(ctx context.Context, job evalWriteJob) {
	rec := job.rec
	if job.claimPending {
		// Atomic claim against mirror:primary:pending guarantees exactly-once
		// recording between handleFetch and sweepPrimaryPending.
		claimCtx, cancel := context.WithTimeout(ctx, evalStoreTimeout)
		removed, err := m.primaryRDB.ZRem(claimCtx, mirrorPrimaryPendingKey, job.entryKey).Result()
		cancel()
		if err != nil || removed == 0 {
			return
		}
		metaCtx, metaCancel := context.WithTimeout(ctx, evalStoreTimeout)
		meta, reqPayload := loadPrimaryPendingContext(metaCtx, m.primaryRDB, job.entryKey)
		metaCancel()
		if job.fetchResult == nil {
			return
		}
		rec = EvalRecord{
			RequestID:      job.reqID,
			Tenant:         job.tenant,
			Model:          meta.Model,
			TargetModel:    meta.Model,
			Mode:           string(meta.Mode),
			Pool:           coordmetrics.MirrorPoolPrimary,
			RequestPayload: reqPayload,
			StatusCode:     job.fetchResult.StatusCode,
			Payload:        job.fetchResult.Payload,
			ErrorCode:      job.fetchResult.ErrorCode,
			ErrorMessage:   job.fetchResult.ErrorMessage,
			RecordedAt:     time.Now().Unix(),
		}
	}

	var storeErr error
	backoffs := []time.Duration{0, 100 * time.Millisecond, 300 * time.Millisecond}
	for attempt := range evalWriteMaxAttempts {
		if d := backoffs[attempt]; d > 0 {
			select {
			case <-ctx.Done():
				return
			case <-time.After(d):
			}
		}
		storeCtx, cancel := context.WithTimeout(ctx, evalStoreTimeout)
		storeErr = m.evalTransport.store(storeCtx, m.primaryEvalQueue, job.entryKey, rec)
		cancel()
		if storeErr == nil {
			if resStatusIsSuccess(rec.StatusCode) {
				coordmetrics.IncMirrorResultsStored(coordmetrics.MirrorPoolPrimary, coordmetrics.MirrorStoreSuccess)
			} else {
				coordmetrics.IncMirrorResultsStored(coordmetrics.MirrorPoolPrimary, coordmetrics.MirrorStoreUpstreamError)
			}
			return
		}
		if ctx.Err() != nil {
			return
		}
	}
	m.logger.Error(storeErr, "failed to store primary evaluation record", "id", rec.RequestID)
	coordmetrics.IncMirrorResultsStored(coordmetrics.MirrorPoolPrimary, coordmetrics.MirrorStoreError)
}

func (m *mirrorManager) enqueuePrimaryEval(entryKey string, rec EvalRecord) {
	select {
	case m.evalWriteCh <- evalWriteJob{entryKey: entryKey, rec: rec}:
	default:
		m.logger.Error(errors.New("eval write queue full"), "dropped primary evaluation record", "id", rec.RequestID)
		coordmetrics.IncMirrorResultsStored(coordmetrics.MirrorPoolPrimary, coordmetrics.MirrorStoreError)
	}
}

func (m *mirrorManager) enqueuePrimaryFetchClaim(tenant, reqID string, res *api.ResultMessage) {
	if res == nil {
		return
	}
	entryKey := envelopeID(tenant, reqID)
	select {
	case m.evalWriteCh <- evalWriteJob{
		entryKey:     entryKey,
		reqID:        reqID,
		tenant:       tenant,
		claimPending: true,
		fetchResult:  res,
	}:
	default:
		// If the queue is saturated, sweepPrimaryPending will still pick up
		// the entry while the mailbox remains within fetch_grace_seconds.
	}
}

// trackPendingPrimary synchronously registers an existing mirrored request
// (a wait-mode request that hit wait_cap_seconds and fell back to 202) in the
// shared Redis pending set and stores a bounded temporary prompt copy before
// the 202 response is written to the client.
func (m *mirrorManager) trackPendingPrimary(ctx context.Context, entryKey, tenant, model string, timeout time.Duration, requestPayload string) {
	ttl := timeout + primaryPendingGrace
	deadlineUnix := time.Now().Add(ttl).Unix()
	pCtx, cancel := context.WithTimeout(ctx, evalStoreTimeout)
	defer cancel()
	pipe := m.primaryRDB.Pipeline()
	pipe.ZAdd(pCtx, mirrorPrimaryPendingKey, redis.Z{
		Score:  float64(deadlineUnix),
		Member: entryKey,
	})
	if len(requestPayload) > 0 && len(requestPayload) <= maxMirrorPayloadBytes {
		pipe.Set(pCtx, mirrorPrimaryReqKey(entryKey), requestPayload, ttl)
	} else if len(requestPayload) > maxMirrorPayloadBytes {
		m.logger.V(logutil.DEFAULT).Info("skipping primary enqueue prompt storage: payload exceeded cap",
			"entry_key", entryKey, "bytes", len(requestPayload), "max_bytes", maxMirrorPayloadBytes)
	}
	if rawMeta, err := json.Marshal(mirroredReqMeta{
		Tenant:           tenant,
		Model:            model,
		Mode:             asyncModeWait,
		EnqueuedAtUnixMs: time.Now().UnixMilli(),
	}); err == nil {
		maxDeadline := m.maxMetaDeadline(timeout, m.targets)
		pipe.SetNX(pCtx, mirrorMetaKey(entryKey), rawMeta, maxDeadline+mirrorMetaGrace)
	}
	if _, err := pipe.Exec(pCtx); err != nil && ctx.Err() == nil {
		m.logger.Error(err, "failed to track pending primary request", "entry_key", entryKey)
	}
}

// removePendingPrimary removes a cancelled or deleted request from
// mirror:primary:pending and deletes any temporary enqueue prompt key.
func (m *mirrorManager) removePendingPrimary(ctx context.Context, entryKey string) {
	remCtx, cancel := context.WithTimeout(ctx, evalStoreTimeout)
	defer cancel()
	pipe := m.primaryRDB.Pipeline()
	pipe.ZRem(remCtx, mirrorPrimaryPendingKey, entryKey)
	pipe.Del(remCtx, mirrorPrimaryReqKey(entryKey))
	if _, err := pipe.Exec(remCtx); err != nil && ctx.Err() == nil {
		m.logger.Error(err, "failed to remove cancelled request from primary pending set", "entry_key", entryKey)
	}
}

func jitteredSweepDelay(base time.Duration) time.Duration {
	if base <= 0 {
		base = primarySweepInterval
	}
	jitter := base / 5
	if jitter <= 0 {
		return base
	}
	return base - jitter + time.Duration(rand.Int64N(int64(2*jitter))) //#nosec G404 -- sweep jitter, not security-sensitive
}

// sweepPrimaryPending runs a single batched sweeper per coordinator replica to
// detect completed mirrored enqueue-mode primary results in Redis without
// spawning a goroutine per request. Each tick sweeps one bounded batch using a
// rolling cursor with randomized jitter so replicas do not synchronize on Redis
// and deep queues cannot starve.
func (m *mirrorManager) sweepPrimaryPending(ctx context.Context) {
	timer := time.NewTimer(jitteredSweepDelay(m.sweepInterval))
	defer timer.Stop()
	for {
		select {
		case <-ctx.Done():
			return
		case <-timer.C:
			m.sweepPrimaryPendingOnce(ctx)
			timer.Reset(jitteredSweepDelay(m.sweepInterval))
		}
	}
}

func (m *mirrorManager) sweepPrimaryPendingOnce(ctx context.Context) {
	m.sweepMu.Lock()
	defer m.sweepMu.Unlock()

	sweepCtx, cancel := context.WithTimeout(ctx, evalStoreTimeout)
	defer cancel()

	now := time.Now().Unix()
	if expired, err := m.primaryRDB.ZRangeArgs(sweepCtx, redis.ZRangeArgs{
		Key:     mirrorPrimaryPendingKey,
		Start:   "-inf",
		Stop:    strconv.FormatInt(now, 10),
		ByScore: true,
		Count:   primarySweepBatchSize,
	}).Result(); err == nil && len(expired) > 0 {
		members := make([]any, len(expired))
		for i, eid := range expired {
			members[i] = eid
		}
		pipe := m.primaryRDB.Pipeline()
		remCmd := pipe.ZRem(sweepCtx, mirrorPrimaryPendingKey, members...)
		// Delete each prompt key individually so Redis Cluster pipelines route
		// each DEL to its owning shard without CROSSSLOT errors.
		for _, eid := range expired {
			pipe.Del(sweepCtx, mirrorPrimaryReqKey(eid))
		}
		_, _ = pipe.Exec(sweepCtx)
		if removed, err := remCmd.Result(); err == nil && removed > 0 {
			m.sweepOffset = max(0, m.sweepOffset-removed)
		}
	}

	if sweepCtx.Err() != nil || len(m.evalWriteCh) >= cap(m.evalWriteCh) {
		return
	}
	entries, err := m.primaryRDB.ZRange(sweepCtx, mirrorPrimaryPendingKey, m.sweepOffset, m.sweepOffset+primarySweepBatchSize-1).Result()
	if err != nil {
		return
	}
	if len(entries) == 0 {
		if m.sweepOffset == 0 {
			return
		}
		m.sweepOffset = 0
		entries, err = m.primaryRDB.ZRange(sweepCtx, mirrorPrimaryPendingKey, 0, primarySweepBatchSize-1).Result()
		if err != nil || len(entries) == 0 {
			return
		}
	}

	pipe := m.primaryRDB.Pipeline()
	cmds := make([]*redis.StringCmd, len(entries))
	for i, eid := range entries {
		cmds[i] = pipe.LIndex(sweepCtx, resultKeyPrefix+eid, 0)
	}
	_, _ = pipe.Exec(sweepCtx)

	var claimed int64
	for i, eid := range entries {
		if len(m.evalWriteCh) >= cap(m.evalWriteCh) {
			// Leave remaining entries in mirror:primary:pending (and keep their
			// mirror:primary:req:* keys intact) for a later tick or healthy replica.
			m.sweepOffset += int64(i) - claimed
			return
		}
		raw, err := cmds[i].Result()
		if err != nil || raw == "" {
			continue
		}
		var res api.ResultMessage
		if err := json.Unmarshal([]byte(raw), &res); err != nil {
			continue
		}
		// Atomically claim the pending entry so only one replica (or
		// handleFetch) records it, preventing duplicate metric counts.
		removed, err := m.primaryRDB.ZRem(sweepCtx, mirrorPrimaryPendingKey, eid).Result()
		if err != nil || removed == 0 {
			continue
		}
		claimed++
		tenant, reqID := parseEnvelopeID(eid)
		meta, reqPayload := loadPrimaryPendingContext(sweepCtx, m.primaryRDB, eid)
		if tenant == "" {
			tenant = meta.Tenant
		}
		rec := EvalRecord{
			RequestID:      reqID,
			Tenant:         tenant,
			Model:          meta.Model,
			TargetModel:    meta.Model,
			Mode:           string(meta.Mode),
			Pool:           coordmetrics.MirrorPoolPrimary,
			RequestPayload: reqPayload,
			StatusCode:     res.StatusCode,
			Payload:        res.Payload,
			ErrorCode:      res.ErrorCode,
			ErrorMessage:   res.ErrorMessage,
			RecordedAt:     time.Now().Unix(),
		}
		m.enqueuePrimaryEval(eid, rec)
	}

	if len(entries) < primarySweepBatchSize {
		m.sweepOffset = 0
	} else {
		m.sweepOffset += int64(len(entries)) - claimed
	}
}

// loadPrimaryPendingContext loads mirror metadata and atomically reads and
// deletes the temporary primary enqueue prompt key in a single pipeline.
func loadPrimaryPendingContext(ctx context.Context, rdb redis.UniversalClient, entryKey string) (mirroredReqMeta, string) {
	pipe := rdb.Pipeline()
	metaCmd := pipe.Get(ctx, mirrorMetaKey(entryKey))
	reqCmd := pipe.Get(ctx, mirrorPrimaryReqKey(entryKey))
	pipe.Del(ctx, mirrorPrimaryReqKey(entryKey))
	_, _ = pipe.Exec(ctx)

	var meta mirroredReqMeta
	if raw, err := metaCmd.Result(); err == nil && raw != "" {
		_ = json.Unmarshal([]byte(raw), &meta)
	}
	reqPayload, _ := reqCmd.Result()
	return meta, reqPayload
}

func loadMirrorMeta(ctx context.Context, rdb redis.UniversalClient, entryKey string) (mirroredReqMeta, bool) {
	raw, err := rdb.Get(ctx, mirrorMetaKey(entryKey)).Result()
	if err != nil || raw == "" {
		return mirroredReqMeta{}, false
	}
	var meta mirroredReqMeta
	if err := json.Unmarshal([]byte(raw), &meta); err != nil {
		return mirroredReqMeta{}, false
	}
	return meta, true
}

func parseEnvelopeID(eid string) (tenant, reqID string) {
	if t, id, ok := strings.Cut(eid, ":"); ok {
		return t, id
	}
	return "", eid
}

func cloneRawPayload(reqCtx *pipeline.RequestContext) (json.RawMessage, error) {
	if len(reqCtx.OriginalBody) > 0 {
		return json.RawMessage(bytes.Clone(reqCtx.OriginalBody)), nil
	}
	raw, err := json.Marshal(reqCtx.Body)
	if err != nil {
		return nil, err
	}
	return json.RawMessage(raw), nil
}

// mirrorRequest samples configured shadow targets and enqueues an asynchronous
// submit job without blocking on shadow Redis. When preEncodedPayload is
// provided, it is reused directly instead of cloning reqCtx.OriginalBody. For
// enqueue mode, primary pending state is registered in primary Redis before
// returning so fetch/delete/cancel cannot race ZRem ahead of ZAdd, and
// string(payload) allocation is skipped.
func (s *Step) mirrorRequest(
	ctx context.Context,
	reqCtx *pipeline.RequestContext,
	mode asyncMode,
	tenant string,
	timeout time.Duration,
	preEncodedPayload []byte,
) (string, bool) {
	if s.mirrors == nil {
		return "", false
	}
	if mode == asyncModePassthrough && reqCtx.Stream {
		for _, t := range s.mirrors.targets {
			if t.cfg.matchesModel(reqCtx.Model) {
				coordmetrics.IncMirrorRequests(reqCtx.Model, string(mode), coordmetrics.MirrorStatusSkippedStreaming)
			}
		}
		return "", false
	}

	sampled := make([]*mirrorTarget, 0, len(s.mirrors.targets))
	for _, t := range s.mirrors.targets {
		if !t.cfg.matchesModel(reqCtx.Model) {
			continue
		}
		if t.shouldSample() {
			sampled = append(sampled, t)
		} else {
			coordmetrics.IncMirrorRequests(reqCtx.Model, string(mode), coordmetrics.MirrorStatusSkippedSampling)
		}
	}
	if len(sampled) == 0 {
		return "", false
	}

	var payload json.RawMessage
	if len(preEncodedPayload) > 0 {
		payload = json.RawMessage(preEncodedPayload)
	} else {
		var err error
		payload, err = cloneRawPayload(reqCtx)
		if err != nil {
			s.mirrors.logger.Error(err, "failed to encode shadow payload", "id", reqCtx.RequestID)
			for range sampled {
				coordmetrics.IncMirrorRequests(reqCtx.Model, string(mode), coordmetrics.MirrorStatusEnqueueError)
			}
			return "", false
		}
	}

	now := time.Now()
	metaMap := map[string]string{s.cfg.Quota.Attribute: tenant}
	if tp := reqCtx.OriginalHeaders.Get("traceparent"); tp != "" {
		metaMap["traceparent"] = tp
	}

	baseHeaders := make(map[string]string, len(s.cfg.ForwardHeaders)+1)
	for _, h := range s.cfg.ForwardHeaders {
		if v := reqCtx.OriginalHeaders.Get(h); v != "" {
			baseHeaders[h] = v
		}
	}
	// Preserve the same x-request-id across primary and shadow InferencePools.
	baseHeaders[reqcommon.RequestIDHeaderKey] = reqCtx.RequestID

	entryKey := envelopeID(tenant, reqCtx.RequestID)
	metaWritten := false
	if mode == asyncModeEnqueue {
		if len(s.mirrors.submitCh) >= cap(s.mirrors.submitCh) {
			for range sampled {
				coordmetrics.IncMirrorRequests(reqCtx.Model, string(mode), coordmetrics.MirrorStatusEnqueueError)
			}
			s.mirrors.logger.Error(errors.New("mirror submit queue full"), "dropped mirrored shadow request", "id", reqCtx.RequestID)
			return "", false
		}
		maxDeadline := s.mirrors.maxMetaDeadline(timeout, sampled)
		pendingTTL := timeout + primaryPendingGrace
		meta := mirroredReqMeta{
			Tenant:           tenant,
			Model:            reqCtx.Model,
			Mode:             mode,
			EnqueuedAtUnixMs: now.UnixMilli(),
		}
		metaCtx, cancel := context.WithTimeout(ctx, evalStoreTimeout)
		pipe := s.mirrors.primaryRDB.Pipeline()
		if rawMeta, err := json.Marshal(meta); err == nil {
			pipe.Set(metaCtx, mirrorMetaKey(entryKey), rawMeta, maxDeadline+mirrorMetaGrace)
		}
		pipe.ZAdd(metaCtx, mirrorPrimaryPendingKey, redis.Z{
			Score:  float64(now.Add(pendingTTL).Unix()),
			Member: entryKey,
		})
		if len(payload) <= maxMirrorPayloadBytes {
			pipe.Set(metaCtx, mirrorPrimaryReqKey(entryKey), []byte(payload), pendingTTL)
		} else {
			s.mirrors.logger.V(logutil.DEFAULT).Info("skipping primary enqueue prompt storage: payload exceeded cap",
				"id", reqCtx.RequestID, "bytes", len(payload), "max_bytes", maxMirrorPayloadBytes)
		}
		_, err := pipe.Exec(metaCtx)
		cancel()
		if err != nil {
			if ctx.Err() != nil {
				return "", false
			}
			s.mirrors.logger.Error(err, "failed to register pending primary mirror state", "id", reqCtx.RequestID)
		} else {
			metaWritten = true
		}
	}

	job := mirrorSubmitJob{
		entryKey:       entryKey,
		reqID:          reqCtx.RequestID,
		tenant:         tenant,
		model:          reqCtx.Model,
		mode:           mode,
		endpoint:       reqCtx.OriginalPath,
		payload:        payload,
		baseHeaders:    baseHeaders,
		metaMap:        metaMap,
		primaryTimeout: timeout,
		metaWritten:    metaWritten,
		targets:        sampled,
		enqueuedAt:     now,
	}

	for range sampled {
		coordmetrics.IncMirrorInflight()
	}
	select {
	case s.mirrors.submitCh <- job:
		if mode == asyncModeEnqueue {
			return "", true
		}
		if len(payload) > maxMirrorPayloadBytes {
			s.mirrors.logger.V(logutil.DEFAULT).Info("skipping primary prompt storage: payload exceeded cap",
				"id", reqCtx.RequestID, "bytes", len(payload), "max_bytes", maxMirrorPayloadBytes)
			return "", true
		}
		return string(payload), true
	default:
		if metaWritten {
			s.mirrors.removePendingPrimary(ctx, entryKey)
		}
		for range sampled {
			coordmetrics.DecMirrorInflight()
			coordmetrics.IncMirrorRequests(reqCtx.Model, string(mode), coordmetrics.MirrorStatusEnqueueError)
		}
		s.mirrors.logger.Error(errors.New("mirror submit queue full"), "dropped mirrored shadow request", "id", reqCtx.RequestID)
		return "", false
	}
}

func (s *Step) enqueuePrimaryEvalFromResult(reqID, tenant, model, requestPayload string, mode asyncMode, res *api.ResultMessage) {
	if s.mirrors == nil || res == nil {
		return
	}
	rec := EvalRecord{
		RequestID:      reqID,
		Tenant:         tenant,
		Model:          model,
		TargetModel:    model,
		Mode:           string(mode),
		Pool:           coordmetrics.MirrorPoolPrimary,
		RequestPayload: requestPayload,
		StatusCode:     res.StatusCode,
		Payload:        res.Payload,
		ErrorCode:      res.ErrorCode,
		ErrorMessage:   res.ErrorMessage,
		RecordedAt:     time.Now().Unix(),
	}
	s.mirrors.enqueuePrimaryEval(envelopeID(tenant, reqID), rec)
}

func resStatusIsSuccess(code int) bool {
	return code >= 200 && code < 400
}

// passthroughResponseRecorder wraps an http.ResponseWriter to capture the
// non-streaming primary response body (up to maxBytes) and status code for
// durable evaluation storage while forwarding all writes transparently to the
// client. Once maxBytes is exceeded, buffered bytes are released and eval
// recording is skipped while the live response continues uninterrupted.
type passthroughResponseRecorder struct {
	http.ResponseWriter
	statusCode int
	wroteHdr   bool
	maxBytes   int
	overflowed bool
	body       bytes.Buffer
}

func newPassthroughResponseRecorder(w http.ResponseWriter, maxBytes int) *passthroughResponseRecorder {
	return &passthroughResponseRecorder{ResponseWriter: w, statusCode: http.StatusOK, maxBytes: maxBytes}
}

func (r *passthroughResponseRecorder) WriteHeader(code int) {
	if !r.wroteHdr {
		r.statusCode = code
		r.wroteHdr = true
	}
	r.ResponseWriter.WriteHeader(code)
}

func (r *passthroughResponseRecorder) Write(p []byte) (int, error) {
	if !r.wroteHdr {
		r.wroteHdr = true
	}
	if !r.overflowed {
		if r.maxBytes > 0 && r.body.Len()+len(p) > r.maxBytes {
			r.overflowed = true
			r.body = bytes.Buffer{}
		} else {
			r.body.Write(p)
		}
	}
	return r.ResponseWriter.Write(p)
}

func (r *passthroughResponseRecorder) Flush() {
	if f, ok := r.ResponseWriter.(http.Flusher); ok {
		f.Flush()
	}
}

func (r *passthroughResponseRecorder) Unwrap() http.ResponseWriter {
	return r.ResponseWriter
}
