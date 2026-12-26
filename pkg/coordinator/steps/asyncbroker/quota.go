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
	"fmt"
	"time"

	"github.com/go-logr/logr"
	"github.com/google/uuid"
	"github.com/redis/go-redis/v9"

	logutil "github.com/llm-d/llm-d-router/pkg/common/observability/logging"
)

// asyncClassification mirrors the redis-quota gate's reserved/overflow
// outcome.
type asyncClassification string

const (
	asyncClassificationReserved asyncClassification = "reserved"
	asyncClassificationOverflow asyncClassification = "overflow"
)

// asyncQuotaClassifier classifies passthrough requests against the same
// Redis counters and key scheme as the async processor's redis-quota gate
// (concurrency mode, classifying semantics: over-quota is labeled overflow,
// never blocked). Queued modes are classified by the AP's gates at dequeue,
// not here.
type asyncQuotaClassifier struct {
	rdb    redis.UniversalClient
	cfg    asyncQuotaConfig
	logger logr.Logger
}

// quotaCallTimeout bounds one script call, retries included. go-redis checks
// the context before it hands an attempt a connection, so no retry starts
// after this deadline.
const quotaCallTimeout = 30 * time.Second

// quotaRollbackTimeout bounds best-effort rollback cleanup after a failed acquire.
const quotaRollbackTimeout = 2 * time.Second

// quotaCallGuardTTL outlasts the retries of one script call. The last attempt
// starts within quotaCallTimeout of the first. The remaining 90s cover that
// attempt's connection handshake and write, unless the Redis URL raises
// read_timeout or write_timeout past them.
const quotaCallGuardTTL = 2 * time.Minute

// quotaCallGuardKey marks that the call holding token has changed the counter
// at key. go-redis retries a command whose reply was lost, so a counter script
// can run twice for one call; the guard keeps the retry from counting again.
// The format matches the redis-quota gate's guard key, so one Redis ACL key
// pattern covers both.
func quotaCallGuardKey(key, token string, cluster bool) string {
	if cluster && !hasClusterHashTag(key) {
		return fmt.Sprintf("quota-call:{%s}:%s", key, token)
	}
	return fmt.Sprintf("quota-call:%s:%s", key, token)
}

// quotaAcquireScript matches the redis-quota gate's atomic
// check-and-increment, including the call guard and the TTL refresh on every
// acquire so counters cannot expire while requests are in flight.
var quotaAcquireScript = redis.NewScript(`
local guard = redis.call("GET", KEYS[2])
if guard then
	return tonumber(guard)
end
local current = redis.call("GET", KEYS[1])
if current and tonumber(current) >= tonumber(ARGV[1]) then
	return 0
end
redis.call("INCR", KEYS[1])
redis.call("SET", KEYS[2], "1", "PX", ARGV[3])
redis.call("EXPIRE", KEYS[1], ARGV[2])
return 1
`)

//nolint:dupword // Each Lua "end" closes its own nested block.
var quotaRollbackScript = redis.NewScript(`
local guard = redis.call("GET", KEYS[2])
local remaining = redis.call("PTTL", KEYS[2])
-- Fence a delayed acquire with the same token, even if it has not run.
redis.call("SET", KEYS[2], "0", "PX", ARGV[2])
-- The guard can outlive the counter. Only roll back while the original
-- counter's TTL still guarantees it has not expired and been recreated.
if guard == "1" and remaining > 0 and tonumber(ARGV[2]) - remaining < tonumber(ARGV[1]) * 1000 then
	local current = redis.call("GET", KEYS[1])
	if current and tonumber(current) > 0 then
		redis.call("DECR", KEYS[1])
	end
end
return 0
`)

//nolint:dupword // Each Lua "end" closes its own nested block.
var quotaReleaseScript = redis.NewScript(`
if not redis.call("SET", KEYS[2], "1", "NX", "PX", ARGV[2]) then
	return 0
end
local current = redis.call("GET", KEYS[1])
if current and tonumber(current) > 0 then
	local remaining = redis.call("DECR", KEYS[1])
	if remaining > 0 then
		redis.call("EXPIRE", KEYS[1], ARGV[1])
	end
end
return 1
`)

// classify returns the tenant's classification and, for reserved
// acquisitions, a release func that must be called when the request
// completes (nil otherwise). Redis errors fail open: the request is
// classified reserved with no release, so a Redis outage never blocks live
// traffic (quota briefly unenforced).
func (q *asyncQuotaClassifier) classify(ctx context.Context, tenant string) (asyncClassification, func(), error) {
	limit, ok := q.cfg.Limits[tenant]
	if !ok || limit <= 0 {
		return asyncClassificationReserved, nil, nil
	}

	key := fmt.Sprintf("%s%s:%s", q.cfg.Prefix, q.cfg.Attribute, tenant)
	cluster := isClusterClient(q.rdb)
	keys := []string{key, quotaCallGuardKey(key, uuid.NewString(), cluster)}
	callCtx, cancel := context.WithTimeout(ctx, quotaCallTimeout)
	defer cancel()
	if err := callCtx.Err(); err != nil {
		return asyncClassificationReserved, nil, fmt.Errorf("quota check failed (failing open): %w", err)
	}
	res, err := quotaAcquireScript.Run(callCtx, q.rdb, keys, limit, q.cfg.WindowSeconds, quotaCallGuardTTL.Milliseconds()).Result()
	if err != nil {
		// Detach cancellation so rollback still runs when the acquire context is canceled.
		go q.rollbackAcquire(context.WithoutCancel(ctx), keys, tenant)
		return asyncClassificationReserved, nil, fmt.Errorf("quota check failed (failing open): %w", err)
	}
	if v, ok := res.(int64); !ok || v == 0 {
		return asyncClassificationOverflow, nil, nil
	}

	release := func() {
		// Background context: the release must run even if the request
		// context is already canceled. A failed release leaves the counter
		// elevated until its window TTL, skewing the tenant toward overflow,
		// so it must leave a trail.
		keys := []string{key, quotaCallGuardKey(key, uuid.NewString(), cluster)}
		callCtx, cancel := context.WithTimeout(context.Background(), quotaCallTimeout)
		defer cancel()
		if err := quotaReleaseScript.Run(callCtx, q.rdb, keys, q.cfg.WindowSeconds, quotaCallGuardTTL.Milliseconds()).Err(); err != nil {
			q.logger.Error(err, "quota release failed, counter stays elevated until the window ttl", "tenant", tenant)
		}
	}
	return asyncClassificationReserved, release, nil
}

// rollbackAcquire reuses the acquire guard to undo its grant at most once.
func (q *asyncQuotaClassifier) rollbackAcquire(ctx context.Context, keys []string, tenant string) {
	callCtx, cancel := context.WithTimeout(ctx, quotaRollbackTimeout)
	defer cancel()
	if err := quotaRollbackScript.Run(callCtx, q.rdb, keys, q.cfg.WindowSeconds, quotaCallGuardTTL.Milliseconds()).Err(); err != nil {
		q.logger.V(logutil.DEBUG).Info("quota rollback failed, counter may stay elevated until the window ttl", "tenant", tenant, "error", err)
	}
}
