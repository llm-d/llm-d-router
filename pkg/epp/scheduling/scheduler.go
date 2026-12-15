/*
Copyright 2025 The Kubernetes Authors.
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

// Package scheduling implements request scheduling algorithms.
package scheduling

import (
	"context"
	"errors"
	"fmt"
	"maps"
	"slices"
	"sync"
	"time"

	"github.com/go-logr/logr"
	"go.opentelemetry.io/otel/trace"
	"sigs.k8s.io/controller-runtime/pkg/log"

	errcommon "github.com/llm-d/llm-d-router/pkg/common/error"
	logutil "github.com/llm-d/llm-d-router/pkg/common/observability/logging"
	"github.com/llm-d/llm-d-router/pkg/common/observability/semconv"
	"github.com/llm-d/llm-d-router/pkg/common/observability/tracing"
	"github.com/llm-d/llm-d-router/pkg/epp/datalayer"
	fwksched "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
	"github.com/llm-d/llm-d-router/pkg/epp/metrics"
	"github.com/llm-d/llm-d-router/pkg/epp/scheduling/decisionhistory"
)

const (
	profilePickerExtensionPoint          = "ProfilePicker"
	filterExtensionPoint                 = "Filter"
	scorerExtensionPoint                 = "Scorer"
	pickerExtensionPoint                 = "Picker"
	processProfilesResultsExtensionPoint = "ProcessProfilesResults"
)

// NewSchedulerWithConfig returns a new scheduler with the given scheduler plugins configuration.
// Every SchedulerProfile is bound to the configured reservers, so it reserves
// its pick as soon as its picker returns, and to a pick mutex shared by all
// profiles of the scheduler, which serializes their pick-time critical
// sections (see SchedulerProfile.pickWithLiveLoad).
func NewSchedulerWithConfig(config *SchedulerConfig) *Scheduler {
	pickMu := &sync.Mutex{}
	logger := log.FromContext(context.Background())
	// lockOnReserve is true only when some profile re-reads the live load
	// inside pickMu (a pick-time scorer): reserves made outside a pick
	// critical section must then be serialized against that reader too.
	// The default configuration - no scoreAtPick anywhere - has no locked
	// reader, so its reserve path stays lock-free.
	lockOnReserve := false
	for name, profile := range config.profiles {
		if schedulerProfile, ok := profile.(*SchedulerProfile); ok {
			// Defense in depth for a misconfiguration that would otherwise be
			// silent: a scorer opted into pick-time scoring re-reads the live
			// load inside the pick critical section, but with no reserver
			// wired that load never changes at pick time (only at dispatch),
			// so the flag has no effect. Point the operator at the missing
			// producer instead of letting the herd come back unexplained.
			if schedulerProfile.hasPickTimeScorers {
				if len(config.reservers) == 0 {
					logger.Info("profile has a scorer with scoreAtPick enabled but no EndpointReserver is wired: "+
						"pick-time scoring will read load that does not change at pick time. "+
						"Configure the inflight-load-producer so picks can be reserved.",
						"profile", name)
				} else {
					lockOnReserve = true
				}
			}
		}
	}
	for name, profile := range config.profiles {
		if schedulerProfile, ok := profile.(*SchedulerProfile); ok {
			schedulerProfile.bindReservations(name, config.reservers, pickMu, lockOnReserve)
		}
	}
	return &Scheduler{
		profileHandler: config.profileHandler,
		profiles:       config.profiles,
		reservers:      config.reservers,
		pickMu:         pickMu,
		lockOnReserve:  lockOnReserve,
	}
}

type Scheduler struct {
	profileHandler  fwksched.ProfileHandler
	profiles        map[string]fwksched.SchedulerProfile
	decisionHistory *decisionhistory.Recorder
	// reservers reserve the picked endpoint of each successful profile run
	// for the request (thundering-herd prevention). A SchedulerProfile
	// reserves its own pick inside Run, right after its picker returns; the
	// scheduler reserves after Run only for other SchedulerProfile
	// implementations.
	reservers []fwksched.EndpointReserver
	// pickMu is the mutex shared with the scheduler's SchedulerProfiles.
	// Reservations made outside a profile's own pick critical section (the
	// scheduler-level loop below) also take it, so a request re-scoring the
	// live load inside pickWithLiveLoad cannot miss a reservation that a
	// profile without pick-time scorers is about to write.
	pickMu *sync.Mutex
	// lockOnReserve gates the pickMu acquisition around reserves made
	// outside a profile's pick critical section. It is true only when
	// reservers are wired AND some profile runs pick-time scorers (the
	// only readers that need cross-profile serialization); the default
	// configuration - no scoreAtPick anywhere - reserves without locking,
	// keeping Profile.Run's hot path lock-free.
	lockOnReserve bool
}

// WithDecisionRecorder sets the recorder that retains recent scheduling
// decisions for the /debug/scheduling/recent endpoint. Without a recorder no
// decision is collected, and each profile run adds one context lookup per
// scheduling stage.
func (s *Scheduler) WithDecisionRecorder(recorder *decisionhistory.Recorder) *Scheduler {
	s.decisionHistory = recorder
	return s
}

// ReservesAtPick reports whether the scheduler reserves the picked endpoint
// at pick time, so a request becomes visible in the in-flight load as soon
// as its pick lands. The director uses this to hand off accounting from a
// flow-control dispatch reservation to the pick reservation immediately
// after scheduling, keeping the request counted exactly once from flow
// control dispatch to completion.
func (s *Scheduler) ReservesAtPick() bool {
	return len(s.reservers) > 0
}

// Schedule finds the target pod based on metrics and the requested lora adapter.
func (s *Scheduler) Schedule(ctx context.Context, request *fwksched.InferenceRequest, candidateEndpoints []fwksched.Endpoint) (result *fwksched.SchedulingResult, err error) {
	logger := log.FromContext(ctx)
	tracer := tracing.Tracer(TracerScope)
	loggerVerbose := logger.V(logutil.VERBOSE)
	verboseEnabled := loggerVerbose.Enabled()
	handlerName := s.profileHandler.TypedName()

	scheduleStart := time.Now()
	collector := s.decisionHistory.Begin(request.RequestID, request.TargetModel)
	ctx = decisionhistory.ContextWithCollector(ctx, collector)
	var failureReason string
	defer func() {
		metrics.RecordSchedulerE2ELatency(ctx, time.Since(scheduleStart))
		metrics.RecordSchedulerAttempt(err, request.TargetModel, result)
		if err != nil {
			metrics.RecordSchedulerFailure(failureReason)
		} else {
			// failureReason keeps the last assigned candidate on the success
			// path; the decision history records failure reasons only.
			failureReason = ""
		}
		// Guarded so a disabled recorder adds no time.Now or endpoint-ID
		// evaluation to the hot path, and so a non-nil result returned with
		// an error records a failure reason only, never a target.
		if collector != nil {
			target := ""
			if err == nil {
				target = primaryEndpointID(result)
			}
			s.decisionHistory.Commit(collector, time.Now(), target, failureReason)
		}
	}()

	profileRunResults := map[string]*fwksched.ProfileRunResult{}
	// Keyed like profileRunResults so a profile that fails in one iteration and
	// succeeds in a later one leaves no stale error behind. Nil until a profile
	// fails: delete and len are no-ops on a nil map, and the happy path skips
	// the allocation.
	var profileRunErrors map[string]error

	for { // get the next set of profiles to run iteratively based on the request and the previous execution results
		if verboseEnabled {
			loggerVerbose.Info("Running profile handler, Pick profiles", "plugin", handlerName)
		}
		// violations dropped: Pick has no error return, so a rejected write is
		// visible only through plugin_data_scope_violations_total. The profiles
		// the handler returns run against the unscoped request below; each
		// filter and scorer is scoped against its own declarations.
		scopedRequest, _ := datalayer.ScopeRequest(logger, profilePickerExtensionPoint, s.profileHandler, request)
		before := time.Now()
		profiles := s.profileHandler.Pick(ctx, scopedRequest, s.profiles, profileRunResults)
		metrics.RecordPluginProcessingLatency(profilePickerExtensionPoint, handlerName.Type, handlerName.Name, time.Since(before))
		if verboseEnabled {
			loggerVerbose.Info("Completed running profile handler Pick profiles successfully", "plugin", handlerName, "result", profiles)
		}
		if len(profiles) == 0 { // profile picker didn't pick any profile to run
			break
		}

		for name, profile := range profiles {
			if verboseEnabled {
				loggerVerbose.Info("Running scheduler profile", "profile", name)
			}
			// run the selected profiles and collect results (current code runs all profiles)
			profileRunResult, err := runSchedulerProfile(ctx, logger, tracer, name, profile, request, candidateEndpoints)
			if err != nil {
				if verboseEnabled {
					loggerVerbose.Info("failed to run scheduler profile", "profile", name, "error", err.Error())
				}
				if profileRunErrors == nil {
					profileRunErrors = map[string]error{}
				}
				profileRunErrors[name] = fmt.Errorf("profile %q: %w", name, err)
			} else {
				// A bound SchedulerProfile has already reserved its pick
				// inside Run. Any other profile implementation is reserved
				// here, the earliest point after its pick where the request
				// and the result are both in scope; later work
				// (ProcessResults, logging) must not delay its visibility to
				// concurrently-scheduled requests.
				if !reservesInRun(profile) {
					// Under the shared pick mutex when any profile runs
					// pick-time scorers: a concurrent request in that
					// profile's pickWithLiveLoad must not re-score the live
					// load before this reservation lands, or the
					// concurrent-burst race would reopen across profiles
					// (e.g. a
					// prefill/decode pair where only one side opts into
					// pick-time scoring). With no pick-time scorers
					// anywhere there is no locked reader to race with, so
					// the default configuration reserves without locking.
					if s.lockOnReserve {
						s.pickMu.Lock()
					}
					for _, r := range s.reservers {
						r.ReserveProfileResult(ctx, request.RequestID, name, profileRunResult)
					}
					if s.lockOnReserve {
						s.pickMu.Unlock()
					}
				}
				if verboseEnabled {
					loggerVerbose.Info("Completed running scheduler profile successfully", "profile", name)
				}
				delete(profileRunErrors, name)
			}

			profileRunResults[name] = profileRunResult // if profile failed to run, the run result is nil
		}
	}

	if len(profileRunResults) == 0 {
		failureReason = metrics.SchedulerFailureReasonNoProfileSelected
		err = fmt.Errorf("failed to run any scheduler profile for request %s", request.RequestID)
		return nil, err
	}

	if verboseEnabled {
		loggerVerbose.Info("Running profile handler, ProcessResults", "plugin", handlerName)
	}
	scopedRequest, violations := datalayer.ScopeRequest(logger, processProfilesResultsExtensionPoint, s.profileHandler, request)
	before := time.Now()
	result, err = s.profileHandler.ProcessResults(ctx, scopedRequest, profileRunResults)
	metrics.RecordPluginProcessingLatency(processProfilesResultsExtensionPoint, handlerName.Type, handlerName.Name, time.Since(before))
	failureReason = metrics.SchedulerFailureReasonProfileHandlerError
	if err == nil {
		err = violations.Write()
	} else if len(profileRunErrors) > 0 {
		// A profile run fails only when its filters remove every candidate.
		failureReason = metrics.SchedulerFailureReasonAllFiltered
	}
	if verboseEnabled && err == nil {
		loggerVerbose.Info("Completed running profile handler ProcessResults successfully", "plugin", handlerName)
	}

	// Profile handlers see failed profiles only as nil results and report them
	// with fresh untyped errors. Join the retained profile errors so a typed
	// errcommon.Error raised inside a profile run (e.g. filters draining the
	// candidate set) stays reachable via errors.As in the caller.
	if err != nil && len(profileRunErrors) > 0 {
		// The handler does not say which failed profile failed the request.
		// The request counts as saturated only when every failed profile was
		// drained by a saturation detector.
		// A failed profile that the handler tolerates, such as an optional
		// encode profile, therefore keeps a saturated profile at 503.
		allSaturated := true
		for _, profileErr := range profileRunErrors {
			allSaturated = allSaturated && isSaturatedError(profileErr)
		}
		errs := make([]error, 0, len(profileRunErrors)+1)
		errs = append(errs, err)
		// Sorted so error composition, and therefore errors.As selection when
		// profiles fail with different typed codes, is deterministic.
		for _, name := range slices.Sorted(maps.Keys(profileRunErrors)) {
			if allSaturated || !isSaturatedError(profileRunErrors[name]) {
				errs = append(errs, profileRunErrors[name])
			}
		}
		err = errors.Join(errs...)
	}

	fillDefaultPrefillProfile(result)

	return result, err
}

// fillDefaultPrefillProfile names the prefill profile on a result whose handler
// left it unnamed, when the result carries a profile under the default name.
func fillDefaultPrefillProfile(result *fwksched.SchedulingResult) {
	if result == nil || result.PrefillProfileName != "" {
		return
	}
	if result.ProfileResults[fwksched.DefaultPrefillProfile] == nil {
		return
	}
	result.PrefillProfileName = fwksched.DefaultPrefillProfile
}

// isSaturatedError reports whether err is the rejection a profile run returns
// when a saturation detector filter removes the last candidate endpoints.
func isSaturatedError(err error) bool {
	var e errcommon.Error
	return errors.As(err, &e) &&
		e.Code == errcommon.ResourceExhausted &&
		e.Headers[errcommon.RequestDroppedReasonHeaderKey] == string(errcommon.RequestDroppedReasonSaturated)
}

func runSchedulerProfile(ctx context.Context, logger logr.Logger, tracer trace.Tracer, name string,
	profile fwksched.SchedulerProfile, request *fwksched.InferenceRequest, candidateEndpoints []fwksched.Endpoint,
) (*fwksched.ProfileRunResult, error) {
	collector := decisionhistory.CollectorFromContext(ctx)
	if collector != nil {
		collector.ProfileStarted(name, len(candidateEndpoints))
	}
	profileCtx, span := tracer.Start(ctx, semconv.LLMDEPPSpanRunSchedulerProfile, internalSpanOpts...)
	defer span.End()
	if span.IsRecording() {
		span.SetAttributes(semconv.LLMDEPPProfileName(name))
	}

	var result *fwksched.ProfileRunResult
	var err error
	if sp, ok := profile.(*SchedulerProfile); ok {
		result, err = sp.runWithLoggerAndTracer(profileCtx, logger, tracer, request, candidateEndpoints)
	} else {
		result, err = profile.Run(profileCtx, request, candidateEndpoints)
	}
	if err != nil && collector != nil {
		collector.ProfileFailed(err.Error())
	}
	return result, err
}

// primaryEndpointID returns the ID of the primary profile's first picked
// endpoint, or an empty string when the attempt picked none or the endpoint
// carries no metadata.
func primaryEndpointID(result *fwksched.SchedulingResult) string {
	endpoint := result.PrimaryEndpoint()
	if endpoint == nil {
		return ""
	}
	return endpointID(endpoint)
}

// reservesInRun reports whether the profile reserves its own pick inside Run,
// which a SchedulerProfile does once NewSchedulerWithConfig has bound it.
func reservesInRun(profile fwksched.SchedulerProfile) bool {
	schedulerProfile, ok := profile.(*SchedulerProfile)
	return ok && schedulerProfile.bound
}
