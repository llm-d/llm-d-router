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

package predictedlatency

import (
	"context"
	"errors"
	"fmt"
	"time"

	"github.com/prometheus/client_golang/prometheus"
	compbasemetrics "k8s.io/component-base/metrics"
	"sigs.k8s.io/controller-runtime/pkg/log"

	logutil "github.com/llm-d/llm-d-router/pkg/common/observability/logging"
	metricsutil "github.com/llm-d/llm-d-router/pkg/common/observability/metrics"
	latencypredictor "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/dataproducer/predictedlatency/latencypredictorclient"
	eppmetrics "github.com/llm-d/llm-d-router/pkg/epp/metrics"
)

const (
	typeTPOT                   = "tpot"
	typePredictedTPOT          = "predicted_tpot"
	typeTPOTPredictionDuration = "tpot_prediction_duration"
	typeTPOTSLOViolation       = "tpot_slo_violation"

	typeTTFT                   = "ttft"
	typePredictedTTFT          = "predicted_ttft"
	typeTTFTPredictionDuration = "ttft_prediction_duration"
	typeTTFTSLOViolation       = "ttft_slo_violation"

	predictionFailureReasonRequestError         = "request_error"
	predictionFailureReasonNilResponse          = "nil_response"
	predictionFailureReasonLengthMismatch       = "length_mismatch"
	predictionFailureReasonPredictorUnavailable = "predictor_unavailable"

	predictionFailureLogInterval = 10 * time.Second
)

var (
	errPredictorUnavailable  = errors.New("latency predictor unavailable")
	errNilPredictionResponse = errors.New("bulk prediction returned nil result")
)

var (
	generalLatencyBuckets = []float64{
		0.005, 0.025, 0.05, 0.1, 0.2, 0.4, 0.6, 0.8, 1.0, 1.25, 1.5, 2, 3, 4, 5, 6,
		8, 10, 15, 20, 30, 45, 60, 120, 180, 240, 300, 360, 480, 600, 900, 1200,
		1800, 2700, 3600,
	}

	tpotBuckets = []float64{
		0.0005, 0.00205, 0.005, 0.01, 0.015, 0.02, 0.025, 0.03, 0.035, 0.04, 0.045, 0.05,
		0.06, 0.08, 0.1, 0.125, 0.15, 0.2, 0.3, 0.4, 0.5, 0.6, 0.8, 1, 1.5, 2, 3, 4.5, 6,
		12, 18, 24, 30, 36, 48, 60, 90, 120, 180, 270, 360,
	}

	predictionLatencyBuckets = []float64{
		0.0001, 0.0005, 0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0, 2.0, 5.0,
	}
)

var (
	llmdInferenceGauges = prometheus.NewGaugeVec(
		prometheus.GaugeOpts{
			Subsystem: eppmetrics.LLMDRouterEndpointPickerSubsystem,
			Name:      "inference_request_metric",
			Help:      metricsutil.HelpMsgWithStability("Consolidated gauge for various inference request metrics including TTFT, TPOT, SLOs, and prediction durations.", compbasemetrics.ALPHA),
		},
		[]string{"plugin_name", "plugin_type", "model_name", "target_model_name", "type"},
	)

	llmdRequestPredictedTTFT = prometheus.NewHistogramVec(
		prometheus.HistogramOpts{
			Subsystem: eppmetrics.LLMDRouterEndpointPickerSubsystem,
			Name:      "request_predicted_ttft_seconds",
			Help:      metricsutil.HelpMsgWithStability("Inference model Predicted TTFT distribution in seconds for each model and target model.", compbasemetrics.ALPHA),
			Buckets:   generalLatencyBuckets,
		},
		[]string{"plugin_name", "plugin_type", "model_name", "target_model_name"},
	)

	llmdRequestTTFTPredictionDuration = prometheus.NewHistogramVec(
		prometheus.HistogramOpts{
			Subsystem: eppmetrics.LLMDRouterEndpointPickerSubsystem,
			Name:      "request_ttft_prediction_duration_seconds",
			Help:      metricsutil.HelpMsgWithStability("Duration taken to generate TTFT predictions in seconds for each model and target model.", compbasemetrics.ALPHA),
			Buckets:   predictionLatencyBuckets,
		},
		[]string{"plugin_name", "plugin_type", "model_name", "target_model_name"},
	)

	llmdRequestPredictedTPOT = prometheus.NewHistogramVec(
		prometheus.HistogramOpts{
			Subsystem: eppmetrics.LLMDRouterEndpointPickerSubsystem,
			Name:      "request_predicted_tpot_seconds",
			Help:      metricsutil.HelpMsgWithStability("Inference model Predicted TPOT distribution in seconds for each model and target model.", compbasemetrics.ALPHA),
			Buckets:   tpotBuckets,
		},
		[]string{"plugin_name", "plugin_type", "model_name", "target_model_name"},
	)

	llmdRequestTPOTPredictionDuration = prometheus.NewHistogramVec(
		prometheus.HistogramOpts{
			Subsystem: eppmetrics.LLMDRouterEndpointPickerSubsystem,
			Name:      "request_tpot_prediction_duration_seconds",
			Help:      metricsutil.HelpMsgWithStability("Duration taken to generate TPOT predictions in seconds for each model and target model.", compbasemetrics.ALPHA),
			Buckets:   predictionLatencyBuckets,
		},
		[]string{"plugin_name", "plugin_type", "model_name", "target_model_name"},
	)

	llmdSloEvaluatedCounter = prometheus.NewCounterVec(
		prometheus.CounterOpts{
			Subsystem: eppmetrics.LLMDRouterEndpointPickerSubsystem,
			Name:      "request_slo_evaluated_total",
			Help:      metricsutil.HelpMsgWithStability("Counter of latency SLO evaluations for each model, target model, and SLO type.", compbasemetrics.ALPHA),
		},
		[]string{"plugin_name", "plugin_type", "model_name", "target_model_name", "type"},
	)

	llmdSloViolationCounter = prometheus.NewCounterVec(
		prometheus.CounterOpts{
			Subsystem: eppmetrics.LLMDRouterEndpointPickerSubsystem,
			Name:      "request_slo_violation_total",
			Help:      metricsutil.HelpMsgWithStability("Counter of SLO violations for each model, target model, and violation type.", compbasemetrics.ALPHA),
		},
		[]string{"plugin_name", "plugin_type", "model_name", "target_model_name", "type"},
	)

	llmdRequestPredictionFailures = prometheus.NewCounterVec(
		prometheus.CounterOpts{
			Subsystem: eppmetrics.LLMDRouterEndpointPickerSubsystem,
			Name:      "request_prediction_failures_total",
			Help:      metricsutil.HelpMsgWithStability("Total number of failed latency prediction attempts by reason.", compbasemetrics.ALPHA),
		},
		[]string{"plugin_name", "plugin_type", "reason"},
	)
)

func registerMetrics(registerer prometheus.Registerer) error {
	if registerer == nil {
		return errors.New("predicted latency metrics registerer is required")
	}
	for _, collector := range []prometheus.Collector{
		llmdInferenceGauges,
		llmdRequestPredictedTTFT,
		llmdRequestTTFTPredictionDuration,
		llmdRequestPredictedTPOT,
		llmdRequestTPOTPredictionDuration,
		llmdSloViolationCounter,
		llmdSloEvaluatedCounter,
		llmdRequestPredictionFailures,
	} {
		if err := registerer.Register(collector); err != nil {
			var alreadyRegistered prometheus.AlreadyRegisteredError
			if errors.As(err, &alreadyRegistered) && alreadyRegistered.ExistingCollector == collector {
				continue
			}
			return fmt.Errorf("register predicted latency metric: %w", err)
		}
	}
	return nil
}

func classifyPredictionError(err error) string {
	switch {
	case err == nil || errors.Is(err, context.Canceled):
		return ""
	case errors.Is(err, errPredictorUnavailable):
		return predictionFailureReasonPredictorUnavailable
	case errors.Is(err, errNilPredictionResponse):
		return predictionFailureReasonNilResponse
	case errors.Is(err, latencypredictor.ErrResponseLengthMismatch):
		return predictionFailureReasonLengthMismatch
	default:
		return predictionFailureReasonRequestError
	}
}

// boundModelName caps the model_name and target_model_name labels. With no
// InferenceModelRewrite rule, both are the model from the request body, so they
// share the EPP model label cap. Tests swap it for a small limiter so they don't
// fill the shared cap other tests in the binary depend on.
var boundModelName = eppmetrics.BoundModelNameWithOverflow

// boundModels bounds both model labels and reports whether either one folded to
// the overflow value.
func boundModels(modelName, targetModelName string) (string, string, bool) {
	modelLabel, modelOverflow := boundModelName(modelName)
	targetLabel, targetOverflow := boundModelName(targetModelName)
	return modelLabel, targetLabel, modelOverflow || targetOverflow
}

// setInferenceGauge writes a set-value gauge, skipping it when either model label
// overflowed: counters and histograms can fold into one overflow series, but a
// gauge there would only hold the last overflowed request's value, and a fast
// request from one model would reset another model's SLO violation flag.
func setInferenceGauge(pluginName, pluginType, modelLabel, targetLabel, metricType string, overflow bool, v float64) {
	if overflow {
		return
	}
	llmdInferenceGauges.WithLabelValues(pluginName, pluginType, modelLabel, targetLabel, metricType).Set(v)
}

func recordRequestTPOT(ctx context.Context, pluginName, pluginType, modelName, targetModelName string, tpot float64) bool {
	if tpot < 0 {
		log.FromContext(ctx).V(logutil.DEFAULT).Error(nil, "TPOT value must be non-negative",
			"modelName", modelName, "targetModelName", targetModelName, "tpot", tpot)
		return false
	}
	modelLabel, targetLabel, overflow := boundModels(modelName, targetModelName)
	setInferenceGauge(pluginName, pluginType, modelLabel, targetLabel, typeTPOT, overflow, tpot)
	return true
}

func recordRequestTPOTWithSLO(ctx context.Context, pluginName, pluginType, modelName, targetModelName string, tpot float64, sloThreshold float64) bool {
	if tpot < 0 {
		log.FromContext(ctx).V(logutil.DEFAULT).Error(nil, "TPOT value must be non-negative",
			"modelName", modelName, "targetModelName", targetModelName, "tpot", tpot)
		return false
	}
	modelLabel, targetLabel, overflow := boundModels(modelName, targetModelName)
	// Pair both series even when the first evaluated request meets its SLO.
	violations := llmdSloViolationCounter.WithLabelValues(pluginName, pluginType, modelLabel, targetLabel, typeTPOT)
	llmdSloEvaluatedCounter.WithLabelValues(pluginName, pluginType, modelLabel, targetLabel, typeTPOT).Inc()

	if tpot > sloThreshold {
		setInferenceGauge(pluginName, pluginType, modelLabel, targetLabel, typeTPOTSLOViolation, overflow, 1)
		violations.Inc()
		log.FromContext(ctx).V(logutil.DEFAULT).Info("TPOT SLO violation detected",
			"modelName", modelName, "targetModelName", targetModelName, "tpot", tpot, "threshold", sloThreshold)
	} else {
		setInferenceGauge(pluginName, pluginType, modelLabel, targetLabel, typeTPOTSLOViolation, overflow, 0)
	}

	return true
}

func recordRequestPredictedTPOT(ctx context.Context, pluginName, pluginType, modelName, targetModelName string, predictedTPOT float64) bool {
	if predictedTPOT < 0 {
		log.FromContext(ctx).V(logutil.DEFAULT).Error(nil, "Predicted TPOT value must be non-negative",
			"modelName", modelName, "targetModelName", targetModelName, "tpot", predictedTPOT)
		return false
	}
	modelLabel, targetLabel, overflow := boundModels(modelName, targetModelName)
	metricsutil.ObserveWithTraceExemplar(ctx,
		llmdRequestPredictedTPOT.WithLabelValues(pluginName, pluginType, modelLabel, targetLabel), predictedTPOT)
	setInferenceGauge(pluginName, pluginType, modelLabel, targetLabel, typePredictedTPOT, overflow, predictedTPOT)
	return true
}

func recordRequestTPOTPredictionDuration(ctx context.Context, pluginName, pluginType, modelName, targetModelName string, duration float64) bool {
	if duration < 0 {
		log.FromContext(ctx).V(logutil.DEFAULT).Error(nil, "TPOT prediction duration must be non-negative",
			"modelName", modelName, "targetModelName", targetModelName, "duration", duration)
		return false
	}
	modelLabel, targetLabel, overflow := boundModels(modelName, targetModelName)
	metricsutil.ObserveWithTraceExemplar(ctx,
		llmdRequestTPOTPredictionDuration.WithLabelValues(pluginName, pluginType, modelLabel, targetLabel), duration)
	setInferenceGauge(pluginName, pluginType, modelLabel, targetLabel, typeTPOTPredictionDuration, overflow, duration)
	return true
}

func recordRequestTTFT(ctx context.Context, pluginName, pluginType, modelName, targetModelName string, ttft float64) bool {
	if ttft < 0 {
		log.FromContext(ctx).V(logutil.DEFAULT).Error(nil, "TTFT value must be non-negative",
			"modelName", modelName, "targetModelName", targetModelName, "ttft", ttft)
		return false
	}
	modelLabel, targetLabel, overflow := boundModels(modelName, targetModelName)
	setInferenceGauge(pluginName, pluginType, modelLabel, targetLabel, typeTTFT, overflow, ttft)
	return true
}

func recordRequestTTFTWithSLO(ctx context.Context, pluginName, pluginType, modelName, targetModelName string, ttft float64, sloThreshold float64) bool {
	if ttft < 0 {
		log.FromContext(ctx).V(logutil.DEFAULT).Error(nil, "TTFT value must be non-negative",
			"modelName", modelName, "targetModelName", targetModelName, "ttft", ttft)
		return false
	}
	modelLabel, targetLabel, overflow := boundModels(modelName, targetModelName)
	violations := llmdSloViolationCounter.WithLabelValues(pluginName, pluginType, modelLabel, targetLabel, typeTTFT)
	llmdSloEvaluatedCounter.WithLabelValues(pluginName, pluginType, modelLabel, targetLabel, typeTTFT).Inc()

	if ttft > sloThreshold {
		setInferenceGauge(pluginName, pluginType, modelLabel, targetLabel, typeTTFTSLOViolation, overflow, 1)
		violations.Inc()
		log.FromContext(ctx).V(logutil.DEFAULT).Info("TTFT SLO violation detected",
			"modelName", modelName, "targetModelName", targetModelName, "ttft", ttft, "threshold", sloThreshold)
	} else {
		setInferenceGauge(pluginName, pluginType, modelLabel, targetLabel, typeTTFTSLOViolation, overflow, 0)
	}

	return true
}

func recordRequestPredictedTTFT(ctx context.Context, pluginName, pluginType, modelName, targetModelName string, predictedTTFT float64) bool {
	if predictedTTFT < 0 {
		log.FromContext(ctx).V(logutil.DEFAULT).Error(nil, "Predicted TTFT value must be non-negative",
			"modelName", modelName, "targetModelName", targetModelName, "ttft", predictedTTFT)
		return false
	}
	modelLabel, targetLabel, overflow := boundModels(modelName, targetModelName)
	metricsutil.ObserveWithTraceExemplar(ctx,
		llmdRequestPredictedTTFT.WithLabelValues(pluginName, pluginType, modelLabel, targetLabel), predictedTTFT)
	setInferenceGauge(pluginName, pluginType, modelLabel, targetLabel, typePredictedTTFT, overflow, predictedTTFT)
	return true
}

func recordRequestTTFTPredictionDuration(ctx context.Context, pluginName, pluginType, modelName, targetModelName string, duration float64) bool {
	if duration < 0 {
		log.FromContext(ctx).V(logutil.DEFAULT).Error(nil, "TTFT prediction duration must be non-negative",
			"modelName", modelName, "targetModelName", targetModelName, "duration", duration)
		return false
	}
	modelLabel, targetLabel, overflow := boundModels(modelName, targetModelName)
	metricsutil.ObserveWithTraceExemplar(ctx,
		llmdRequestTTFTPredictionDuration.WithLabelValues(pluginName, pluginType, modelLabel, targetLabel), duration)
	setInferenceGauge(pluginName, pluginType, modelLabel, targetLabel, typeTTFTPredictionDuration, overflow, duration)
	return true
}
