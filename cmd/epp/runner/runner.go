/*
Copyright 2026 The Kubernetes Authors.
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

package runner

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"net"
	"net/http"
	"os"
	"regexp"
	"sync/atomic"
	"time"

	"github.com/go-logr/logr"
	"github.com/prometheus/client_golang/prometheus"
	"github.com/prometheus/client_golang/prometheus/promhttp"
	"github.com/spf13/pflag"
	"google.golang.org/grpc"
	healthPb "google.golang.org/grpc/health/grpc_health_v1"
	corev1 "k8s.io/api/core/v1"
	"k8s.io/apimachinery/pkg/labels"
	"k8s.io/apimachinery/pkg/runtime/schema"
	"k8s.io/apimachinery/pkg/types"
	clientgoscheme "k8s.io/client-go/kubernetes/scheme"
	"k8s.io/client-go/rest"
	ctrl "sigs.k8s.io/controller-runtime"
	"sigs.k8s.io/controller-runtime/pkg/cache"
	"sigs.k8s.io/controller-runtime/pkg/client"
	"sigs.k8s.io/controller-runtime/pkg/client/apiutil"
	"sigs.k8s.io/controller-runtime/pkg/log"
	"sigs.k8s.io/controller-runtime/pkg/manager"
	ctrlmetrics "sigs.k8s.io/controller-runtime/pkg/metrics"
	"sigs.k8s.io/controller-runtime/pkg/metrics/filters"
	metricsserver "sigs.k8s.io/controller-runtime/pkg/metrics/server"

	configapiv1 "github.com/llm-d/llm-d-router/apix/config/v1"
	"github.com/llm-d/llm-d-router/internal/runnable"
	"github.com/llm-d/llm-d-router/pkg/common"
	logutil "github.com/llm-d/llm-d-router/pkg/common/observability/logging"
	metricsutil "github.com/llm-d/llm-d-router/pkg/common/observability/metrics"
	"github.com/llm-d/llm-d-router/pkg/common/observability/profiling"
	"github.com/llm-d/llm-d-router/pkg/common/observability/tracing"
	"github.com/llm-d/llm-d-router/pkg/epp/config"
	"github.com/llm-d/llm-d-router/pkg/epp/config/loader"
	"github.com/llm-d/llm-d-router/pkg/epp/datalayer"
	"github.com/llm-d/llm-d-router/pkg/epp/datastore"
	"github.com/llm-d/llm-d-router/pkg/epp/flowcontrol"
	"github.com/llm-d/llm-d-router/pkg/epp/flowcontrol/contracts"
	fccontroller "github.com/llm-d/llm-d-router/pkg/epp/flowcontrol/controller"
	fceviction "github.com/llm-d/llm-d-router/pkg/epp/flowcontrol/eviction"
	fcregistry "github.com/llm-d/llm-d-router/pkg/epp/flowcontrol/registry"
	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	fwkfc "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/flowcontrol"
	fwkplugin "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	fwkrh "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/requesthandling"
	attrconcurrency "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/attribute/concurrency"
	attrenginecapacity "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/attribute/enginecapacity"
	attrgpu "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/attribute/gpu"
	attrlatency "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/attribute/latency"
	attrmodels "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/attribute/models"
	attrprefix "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/attribute/prefix"
	attrsession "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/attribute/session"
	attrtopology "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/attribute/topology"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/cross_plugin/p2p"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/cross_plugin/redis"
	discoveryendpointslice "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/discovery/endpointslice"
	discoveryfile "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/discovery/file"
	k8sdiscovery "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/discovery/k8s"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/discovery/k8speer"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/extractor/attribute"
	extdcgm "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/extractor/dcgm"
	extenginecapacity "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/extractor/enginecapacity"
	labelproducer "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/extractor/label"
	extractormetrics "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/extractor/metrics"
	extmodels "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/extractor/models"
	exttopology "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/extractor/topology"
	srcdcgm "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/source/dcgm"
	sourcehealth "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/source/health"
	srckvevents "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/source/kvevents"
	sourcemetrics "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/source/metrics"
	srcmodels "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/source/models"
	sourcenotifications "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/source/notifications"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/flowcontrol/bandselection"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/flowcontrol/bandselection/crossbandfairness"
	evictfiltering "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/flowcontrol/eviction/filtering"
	evictordering "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/flowcontrol/eviction/ordering"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/flowcontrol/fairness/globalstrict"
	programaware "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/flowcontrol/fairness/program-aware"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/flowcontrol/fairness/roundrobin"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/flowcontrol/fairness/weightedfairshare"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/flowcontrol/ordering/edf"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/flowcontrol/ordering/fcfs"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/flowcontrol/ordering/slodeadline"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/flowcontrol/saturationdetector/composite"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/flowcontrol/saturationdetector/concurrency"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/flowcontrol/saturationdetector/utilization"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/flowcontrol/usagelimits"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/flowcontrol/usagelimits/peerdemand"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/flowcontrol/usagelimits/priorityholdback"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/flowcontrol/usagelimits/softreflectiveceiling"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/admitter/latencyslo"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/admitter/prefixcacheaware"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/admitter/probabilisticadmitter"
	reqdataprodprefix "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/dataproducer/approximateprefix"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/dataproducer/burstprefix"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/dataproducer/inflightload"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/dataproducer/latencyobserver"
	mmproducer "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/dataproducer/multimodal"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/dataproducer/p2psource"
	preciseproducer "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/dataproducer/preciseprefixcache"
	latencyproducer "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/dataproducer/predictedlatency"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/dataproducer/sessionid"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/dataproducer/sessionstate"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/dataproducer/tokenizer"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/forwardtokens"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/headerstamp"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/parsers/anthropic"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/parsers/openai"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/parsers/passthrough"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/parsers/sglanggrpc"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/parsers/sglanghttp"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/parsers/systemone"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/parsers/vertexai"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/parsers/vllmgrpc"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/parsers/vllmhttp"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/parsers/vllminference"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/requestattributereporter"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/requestheader/agentidentity"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/requestheader/agentlineage"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/requestheader/outlenbucket"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/requestheader/qoscontract"
	respondermodels "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/responder/models"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/responsereceived/headercopy"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/responsereceived/heavyhitter"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/responsereceived/latencyreporter"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/responsereceived/topologystamp"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/screener/disaggregatedsetrollout"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/screener/endpointpin"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/selectivekv"
	testresponsereceived "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/test/responsereceived"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/scheduling/filter/bylabel"
	endpointattributefilter "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/scheduling/filter/endpointattribute"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/scheduling/filter/endpointhealth"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/scheduling/filter/prefixcacheaffinity"
	rendezvousfilter "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/scheduling/filter/rendezvous"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/scheduling/filter/retryavoidance"
	sessionaffinityfilter "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/scheduling/filter/sessionaffinity"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/scheduling/filter/sloheadroomtier"
	topologyaffinityfilter "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/scheduling/filter/topologyaffinity"
	utilizationfilter "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/scheduling/filter/utilization"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/scheduling/picker/maxscore"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/scheduling/picker/random"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/scheduling/picker/weightedrandom"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/scheduling/profilehandler/disagg"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/scheduling/profilehandler/headerprofile"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/scheduling/profilehandler/single"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/scheduling/scorer/activerequest"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/scheduling/scorer/attributeweight"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/scheduling/scorer/contextlengthaware"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/scheduling/scorer/endpointattribute"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/scheduling/scorer/headerlabelaffinity"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/scheduling/scorer/kvcacheutilization"
	latencyscorer "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/scheduling/scorer/latency"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/scheduling/scorer/latencyobservation"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/scheduling/scorer/loadaware"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/scheduling/scorer/loraaffinity"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/scheduling/scorer/loraresidency"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/scheduling/scorer/mmcacheaffinity"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/scheduling/scorer/nohitlru"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/scheduling/scorer/prefix"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/scheduling/scorer/queuedepth"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/scheduling/scorer/runningrequests"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/scheduling/scorer/sessionaffinity"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/scheduling/scorer/tokenload"
	topologyaffinityscorer "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/scheduling/scorer/topologyaffinity"
	testfilter "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/scheduling/test/filter"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/thunderagent"
	"github.com/llm-d/llm-d-router/pkg/epp/metrics"
	"github.com/llm-d/llm-d-router/pkg/epp/metrics/collectors"
	"github.com/llm-d/llm-d-router/pkg/epp/requestcontrol"
	"github.com/llm-d/llm-d-router/pkg/epp/requestcontrol/parsing"
	"github.com/llm-d/llm-d-router/pkg/epp/scheduling"
	"github.com/llm-d/llm-d-router/pkg/epp/scheduling/decisionhistory"
	runserver "github.com/llm-d/llm-d-router/pkg/epp/server"
	"github.com/llm-d/llm-d-router/pkg/epp/statesync"
	"github.com/llm-d/llm-d-router/version"
)

// eppComponentName names the EPP in logs, tracing and the startup build message.
const eppComponentName = "llm-d-epp"

var (
	setupLog = ctrl.Log.WithName("setup")

	// errSchedulerConfigMissing reports a configuration that sets no scheduler.
	errSchedulerConfigMissing = errors.New("scheduler config must be set either by config api or through code")
)

// NewRunner initializes a new EPP Runner and returns its pointer.
func NewRunner() *Runner {
	return &Runner{
		eppExecutableName:    eppComponentName,
		requestControlConfig: requestcontrol.NewConfig(), // default requestcontrol config has empty plugin list
		customCollectors:     []prometheus.Collector{},
	}
}

// Runner is used to run epp with its plugins
type Runner struct {
	eppExecutableName    string // the EPP executable name
	featureGates         map[string]bool
	requestControlConfig *requestcontrol.Config
	schedulerConfig      *scheduling.SchedulerConfig
	customCollectors     []prometheus.Collector
	parserRegistry       *parsing.ParserRegistry
	dlRuntime            *datalayer.Runtime
	// flowControlSyncer is the syncer set under flowControl.crossReplica, nil when unset or when the
	// flowControl feature gate is off.
	flowControlSyncer fwkdl.CrossReplicaSyncer
	// Serving dependencies must outlive SIGTERM until ext_proc finishes its streams.
	servingCtx    context.Context
	cancelServing context.CancelFunc
	PluginHandle  fwkplugin.Handle
	// rawConfig caches the result of parseConfigurationPhaseOne.
	rawConfig           *configapiv1.EndpointPickerConfig
	startupSourceConfig *configapiv1.EndpointPickerConfig
	startupConfigBytes  []byte
	reloadableScheduler *scheduling.ReloadableScheduler
	// decisionRecorder backs /debug/scheduling/recent. Nil unless
	// --scheduling-decisions-history is set.
	decisionRecorder *decisionhistory.Recorder
	// endpointDiscovery is the Kubernetes discovery plugin setup() builds from
	// the flags. parseConfigurationPhaseTwo adds it to the plugin handle.
	endpointDiscovery kubernetesDiscovery

	// Populated by setup(); see runWithGracefulShutdown.
	serverRunner     *runserver.ExtProcServerRunner
	healthGRPCServer *grpc.Server
	healthGRPCPort   uint16
	draining         *atomic.Bool
	isLeader         *atomic.Bool

	// grpcListener and healthListener are optional pre-bound listeners for the
	// runWithFileDiscovery path; when set, the ext_proc and health servers serve
	// on them instead of binding opts.GRPCPort / opts.GRPCHealthPort.
	grpcListener   net.Listener
	healthListener net.Listener
}

// WithExecutableName sets the name of the executable containing the runner.
// The name is used in the version log upon startup and is otherwise opaque.
func (r *Runner) WithExecutableName(exeName string) *Runner {
	r.eppExecutableName = exeName
	return r
}

func (r *Runner) WithRequestControlConfig(requestControlConfig *requestcontrol.Config) *Runner {
	r.requestControlConfig = requestControlConfig
	return r
}

func (r *Runner) WithSchedulerConfig(schedulerConfig *scheduling.SchedulerConfig) *Runner {
	r.schedulerConfig = schedulerConfig
	return r
}

func (r *Runner) WithCustomCollectors(collectors ...prometheus.Collector) *Runner {
	r.customCollectors = collectors
	return r
}

func (r *Runner) Run(ctx context.Context) error {
	// Setup a very basic logger in case command line argument parsing fails
	// Request handlers log, so a stdout nobody reads must not stall them.
	logutil.InitSetupLogging(eppComponentName, logutil.NonBlockingStdout(eppComponentName))
	defer logutil.Flush()

	setupLog.Info(r.eppExecutableName+" build", "commit-sha", version.CommitSHA, "build-ref", version.BuildRef)

	opts := runserver.NewOptions()
	opts.AddFlags(pflag.CommandLine)
	pflag.Parse()

	if err := opts.Complete(); err != nil {
		setupLog.Error(err, "Failed to complete flags")
		return err
	}
	if err := opts.Validate(); err != nil {
		setupLog.Error(err, "Failed to validate flags")
		return err
	}

	// Apply the process-wide plugin-state staleness threshold before any plugin is instantiated.
	fwkplugin.SetDefaultStalenessThreshold(opts.PluginStateStalenessThreshold)

	// Print flag values, skipping deprecated metric flags configured via engineConfigs
	flags := make(map[string]any)
	pflag.VisitAll(func(f *pflag.Flag) {
		if !runserver.IsDeprecatedMetricFlag(f.Name) {
			flags[f.Name] = f.Value
		}
	})
	setupLog.Info("Flags processed", "flags", flags)

	logutil.InitLogging(&opts.ZapOptions)
	tracing.InitTextMapPropagator()

	if opts.Tracing {
		shutdown, err := tracing.InitTracing(ctx, setupLog, eppComponentName)
		if err != nil {
			return fmt.Errorf("failed to init tracing %w", err)
		}
		if shutdown != nil {
			defer func() {
				if err := shutdown(context.Background()); err != nil {
					setupLog.Error(err, "Failed to shutdown tracing")
				}
			}()
		}
	}

	rawConfig, err := r.parseConfigurationPhaseOne(ctx, opts)
	if err != nil {
		setupLog.Error(err, "Failed to parse configuration")
		return err
	}
	if opts.ValidateConfig {
		if err := r.validateConfig(ctx, opts, rawConfig); err != nil {
			setupLog.Error(err, "Configuration is invalid")
			return err
		}
		setupLog.Info("Configuration is valid")
		return nil
	}
	_, mode, err := selectDiscovery(opts, rawConfig)
	if err != nil {
		setupLog.Error(err, "Failed to validate flags")
		return err
	}
	if mode == runModeNonK8s {
		return r.runFileDiscovery(ctx, opts, rawConfig)
	}

	r.servingCtx, r.cancelServing = context.WithCancel(context.WithoutCancel(ctx))
	defer r.cancelServing()

	// --- Get Kubernetes Config ---
	cfg, err := ctrl.GetConfig()
	if err != nil {
		setupLog.Error(err, "Failed to get Kubernetes rest config")
		return err
	}

	mgr, _, err := r.setup(ctx, r.servingCtx, cfg, opts, nil)
	if err != nil {
		return err
	}

	return r.runWithGracefulShutdown(ctx, mgr, opts.EnableLeaderElection, opts.DrainTimeout)
}

// runWithGracefulShutdown runs the ext_proc and health servers on a context that
// outlives the manager; see serveWithDrain. setup() has stashed the servers on r.
func (r *Runner) runWithGracefulShutdown(ctx context.Context, mgr ctrl.Manager, leaderElection bool, drainTimeout time.Duration) error {
	extProc := func(c context.Context) error {
		return r.serverRunner.AsRunnable(ctrl.Log.WithName("ext-proc")).Start(c)
	}
	health := func(c context.Context) error {
		return runnable.NoLeaderElection(runnable.GRPCServer("health", r.healthGRPCServer, r.healthGRPCPort)).Start(c)
	}
	// Without leader election setup() sets isLeader for readiness alone, so it
	// says nothing about a lease.
	var elected *atomic.Bool
	if leaderElection {
		elected = r.isLeader
	}
	return serveWithDrain(ctx, mgr.Start, extProc, health, r.draining, elected, drainTimeout)
}

// extProcReadiness keeps readiness NOT_SERVING until the ext_proc server has
// finished TLS setup and is serving on its port.
type extProcReadiness struct {
	sr *runserver.ExtProcServerRunner
}

func (extProcReadiness) TypedName() fwkplugin.TypedName {
	return fwkplugin.TypedName{Type: "ext-proc", Name: "server"}
}

func (c extProcReadiness) CheckReady() error {
	if !c.sr.Serving() {
		return errors.New("ext-proc server is not serving")
	}
	return nil
}

func (r *Runner) stopServing() {
	if r.cancelServing != nil {
		r.cancelServing()
	}
}

// serveWithDrain runs extProc and health on a context that outlives the manager.
// The drain starts on SIGTERM (ctx cancelled; the manager stops and releases its
// leader lease) and when the manager stops on its own after this instance was
// elected, which is how a lost lease surfaces. The pod is marked NotServing (so
// Kubernetes drains it from the Service endpoints), and the ext_proc server keeps
// accepting requests for drainTimeout so in-flight and pre-DNS-refresh requests
// are served rather than rejected. ext_proc then stops gracefully, finishing its
// streams, and the health server stops after it so liveness holds meanwhile.
// Serving dependencies stop after the servers return.
// A drainTimeout of 0 stops ext_proc as soon as the manager terminates. A manager
// that fails before election, or with leader election disabled (elected is nil),
// stops both servers at once.
func serveWithDrain(ctx context.Context, startManager func(context.Context) error, extProc, health func(context.Context) error,
	draining, elected *atomic.Bool, drainTimeout time.Duration) error {
	// serveCtx is intentionally rooted at Background, not ctx, so SIGTERM does not
	// immediately stop the ext_proc/health servers. stopExtProc ends ext_proc alone.
	serveCtx, serveCancel := context.WithCancel(context.Background())
	defer serveCancel()
	extProcStop, stopExtProc := context.WithCancel(context.Background())
	defer stopExtProc()

	extProcDone := make(chan struct{})
	serveErr := make(chan error, 1)
	go func() {
		g := newRunnableGroup()
		g.Add("ext-proc", func(c context.Context) error {
			defer close(extProcDone)
			c, cancel := context.WithCancel(c)
			defer cancel()
			defer context.AfterFunc(extProcStop, cancel)()
			return extProc(c)
		})
		g.Add("health", health)
		serveErr <- g.Run(serveCtx)
	}()

	// Flip readiness to NotServing as soon as SIGTERM arrives (concurrently with
	// the manager's shutdown/lease release), so Kubernetes starts draining us from
	// the Service endpoints while we keep serving in-flight traffic.
	go func() {
		<-ctx.Done()
		draining.Store(true)
		setupLog.Info("Shutdown signal received: draining (NotServing) while finishing in-flight requests", "drainTimeout", drainTimeout)
	}()

	// Blocks until SIGTERM cancels ctx; returns once the manager has stopped and
	// released the leader lease (LeaderElectionReleaseOnCancel).
	setupLog.Info("Controller manager starting")
	mgrErr := startManager(ctx)
	switch {
	case mgrErr == nil:
		setupLog.Info("Controller manager terminated; starting drain window")
	case elected != nil && elected.Load() && ctx.Err() == nil:
		draining.Store(true)
		setupLog.Error(mgrErr, "Controller manager stopped after this instance led: draining (NotServing) while finishing in-flight requests", "drainTimeout", drainTimeout)
	default:
		setupLog.Error(mgrErr, "Error starting controller manager")
		serveCancel()
		<-serveErr
		return mgrErr
	}

	// Keep serving ext_proc for the drain window, then stop it. GracefulStop
	// drains in-flight streams while the health server keeps answering.
	select {
	case <-time.After(drainTimeout):
		setupLog.Info("Drain window elapsed, stopping ext_proc server")
	case err := <-serveErr:
		// The servers exited on their own (e.g. listener error) during the drain.
		return errors.Join(mgrErr, err)
	}
	stopExtProc()
	<-extProcDone
	serveCancel()
	return errors.Join(mgrErr, <-serveErr)
}

// setup configures the internal state of the Runner, including the manager,
// datastore, and other server components. It returns the initialized Manager
// without starting it, allowing for flexible use in integration tests.
//
// The returned Datastore is **only** meant to be used in the integration test.
// Optional managerOverrides are applied to the controller manager options before creation.
// servingCtx controls the lifetime of endpoint metrics, plugins, and flow control.

func (r *Runner) setup(ctx, servingCtx context.Context, cfg *rest.Config, opts *runserver.Options, managerOverrides []func(*ctrl.Options)) (ctrl.Manager, datastore.Datastore, error) {
	rawConfig, err := r.parseConfigurationPhaseOne(ctx, opts)
	if err != nil {
		setupLog.Error(err, "Failed to parse configuration")
		return nil, nil, err
	}
	setupLog.Info("Raw config after phase one", "config", toRawMap(rawConfig))

	epf := r.setupMetricsCollection(opts)
	// configuredDiscovery is set when a configured plugin registered with
	// RegisterKubernetesDiscovery supplies the endpoints. Otherwise the flags
	// select a built-in Kubernetes discovery plugin.
	configuredDiscovery := kubernetesDiscoveryPlugin(rawConfig)
	var gknn common.GKNN
	if configuredDiscovery {
		pluginGKNN, err := pluginDiscoveryGKNN(opts.PoolName, opts.PoolNamespace)
		if err != nil {
			setupLog.Error(err, "Failed to extract GKNN")
			return nil, nil, err
		}
		gknn = *pluginGKNN
	} else {
		flagDiscovery, err := newKubernetesDiscovery(opts)
		if err != nil {
			setupLog.Error(err, "Failed to extract GKNN")
			return nil, nil, err
		}
		r.endpointDiscovery = flagDiscovery
		gknn = flagDiscovery.PoolGKNN()
	}

	// The InferenceObjective and InferenceModelRewrite reconcilers target the
	// InferencePool the discovery plugin serves.
	startCrdReconcilers := r.endpointDiscovery != nil && r.endpointDiscovery.TypedName().Type == k8sdiscovery.InferencePoolPluginType
	controllerCfg := runserver.NewControllerConfig(startCrdReconcilers)
	controllerCfg.PopulateNonLeaderDatastore = r.featureGates[runserver.HAPopulateNonLeaderDatastoreFeatureGate]
	if err := controllerCfg.PopulateControllerConfig(cfg); err != nil {
		setupLog.Error(err, "Failed to populate controller config")
		return nil, nil, err
	}

	var ds datastore.Datastore
	if configuredDiscovery {
		// No InferencePool exists; the pool only names the endpoints the
		// discovery plugin reports.
		ds = datastore.NewDatastore(servingCtx, epf).WithEndpointPool(datalayer.NewEndpointPool(gknn.Namespace, gknn.Name))
	} else {
		ds, err = setupDatastore(servingCtx, epf, startCrdReconcilers,
			gknn.Namespace, gknn.Name, opts.EndpointSelector, opts.EndpointTargetPorts)
		if err != nil {
			setupLog.Error(err, "Failed to setup datastore")
			return nil, nil, err
		}
	}
	ds.WithDataParallelStartRankLabel(opts.DataParallelStartRankLabel)
	eppConfig, err := r.parseConfigurationPhaseTwo(servingCtx, rawConfig, ds, opts.RefreshMetricsInterval)
	if err != nil {
		setupLog.Error(err, "Failed to parse configuration")
		return nil, nil, err
	}
	setupLog.Info("EPP config after phase two", "config", eppConfig)

	var disc fwkdl.EndpointDiscovery
	if configuredDiscovery {
		if disc, err = r.resolveDiscovery(rawConfig); err != nil {
			setupLog.Error(err, "Failed to resolve discovery plugin")
			return nil, nil, err
		}
		setupLog.Info("Kubernetes-backed discovery plugin supplies the endpoints; "+
			"built-in Pod discovery and the InferenceObjective and InferenceModelRewrite reconcilers are off",
			"discoveryPlugin", disc.TypedName(), "pool", gknn.Name, "namespace", gknn.Namespace)
	} else {
		disc = r.endpointDiscovery
	}

	// Configure the data layer before the manager exists, so the manager's
	// cache can be scoped to the objects the notification sources watch.
	scheduler, err := r.configureServing(opts, eppConfig)
	if err != nil {
		setupLog.Error(err, "Failed to configure EPP components")
		return nil, nil, err
	}
	if configuredDiscovery {
		if err := r.checkKubernetesDiscoveryNotificationSource(disc); err != nil {
			setupLog.Error(err, "Invalid discovery plugin")
			return nil, nil, err
		}
	}

	// --- Setup Metrics Server ---
	r.registerMetrics(opts, rawConfig, ds, gknn.Name)
	// Register metrics handler.
	// Metrics endpoint is enabled in 'config/default/kustomization.yaml'. The Metrics options configure the server.
	// More info:
	// - https://pkg.go.dev/sigs.k8s.io/controller-runtime/pkg/metrics/server
	// - https://book.kubebuilder.io/reference/metrics.html
	metricsServerOptions := newMetricsServerOptions(opts.MetricsAddr(), opts.MetricsEndpointAuth)

	if err := runserver.ConfigureMetricsTLS(opts, &metricsServerOptions); err != nil {
		return nil, nil, err
	}

	isLeader := &atomic.Bool{}
	isLeader.Store(false)
	r.isLeader = isLeader

	overrides := append([]func(*ctrl.Options){opts.LeaderElectionOverride(),
		notificationCacheOverride(r.dlRuntime.NotificationCacheByObject())}, managerOverrides...)
	mgr, err := runserver.NewDefaultManager(controllerCfg, gknn, cfg, metricsServerOptions, opts.EnableLeaderElection, overrides...)
	if err != nil {
		setupLog.Error(err, "Failed to create controller manager")
		return nil, nil, err
	}

	if opts.EnableLeaderElection {
		setupLog.Info("Leader election enabled")
		go func() {
			<-mgr.Elected()
			isLeader.Store(true)
			setupLog.Info("This instance is now the leader!")
		}()
	} else {
		// If leader election is disabled, all instances are "leaders" for readiness purposes.
		isLeader.Store(true)
	}

	if opts.EnablePprof {
		setupLog.Info("Setting pprof handlers")
		if err = profiling.SetupPprofHandlers(mgr); err != nil {
			setupLog.Error(err, "Failed to setup pprof handlers")
			return nil, nil, err
		}
	}

	if r.PluginHandle == nil {
		setupLog.Info("Plugin state debug handler not registered: plugin handle unavailable")
	} else if err = runserver.SetupPluginStateDebugHandler(mgr, r.PluginHandle); err != nil {
		setupLog.Error(err, "Failed to setup plugin state debug handler")
		return nil, nil, err
	}

	if opts.EnableEndpointsAPI {
		if err = mgr.AddMetricsServerExtraHandler(runserver.EndpointsAPIPath, runserver.NewEndpointsAPIHandler(ds, endpointsAPIReady(ds, disc, configuredDiscovery))); err != nil {
			setupLog.Error(err, "Failed to setup endpoints API handler")
			return nil, nil, err
		}
	}

	if opts.SchedulingDecisionsHistory > 0 {
		r.decisionRecorder = decisionhistory.NewRecorder(opts.SchedulingDecisionsHistory, opts.SchedulingDecisionsTopEndpoints)
		if err = runserver.SetupSchedulingDecisionsDebugHandler(mgr, r.decisionRecorder); err != nil {
			setupLog.Error(err, "Failed to setup scheduling decisions debug handler")
			return nil, nil, err
		}
	}

	// --- Initialize Core EPP Components ---
	// The discovery plugin's notification sources populate the datastore, so
	// they follow the same leader-election rule as the datastore reconcilers.
	if r.endpointDiscovery != nil {
		r.endpointDiscovery.Bind(ds, mgr.GetCache())
	}
	r.dlRuntime.RunNotificationsOnNonLeaders(controllerCfg.PopulateNonLeaderDatastore)
	if err := r.dlRuntime.Start(servingCtx, mgr); err != nil {
		setupLog.Error(err, "failed to initialize data layer")
		return nil, nil, err
	}
	if err := mgr.Add(runnable.NoLeaderElection(manager.RunnableFunc(func(ctx context.Context) error {
		return disc.Start(ctx, fwkdl.NewDiscoveryNotifier(ds))
	}))); err != nil {
		setupLog.Error(err, "Failed to setup endpoint discovery")
		return nil, nil, err
	}

	serverRunner := r.newServerRunner(servingCtx, opts, eppConfig, ds, scheduler, gknn, controllerCfg, nil)

	if err := serverRunner.SetupWithManager(mgr); err != nil {
		setupLog.Error(err, "Failed to setup EPP controllers")
		return nil, nil, err
	}
	if err := r.setupPeerDiscovery(mgr, rawConfig, gknn.Namespace); err != nil {
		setupLog.Error(err, "Failed to setup peer discovery")
		return nil, nil, err
	}

	// --- Add Runnables to Manager ---
	// Keep the ext_proc and health servers OUT of the manager so they outlive
	// it. Run() runs them on a context that is only cancelled after the drain
	// window, so on SIGTERM the manager stops (releasing the leader lease) while
	// these keep serving. `draining` is flipped by Run() so readiness/ext_proc
	// health go NOT_SERVING and the pod is drained from the Service endpoints. A
	// DrainTimeout of 0 stops them as soon as the manager terminates.
	r.draining = &atomic.Bool{}
	r.serverRunner = serverRunner
	r.healthGRPCPort = opts.GRPCHealthPort
	readinessCheckers := pluginReadinessCheckers(r.PluginHandle.GetAllPlugins())
	readinessCheckers = append(readinessCheckers, r.dlRuntime, extProcReadiness{serverRunner})
	if configuredDiscovery {
		readinessCheckers = append(readinessCheckers, discoveryReadiness{disc})
	}
	r.healthGRPCServer = newHealthGRPCServer(ctrl.Log.WithName("health"), ds, isLeader, r.draining, opts.EnableLeaderElection, r.appProtocolSupporters(), readinessCheckers)
	if opts.WatchConfigFile {
		if err := mgr.Add(runnable.NoLeaderElection(manager.RunnableFunc(func(ctx context.Context) error {
			return r.runConfigWatcher(ctx, opts)
		}))); err != nil {
			return nil, nil, err
		}
	}
	return mgr, ds, nil
}

// notificationCacheOverride returns a manager option override that adds the
// cache scopes of scoped notification sources (see
// datalayer.Runtime.NotificationCacheByObject). A GVK the manager already
// scopes, such as Pods in the pool namespace, keeps the manager's scope.
func notificationCacheOverride(byObject map[client.Object]cache.ByObject) func(*ctrl.Options) {
	return func(o *ctrl.Options) {
		if len(byObject) == 0 {
			return
		}
		if o.Cache.ByObject == nil {
			o.Cache.ByObject = make(map[client.Object]cache.ByObject, len(byObject))
		}
		scoped := make(map[schema.GroupVersionKind]bool, len(o.Cache.ByObject))
		for obj := range o.Cache.ByObject {
			if gvk, err := apiutil.GVKForObject(obj, o.Scheme); err == nil {
				scoped[gvk] = true
			}
		}
		for obj, scope := range byObject {
			gvk := obj.GetObjectKind().GroupVersionKind()
			if scoped[gvk] {
				setupLog.Info("Notification source scope ignored: the manager already scopes this kind", "gvk", gvk.String())
				continue
			}
			o.Cache.ByObject[obj] = scope
		}
	}
}

// endpointsAPIReady returns the readiness gate of the endpoints API in
// Kubernetes mode. With a configured discovery plugin the pool is set before
// discovery runs, so the gate follows the plugin's Ready channel, as in
// file-discovery mode; otherwise it follows the pool sync.
func endpointsAPIReady(ds datastore.Datastore, disc fwkdl.EndpointDiscovery, configuredDiscovery bool) func() bool {
	if !configuredDiscovery {
		return ds.PoolHasSynced
	}
	return func() bool { return discoveryReadiness{disc}.CheckReady() == nil }
}

// discoveryReadiness reports a discovery plugin ready once its Ready channel
// is closed, so health checks follow the EndpointDiscovery.Ready contract.
type discoveryReadiness struct {
	fwkdl.EndpointDiscovery
}

func (d discoveryReadiness) CheckReady() error {
	select {
	case <-d.Ready():
		return nil
	default:
		return fmt.Errorf("discovery plugin %s is not ready", d.TypedName())
	}
}

// registerMetrics registers the EPP metrics, labeled with poolName, and the
// collectors that report ds.
func (r *Runner) registerMetrics(opts *runserver.Options, rawConfig *configapiv1.EndpointPickerConfig, ds datastore.Datastore, poolName string) {
	metricsutil.SetFairnessIDLabelLimit(opts.FairnessIDMetricLabelLimit)
	setupLog.Info("fairness_id metric label cap", "limit", opts.FairnessIDMetricLabelLimit, "pinnedFairnessIDs", metricsutil.PinnedFairnessIDCount())
	r.customCollectors = append(r.customCollectors, collectors.NewInferencePoolMetricsCollector(ds))
	metrics.RegisterWithOptions(metricsRegisterOptions(rawConfig), r.customCollectors...)
	metrics.InitFairnessIDResolutionMetrics(poolName)
	metrics.RecordInferenceExtensionInfo(version.CommitSHA, version.BuildRef)
}

// configureServing builds the scheduler, validates the stability of the
// instantiated plugins and configures the data layer. It runs after
// parseConfigurationPhaseTwo. Starting the data layer is left to the caller.
func (r *Runner) configureServing(opts *runserver.Options, eppConfig *config.Config) (requestcontrol.Scheduler, error) {
	if r.schedulerConfig == nil {
		return nil, errSchedulerConfigMissing
	}
	setupLog.Info("parsed config", "scheduler-config", r.schedulerConfig)
	scheduler := r.newRuntimeScheduler(opts, scheduling.NewSchedulerWithConfig(r.schedulerConfig).WithDecisionRecorder(r.decisionRecorder))

	if err := fwkplugin.ValidatePluginStability(r.PluginHandle, opts.AllowExperimentalPlugins); err != nil {
		return nil, fmt.Errorf("plugin stability validation failed: %w", err)
	}
	if err := r.configureDatalayer(eppConfig.DataConfig); err != nil {
		return nil, fmt.Errorf("failed to configure datalayer: %w", err)
	}
	return scheduler, nil
}

// newServerRunner builds admission control, the director and the ext_proc
// server runner for the pool identified by gknn. objectivePriorities are
// provisioned as flow control priority bands before the server runner is
// returned.
func (r *Runner) newServerRunner(ctx context.Context, opts *runserver.Options, eppConfig *config.Config, ds datastore.Datastore,
	scheduler requestcontrol.Scheduler, gknn common.GKNN, controllerCfg runserver.ControllerConfig, objectivePriorities map[int]struct{}) *runserver.ExtProcServerRunner {
	endpointCandidates := contracts.EndpointCandidates(requestcontrol.NewDatastoreEndpointCandidates(ds,
		requestcontrol.WithDisableEndpointSubsetFilter(opts.DisableEndpointSubsetFilter)))
	endpointCandidates, admissionController, bandControlPlane, requestEvictor := r.initAdmissionControl(ctx, opts, eppConfig, endpointCandidates, gknn.Name, gknn.NamespacedName.String())
	provisionObjectiveBands(bandControlPlane, objectivePriorities)

	director := requestcontrol.NewDirectorWithConfig(ds, scheduler, admissionController, endpointCandidates, r.requestControlConfig, gknn.Name)
	if requestEvictor != nil {
		director.SetRequestEvictor(requestEvictor)
	}

	serverRunner := runserver.NewExtProcServerRunner(opts, gknn, controllerCfg, ds, director,
		r.parserRegistry, eppConfig.SaturationDetector, bandControlPlane)
	serverRunner.Responders = r.requestControlConfig.Responders()
	serverRunner.ForwardInputControlHeaders = eppConfig.ForwardInputControlHeaders
	if requestEvictor != nil {
		serverRunner.EvictChannelLookup = requestEvictor.EvictionRegistry()
	}
	return serverRunner
}

// appProtocolSupporters returns the configured parsers as the app protocol
// supporters the health server reports.
func (r *Runner) appProtocolSupporters() []appProtocolSupporter {
	parsers := r.parserRegistry.Parsers()
	supporters := make([]appProtocolSupporter, len(parsers))
	for i, p := range parsers {
		supporters[i] = p
	}
	return supporters
}

// metricsRegisterOptions maps the configuration file's metrics section onto the
// metrics package. Both discovery paths call it with the same parsed config, and
// both call it before registration because the histograms are built there and
// are process-wide. The edges themselves are validated with the rest of the
// configuration in pkg/epp/config/loader, so startup has already failed by here
// if they are unusable.
func metricsRegisterOptions(rawConfig *configapiv1.EndpointPickerConfig) metrics.RegisterOptions {
	if rawConfig == nil || rawConfig.Metrics == nil {
		return metrics.RegisterOptions{}
	}
	return metrics.RegisterOptions{
		RequestTPOTBuckets: rawConfig.Metrics.RequestTPOTBuckets,
		RequestITLBuckets:  rawConfig.Metrics.RequestITLBuckets,
	}
}

// newMetricsServerOptions configures the EPP metrics server. OpenMetrics is
// enabled because exemplars only exist in that format.
func newMetricsServerOptions(addr string, authEnabled bool) metricsserver.Options {
	opts := metricsserver.Options{
		BindAddress: addr,
		HandlerOpts: []func(*promhttp.HandlerOpts){
			func(o *promhttp.HandlerOpts) { o.EnableOpenMetrics = true },
		},
	}
	if authEnabled {
		opts.FilterProvider = filters.WithAuthenticationAndAuthorization
	}
	return opts
}

// NewEndpointPoolFromOptions constructs an EndpointPool from standalone options.
// This is shared between the production runner and standalone integration tests.
func NewEndpointPoolFromOptions(
	namespace string,
	name string,
	endpointSelector labels.Selector,
	endpointTargetPorts []int,
) (*datalayer.EndpointPool, error) {
	if namespace == "" {
		return nil, errors.New("namespace must not be empty")
	}
	if name == "" {
		return nil, errors.New("name must not be empty")
	}
	if endpointSelector == nil {
		return nil, errors.New("endpoint selector must not be nil")
	}
	if len(endpointTargetPorts) == 0 {
		return nil, errors.New("endpoint target ports must not be empty")
	}

	pool := datalayer.NewEndpointPool(namespace, name)
	pool.Selector = endpointSelector
	pool.TargetPorts = append(pool.TargetPorts, endpointTargetPorts...)

	return pool, nil
}

func setupDatastore(ctx context.Context, epFactory datalayer.EndpointFactory,
	startCrdReconcilers bool, namespace, name string, endpointSelector labels.Selector, endpointTargetPorts []int) (datastore.Datastore, error) {

	if startCrdReconcilers {
		return datastore.NewDatastore(ctx, epFactory), nil
	}
	endpointPool, err := NewEndpointPoolFromOptions(namespace, name, endpointSelector, endpointTargetPorts)
	if err != nil {
		setupLog.Error(err, "Failed to construct endpoint pool from options")
		return nil, err
	}
	return datastore.NewDatastore(ctx, epFactory).WithEndpointPool(endpointPool), nil
}

// registerInTreePlugins registers the factory functions of all known plugins
func (r *Runner) registerInTreePlugins() {
	// request control screeners
	// Alpha
	fwkplugin.RegisterWithPluginDependencies(disaggregatedsetrollout.PluginType, fwkplugin.StabilityAlpha,
		disaggregatedsetrollout.Factory, disaggregatedsetrollout.ConfigParser)
	fwkplugin.Register(endpointpin.PluginType, fwkplugin.StabilityAlpha, endpointpin.Factory)

	// request control pre-request handlers
	// Alpha
	fwkplugin.Register(headerstamp.PluginType, fwkplugin.StabilityAlpha, headerstamp.Factory)

	// request control response-received handlers
	// Alpha
	fwkplugin.Register(topologystamp.PluginType, fwkplugin.StabilityAlpha, topologystamp.Factory)
	fwkplugin.Register(latencyreporter.PluginType, fwkplugin.StabilityAlpha, latencyreporter.PluginFactory)
	fwkplugin.Register(headercopy.PluginType, fwkplugin.StabilityAlpha, headercopy.Factory)
	fwkplugin.Register(heavyhitter.PluginType, fwkplugin.StabilityAlpha, heavyhitter.PluginFactory)

	// bylabel role filters
	// Stable
	fwkplugin.Register(bylabel.LabelSelectorFilterType, fwkplugin.StabilityStable, bylabel.SelectorFactory)
	// Beta
	fwkplugin.Register(bylabel.EncodeRoleType, fwkplugin.StabilityBeta, bylabel.EncodeRoleFactory)
	fwkplugin.Register(bylabel.DecodeRoleType, fwkplugin.StabilityBeta, bylabel.DecodeRoleFactory)
	fwkplugin.Register(bylabel.PrefillRoleType, fwkplugin.StabilityBeta, bylabel.PrefillRoleFactory)
	fwkplugin.Register(endpointattributefilter.EndpointAttributeFilterType, fwkplugin.StabilityBeta, endpointattributefilter.EndpointAttributeFilterFactory)
	// Alpha
	fwkplugin.Register(sessionaffinityfilter.SessionAffinityType, fwkplugin.StabilityAlpha, sessionaffinityfilter.Factory)
	fwkplugin.Register(topologyaffinityfilter.FilterType, fwkplugin.StabilityAlpha, topologyaffinityfilter.Factory)
	fwkplugin.Register(utilizationfilter.UtilizationFilterType, fwkplugin.StabilityAlpha, utilizationfilter.Factory)
	fwkplugin.Register(endpointhealth.EndpointHealthFilterType, fwkplugin.StabilityAlpha, endpointhealth.Factory)
	fwkplugin.Register(retryavoidance.RetryAvoidanceFilterType, fwkplugin.StabilityAlpha, retryavoidance.Factory)

	// extra scheduling scorers
	// Beta
	fwkplugin.Register(loadaware.LoadAwareType, fwkplugin.StabilityBeta, loadaware.Factory)
	fwkplugin.Register(contextlengthaware.ContextLengthAwareType, fwkplugin.StabilityBeta, contextlengthaware.Factory)
	// Alpha
	fwkplugin.Register(sessionaffinity.SessionAffinityType, fwkplugin.StabilityAlpha, sessionaffinity.Factory)
	fwkplugin.Register(headerlabelaffinity.PluginType, fwkplugin.StabilityAlpha, headerlabelaffinity.Factory)
	fwkplugin.Register(attributeweight.EndpointAttributeWeightScorerType, fwkplugin.StabilityAlpha, attributeweight.Factory)
	fwkplugin.Register(thunderagent.ThunderAgentPluginType, fwkplugin.StabilityAlpha, thunderagent.Factory)

	// data layer models source/extractor
	// Stable
	fwkplugin.Register(srcmodels.ModelsDataSourceType, fwkplugin.StabilityStable, srcmodels.ModelDataSourceFactory)
	fwkplugin.Register(attrmodels.ModelsExtractorType, fwkplugin.StabilityStable, extmodels.ModelServerExtractorFactory)
	// Alpha
	fwkplugin.Register(respondermodels.ModelsResponderType, fwkplugin.StabilityAlpha, respondermodels.Factory)
	fwkplugin.Register(labelproducer.LabelProducerType, fwkplugin.StabilityAlpha, labelproducer.Factory)
	fwkplugin.Register(attribute.AttributeProducerType, fwkplugin.StabilityAlpha, attribute.Factory)
	fwkplugin.Register(attrtopology.TopologyExtractorType, fwkplugin.StabilityAlpha, exttopology.Factory)
	fwkplugin.Register(attrenginecapacity.EngineCapacityExtractorType, fwkplugin.StabilityAlpha, extenginecapacity.Factory)

	// cross-replica syncers
	// Alpha
	fwkplugin.Register(redis.RedisSyncerType, fwkplugin.StabilityAlpha, redis.RedisSyncerFactory)
	fwkplugin.Register(p2p.P2PSyncerType, fwkplugin.StabilityAlpha, p2p.P2PSyncerFactory)

	// data layer DCGM source/extractor
	// Alpha
	fwkplugin.Register(srcdcgm.DCGMDataSourceType, fwkplugin.StabilityAlpha, srcdcgm.DCGMDataSourceFactory)
	fwkplugin.Register(attrgpu.DCGMExtractorType, fwkplugin.StabilityAlpha, extdcgm.DCGMExtractorFactory)

	// scheduling & profile handler plugins
	// Stable
	fwkplugin.Register(single.SingleProfileHandlerType, fwkplugin.StabilityStable, single.SingleProfileHandlerFactory)
	fwkplugin.Register(maxscore.MaxScorePickerType, fwkplugin.StabilityStable, maxscore.MaxScorePickerFactory)
	fwkplugin.Register(random.RandomPickerType, fwkplugin.StabilityStable, random.RandomPickerFactory)
	fwkplugin.Register(weightedrandom.WeightedRandomPickerType, fwkplugin.StabilityStable, weightedrandom.WeightedRandomPickerFactory)
	// Beta
	fwkplugin.Register(prefix.PrefixCacheScorerPluginType, fwkplugin.StabilityBeta, prefix.PrefixCachePluginFactory)
	fwkplugin.RegisterWithPluginDependencies(disagg.DisaggProfileHandlerType, fwkplugin.StabilityBeta, disagg.HandlerFactory, disagg.DisaggProfileHandlerConfigParser)
	fwkplugin.Register(disagg.AlwaysDisaggPDDeciderPluginType, fwkplugin.StabilityBeta, disagg.AlwaysDisaggPDDeciderPluginFactory)
	fwkplugin.Register(disagg.PrefixBasedPDDeciderPluginType, fwkplugin.StabilityBeta, disagg.PrefixBasedPDDeciderPluginFactory)
	fwkplugin.RegisterWithPluginDependencies(disagg.KVCompatPDDeciderPluginType, fwkplugin.StabilityAlpha,
		disagg.KVCompatPDDeciderPluginFactory, disagg.KVCompatPDDeciderConfigParser)
	fwkplugin.RegisterWithPluginDependencies(disagg.KVCompatFilterPluginType, fwkplugin.StabilityAlpha,
		disagg.KVCompatFilterPluginFactory, disagg.KVCompatFilterConfigParser)
	fwkplugin.Register(disagg.AlwaysDisaggMulimodalPluginType, fwkplugin.StabilityBeta, disagg.AlwaysDisaggMulimodalDeciderPluginFactory)
	fwkplugin.RegisterDeprecated(kvcacheutilization.KvCacheUtilizationScorerType, fwkplugin.StabilityBeta, kvcacheutilization.KvCacheUtilizationScorerFactory, "v1.2.0", "v1.4.0", endpointattribute.EndpointAttributeScorerType)
	fwkplugin.RegisterDeprecated(queuedepth.QueueScorerType, fwkplugin.StabilityBeta, queuedepth.QueueScorerFactory, "v1.2.0", "v1.4.0", endpointattribute.EndpointAttributeScorerType)
	fwkplugin.RegisterDeprecated(runningrequests.RunningRequestsSizeScorerType, fwkplugin.StabilityBeta, runningrequests.RunningRequestsSizeScorerFactory, "v1.2.0", "v1.4.0", endpointattribute.EndpointAttributeScorerType)
	fwkplugin.Register(loraaffinity.LoraAffinityScorerType, fwkplugin.StabilityBeta, loraaffinity.LoraAffinityScorerFactory)
	fwkplugin.Register(tokenload.TokenLoadScorerType, fwkplugin.StabilityBeta, tokenload.TokenLoadScorerFactory)
	fwkplugin.Register(nohitlru.NoHitLRUType, fwkplugin.StabilityBeta, nohitlru.Factory)
	fwkplugin.Register(activerequest.ActiveRequestType, fwkplugin.StabilityBeta, activerequest.Factory)
	fwkplugin.Register(mmcacheaffinity.Type, fwkplugin.StabilityBeta, mmcacheaffinity.Factory)
	fwkplugin.RegisterWithPluginDependencies(preciseproducer.PluginType, fwkplugin.StabilityBeta, preciseproducer.PluginFactory, preciseproducer.ConfigParser)
	fwkplugin.Register(endpointattribute.EndpointAttributeScorerType, fwkplugin.StabilityBeta, endpointattribute.EndpointAttributeScorerFactory)
	// Alpha
	fwkplugin.Register(headerprofile.HeaderProfileHandlerType, fwkplugin.StabilityAlpha, headerprofile.HeaderProfileHandlerFactory)
	fwkplugin.RegisterWithPluginDependencies(disagg.NixlHealthPDDeciderPluginType, fwkplugin.StabilityAlpha, disagg.NixlHealthPDDeciderPluginFactory, disagg.NixlHealthPDDeciderConfigParser)
	fwkplugin.Register(latencyobservation.ScorerType, fwkplugin.StabilityAlpha, latencyobservation.ScorerFactory)
	fwkplugin.Register(topologyaffinityscorer.ScorerType, fwkplugin.StabilityAlpha, topologyaffinityscorer.Factory)
	fwkplugin.Register(burstprefix.PluginType, fwkplugin.StabilityAlpha, burstprefix.Factory)
	fwkplugin.Register(p2psource.PluginType, fwkplugin.StabilityAlpha, p2psource.PluginFactory)
	fwkplugin.Register(selectivekv.PluginType, fwkplugin.StabilityAlpha, selectivekv.PluginFactory)
	fwkplugin.Register(loraresidency.Type, fwkplugin.StabilityAlpha, loraresidency.Factory)
	fwkplugin.Register(forwardtokens.PluginType, fwkplugin.StabilityAlpha, forwardtokens.PluginFactory)
	// multicluster variants
	fwkplugin.Register(sessionaffinityfilter.MultiClusterFilterType, fwkplugin.StabilityAlpha, sessionaffinityfilter.MultiClusterFactory)
	fwkplugin.RegisterWithPluginDependencies(rendezvousfilter.MultiClusterFilterType, fwkplugin.StabilityAlpha,
		rendezvousfilter.MultiClusterFactory, rendezvousfilter.ConfigParser)
	fwkplugin.Register(queuedepth.MultiClusterScorerType, fwkplugin.StabilityAlpha, queuedepth.MultiClusterScorerFactory)
	fwkplugin.Register(kvcacheutilization.MultiClusterScorerType, fwkplugin.StabilityAlpha, kvcacheutilization.MultiClusterScorerFactory)
	fwkplugin.Register(prefix.MultiClusterScorerType, fwkplugin.StabilityAlpha, prefix.MultiClusterScorerFactory)
	fwkplugin.Register(reqdataprodprefix.MultiClusterPluginType, fwkplugin.StabilityAlpha, reqdataprodprefix.MultiClusterFactory)

	// Flow Control plugins
	// Stable
	fwkplugin.Register(globalstrict.GlobalStrictFairnessPolicyType, fwkplugin.StabilityStable, globalstrict.GlobalStrictFairnessPolicyFactory)
	fwkplugin.Register(fcfs.FCFSOrderingPolicyType, fwkplugin.StabilityStable, fcfs.FCFSOrderingPolicyFactory)
	// Beta
	fwkplugin.Register(roundrobin.RoundRobinFairnessPolicyType, fwkplugin.StabilityBeta, roundrobin.RoundRobinFairnessPolicyFactory)
	fwkplugin.Register(programaware.ProgramAwarePluginType, fwkplugin.StabilityBeta, programaware.ProgramAwarePluginFactory)
	fwkplugin.Register(edf.EDFOrderingPolicyType, fwkplugin.StabilityBeta, edf.EDFOrderingPolicyFactory)
	fwkplugin.Register(slodeadline.SLODeadlineOrderingPolicyType, fwkplugin.StabilityBeta, slodeadline.SLODeadlineOrderingPolicyFactory)
	fwkplugin.Register(usagelimits.StaticUsageLimitPolicyType, fwkplugin.StabilityBeta, usagelimits.StaticPolicyFactory)
	fwkplugin.Register(bandselection.StrictBandSelectionPolicyType, fwkplugin.StabilityBeta, bandselection.StrictPolicyFactory)
	fwkplugin.Register(priorityholdback.PolicyType, fwkplugin.StabilityBeta, priorityholdback.PolicyFactory)
	// Alpha
	fwkplugin.Register(evictfiltering.SheddableFilterType, fwkplugin.StabilityAlpha, evictfiltering.SheddableFilterFactory)
	fwkplugin.Register(evictordering.PriorityThenTimeOrderingType, fwkplugin.StabilityAlpha, evictordering.PriorityThenTimeOrderingFactory)
	fwkplugin.Register(weightedfairshare.WeightedFairShareFairnessPolicyType, fwkplugin.StabilityAlpha, weightedfairshare.WeightedFairShareFairnessPolicyFactory)
	fwkplugin.Register(softreflectiveceiling.PolicyType, fwkplugin.StabilityAlpha, softreflectiveceiling.Factory)
	fwkplugin.RegisterWithPluginDependencies(peerdemand.PolicyType, fwkplugin.StabilityAlpha,
		peerdemand.PolicyFactory, peerdemand.PolicyConfigParser)
	fwkplugin.Register(crossbandfairness.PolicyType, fwkplugin.StabilityAlpha, crossbandfairness.PolicyFactory)

	// Register Request level data producer plugins as defaults for their respective data keys.
	// Beta
	fwkplugin.RegisterAsDefaultProducer(reqdataprodprefix.ApproxPrefixCachePluginType, fwkplugin.StabilityBeta, reqdataprodprefix.ApproxPrefixCacheFactory, attrprefix.PrefixCacheMatchInfoDataKey)
	fwkplugin.RegisterAsDefaultProducer(inflightload.InFlightLoadProducerType, fwkplugin.StabilityBeta, inflightload.InFlightLoadProducerFactory, attrconcurrency.InFlightLoadDataKey)
	fwkplugin.RegisterAsDefaultProducer(inflightload.InFlightLoadProducerType, fwkplugin.StabilityBeta, inflightload.InFlightLoadProducerFactory, attrconcurrency.UncachedRequestTokensDataKey)
	fwkplugin.RegisterWithPluginDependencies(inflightload.InFlightLoadProducerType, fwkplugin.StabilityBeta, inflightload.InFlightLoadProducerFactory, inflightload.ConfigParser)
	fwkplugin.RegisterAsDefaultProducer(latencyproducer.LatencyDataProviderPluginType, fwkplugin.StabilityBeta, latencyproducer.PredictedLatencyFactory, attrlatency.LatencyPredictionInfoDataKey)
	fwkplugin.RegisterAsDefaultProducer(mmproducer.ProducerType, fwkplugin.StabilityBeta, mmproducer.Factory, mmproducer.ProducedKey)
	fwkplugin.RegisterAsDefaultProducer(tokenizer.PluginType, fwkplugin.StabilityBeta, tokenizer.PluginFactory, tokenizer.TokenizedPromptDataKey)
	fwkplugin.RegisterAsDefaultProducer(sessionid.SessionIDProducerType, fwkplugin.StabilityBeta, sessionid.Factory, attrsession.SessionIDDataKey)
	// Alpha
	fwkplugin.RegisterAsDefaultProducer(sessionstate.SessionStateProducerType, fwkplugin.StabilityAlpha, sessionstate.Factory, sessionstate.SessionStateDataKey)
	fwkplugin.RegisterAsDefaultProducer(latencyobserver.LatencyObserverProducerType, fwkplugin.StabilityAlpha, latencyobserver.LatencyObserverFactory, attrlatency.TTFTPercentilesDataKey)

	// Latency predictor plugins
	// Beta
	fwkplugin.Register(latencyslo.LatencyAdmissionPluginType, fwkplugin.StabilityBeta, latencyslo.LatencyAdmissionFactory)
	fwkplugin.Register(probabilisticadmitter.Type, fwkplugin.StabilityBeta, probabilisticadmitter.Factory)
	// Alpha
	fwkplugin.RegisterWithPluginDependencies(prefixcacheaware.PluginType, fwkplugin.StabilityAlpha,
		prefixcacheaware.Factory, prefixcacheaware.ConfigParser)

	// Latency scoring and filtering plugins
	// Beta
	fwkplugin.Register(prefixcacheaffinity.PluginType, fwkplugin.StabilityBeta, prefixcacheaffinity.Factory)
	fwkplugin.Register(sloheadroomtier.PluginType, fwkplugin.StabilityBeta, sloheadroomtier.Factory)
	fwkplugin.Register(latencyscorer.LatencyScorerType, fwkplugin.StabilityBeta, latencyscorer.Factory)
	fwkplugin.Register(bylabel.PrefillRoleType, fwkplugin.StabilityBeta, bylabel.PrefillRoleFactory)
	fwkplugin.Register(bylabel.DecodeRoleType, fwkplugin.StabilityBeta, bylabel.DecodeRoleFactory)

	// register filter for test purpose only (used in conformance tests)
	// Beta
	fwkplugin.Register(testfilter.HeaderBasedTestingFilterType, fwkplugin.StabilityBeta, testfilter.HeaderBasedTestingFilterFactory)
	fwkplugin.Register(testresponsereceived.DestinationEndpointServedVerifierType, fwkplugin.StabilityBeta, testresponsereceived.DestinationEndpointServedVerifierFactory)

	// register datalayer metrics collection plugins
	// Beta
	fwkplugin.Register(sourcemetrics.MetricsDataSourceType, fwkplugin.StabilityBeta, sourcemetrics.MetricsDataSourceFactory)
	fwkplugin.Register(extractormetrics.MetricsExtractorType, fwkplugin.StabilityBeta, extractormetrics.CoreMetricsExtractorFactory)
	// multicluster variants: a pool-aggregate metrics source and extractor
	fwkplugin.Register(sourcemetrics.MultiClusterMetricsDataSourceType, fwkplugin.StabilityAlpha, sourcemetrics.MultiClusterMetricsDataSourceFactory)
	fwkplugin.Register(extractormetrics.MultiClusterMetricsExtractorType, fwkplugin.StabilityAlpha, extractormetrics.MultiClusterMetricsExtractorFactory)

	// register datalayer health probe source, read by endpoint-health-filter through pollSource
	// Alpha
	fwkplugin.Register(sourcehealth.HealthDataSourceType, fwkplugin.StabilityAlpha, sourcehealth.HealthDataSourceFactory)

	// register datalayer notification source plugins
	// Beta
	fwkplugin.Register(sourcenotifications.NotificationSourceType, fwkplugin.StabilityBeta, sourcenotifications.NotificationSourceFactory)
	fwkplugin.Register(sourcenotifications.EndpointNotificationSourceType, fwkplugin.StabilityBeta, sourcenotifications.EndpointSourceFactory)
	fwkplugin.Register(srckvevents.PluginType, fwkplugin.StabilityAlpha, srckvevents.Factory)

	// register request control plugins
	// Beta
	fwkplugin.Register(requestattributereporter.RequestAttributeReporterType, fwkplugin.StabilityBeta, requestattributereporter.RequestAttributeReporterPluginFactory)
	fwkplugin.Register(openai.OpenAIParserType, fwkplugin.StabilityBeta, openai.OpenAIParserPluginFactory)
	fwkplugin.RegisterDeprecated(vllmgrpc.VllmGRPCParserType, fwkplugin.StabilityBeta, vllmgrpc.VllmGRPCParserPluginFactory, "v1.1.0", "v1.3.0", vllminference.VllmInferenceParserType) //nolint:staticcheck // deprecated in v1.1.0 (#4800)
	fwkplugin.Register(vllminference.VllmInferenceParserType, fwkplugin.StabilityBeta, vllminference.VllmInferenceParserPluginFactory)
	fwkplugin.Register(passthrough.PassthroughParserType, fwkplugin.StabilityBeta, passthrough.PassthroughParserPluginFactory)
	fwkplugin.Register(anthropic.AnthropicParserType, fwkplugin.StabilityBeta, anthropic.AnthropicParserPluginFactory)
	fwkplugin.Register(vllmhttp.VllmHTTPParserType, fwkplugin.StabilityBeta, vllmhttp.VllmHTTPParserPluginFactory)
	fwkplugin.Register(systemone.SystemOneParserType, fwkplugin.StabilityBeta, systemone.SystemOneParserPluginFactory)
	fwkplugin.Register(sglanggrpc.SGLangGRPCParserType, fwkplugin.StabilityBeta, sglanggrpc.SGLangGRPCParserPluginFactory)
	fwkplugin.Register(sglanghttp.SGLangHTTPParserType, fwkplugin.StabilityBeta, sglanghttp.SGLangHTTPParserPluginFactory)
	fwkplugin.Register(vertexai.VertexAIParserType, fwkplugin.StabilityBeta, vertexai.VertexAIParserPluginFactory)

	// register saturation detector plugins
	// Beta
	fwkplugin.Register(concurrency.ConcurrencyDetectorType, fwkplugin.StabilityBeta, concurrency.ConcurrencyDetectorFactory)
	fwkplugin.Register(utilization.UtilizationDetectorType, fwkplugin.StabilityBeta, utilization.UtilizationDetectorFactory)
	fwkplugin.RegisterWithPluginDependencies(composite.MaxSaturationDetectorType, fwkplugin.StabilityBeta,
		composite.MaxSaturationDetectorFactory, composite.MaxSaturationDetectorConfigParser)

	// register discovery plugins
	// Beta
	fwkplugin.Register(discoveryfile.PluginType, fwkplugin.StabilityBeta, discoveryfile.Factory)
	// multicluster variant
	fwkplugin.Register(discoveryfile.MultiClusterPluginType, fwkplugin.StabilityAlpha, discoveryfile.MultiClusterFactory)
	// Alpha
	fwkplugin.Register(k8speer.PluginType, fwkplugin.StabilityAlpha, k8speer.Factory)
	fwkplugin.RegisterKubernetesDiscovery(discoveryendpointslice.PluginType, fwkplugin.StabilityAlpha, discoveryendpointslice.Factory)

	// register request header processor plugins
	// Alpha
	fwkplugin.Register(agentidentity.PluginType, fwkplugin.StabilityAlpha, agentidentity.PluginFactory)
	fwkplugin.Register(agentlineage.PluginType, fwkplugin.StabilityAlpha, agentlineage.PluginFactory)
	fwkplugin.Register(outlenbucket.PluginType, fwkplugin.StabilityAlpha, outlenbucket.PluginFactory)
	fwkplugin.Register(qoscontract.PluginType, fwkplugin.StabilityAlpha, qoscontract.PluginFactory)
}

func (r *Runner) parseConfigurationPhaseOne(ctx context.Context, opts *runserver.Options) (*configapiv1.EndpointPickerConfig, error) {
	// parseConfigurationPhaseOne is idempotent: Run() calls it to decide
	// between the K8s and file-discovery paths, and the K8s path's setup()
	// then calls it a second time. Cache the parsed config so we don't
	// re-read the file, re-register plugins/feature gates, or re-emit the
	// data-layer setup logs.
	if r.rawConfig != nil {
		return r.rawConfig, nil
	}

	logger := log.FromContext(ctx)

	var configBytes []byte
	if opts.ConfigText != "" {
		configBytes = []byte(opts.ConfigText)
	} else if opts.ConfigFile != "" { // if config was specified through a file
		var err error
		if opts.WatchConfigFile {
			configBytes, err = config.ReadWatchedConfigFile(opts.ConfigFile)
		} else {
			configBytes, err = os.ReadFile(opts.ConfigFile)
		}
		if err != nil {
			return nil, fmt.Errorf("failed to load config from a file '%s' - %w", opts.ConfigFile, err)
		}
	}

	loader.RegisterFeatureGate(flowcontrol.FeatureGate, false)
	loader.RegisterFeatureGate(runserver.HAPopulateNonLeaderDatastoreFeatureGate, true)

	r.registerInTreePlugins()

	rawConfig, featureGates, err := loader.LoadRawConfig(configBytes, logger, opts.FeatureGates...)
	if err != nil {
		return nil, fmt.Errorf("failed to parse config - %w", err)
	}

	r.featureGates = featureGates

	setupLog.Info("Data layer: ENABLED")

	r.rawConfig = rawConfig
	// Reload comparisons need a copy without the system defaults added during plugin setup.
	r.startupSourceConfig = rawConfig.DeepCopy()
	r.startupConfigBytes = append([]byte(nil), configBytes...)
	return rawConfig, nil
}

// Return a function that can be used in the EPP Handle to list pod names.
func makePodListFunc(ds datastore.Datastore) func() []types.NamespacedName {
	return func() []types.NamespacedName {
		pods := ds.PodList(datastore.AllPodsPredicate)
		names := make([]types.NamespacedName, 0, len(pods))

		for _, p := range pods {
			names = append(names, p.GetMetadata().ID)
		}
		return names
	}
}

func (r *Runner) parseConfigurationPhaseTwo(ctx context.Context, rawConfig *configapiv1.EndpointPickerConfig, ds datastore.Datastore, refreshMetricsInterval time.Duration) (*config.Config, error) {
	logger := log.FromContext(ctx)

	handle := fwkplugin.NewEppHandle(ctx, makePodListFunc(ds),
		fwkplugin.WithMetricsRecorder(ctrlmetrics.Registry),
		fwkplugin.WithRefreshMetricsInterval(refreshMetricsInterval),
		fwkplugin.WithSchedulingProfileNames(loader.SchedulingProfileNames(rawConfig)))
	r.PluginHandle = handle
	cfg, err := loader.InstantiateAndConfigure(rawConfig, handle, logger)

	if err != nil {
		return nil, fmt.Errorf("failed to load the configuration - %w", err)
	}
	if r.endpointDiscovery != nil {
		handle.AddPlugin(r.endpointDiscovery.TypedName().Name, r.endpointDiscovery)
	}

	r.schedulerConfig = cfg.SchedulerConfig
	r.flowControlSyncer = nil
	if cfg.FlowControlConfig != nil {
		r.flowControlSyncer = cfg.FlowControlConfig.CrossReplica.Syncer
	}

	pollStatus := datalayer.NewPollStatusProducer(cfg.DataConfig)
	handle.AddPlugin(pollStatus.TypedName().Name, pollStatus)

	// Auto-create any DataProducer plugins that are needed by consumers already in
	// the config but not yet satisfied by an existing producer.
	if err := datalayer.CreateMissingDataProducers(ctx, fwkplugin.DefaultProducerRegistry, fwkplugin.Registry, handle); err != nil {
		return nil, fmt.Errorf("failed to create missing data producers - %w", err)
	}

	// Add requestControl plugins
	r.requestControlConfig.AddPlugins(handle.GetAllPlugins()...)
	// Resolve producer phases after auto-created producers are added, so they
	// follow the screeners and RequestHandling producers that consume their data.
	producerPhases := datalayer.ResolveDataProducerPhases(handle.GetAllPlugins(), cfg.DataProducerPhases)
	r.requestControlConfig.ApplyDataProducerPhases(producerPhases)
	for name, phase := range producerPhases {
		if phase == fwkrh.DataProducerPhaseRequestHandling {
			logger.Info("DataProducer runs before screeners", "plugin", name, "phase", phase)
		}
	}

	// Let plugins declare their datalayer source/extractor dependencies before Configure().
	for _, p := range handle.GetAllPlugins() {
		if registrant, ok := p.(fwkdl.Registrant); ok {
			if err := registrant.RegisterDependencies(r.dlRuntime); err != nil {
				return nil, fmt.Errorf("plugin %s RegisterDependencies: %w", p.TypedName(), err)
			}
		}
	}

	// Sort data plugins in DAG order (topological sort). Also check DAG for cycles.
	// This must run after auto-created producers are added so they are included in the ordering.
	dag, err := datalayer.ValidateAndOrderDataDependencies(handle.GetAllPlugins(), datalayer.WithDataProducerPhases(producerPhases))
	if err != nil {
		return nil, fmt.Errorf("failed to load the configuration - %w", err)
	}

	// The plugins will be executed in topologically sorted order to ensure that data is produced before it is consumed.
	r.requestControlConfig.OrderPlugins(dag)

	// Reject a configuration where two RequestHeaderProcessors would fight over the
	// same request-override key: the Director applies the declared value after each
	// processor runs, so a second producer would silently overwrite the first.
	if err := r.requestControlConfig.Validate(); err != nil {
		return nil, fmt.Errorf("failed to load the configuration - %w", err)
	}

	// Derive the scope allowed-key sets while the full plugin set, including
	// auto-created producers, is known. A plugin missing here has its set
	// derived from its declarations on first use, with an error log.
	datalayer.RegisterScopeSpecs(handle.GetAllPlugins())

	r.parserRegistry = cfg.ParserRegistry
	r.requestControlConfig.WithPropagatePriority(cfg.PropagatePriority)
	r.requestControlConfig.WithComposeFairnessIDs(cfg.ComposeFairnessIDs)
	r.requestControlConfig.WithRequestStreamUsage(cfg.RequestStreamUsage)
	r.requestControlConfig.WithBodyFieldsSanitizationPolicy(cfg.BodyFieldsSanitizationPolicy)
	r.requestControlConfig.WithTrustedCallerAuth(cfg.TrustedCallerAuth)
	logger.Info("loaded configuration from file/text successfully")

	return cfg, nil
}

// configureDatalayer configures the data layer runtime and registers the flow control syncer, so
// StartCrossReplicaSync starts it once even when the data layer has no contributors or shares it.
func (r *Runner) configureDatalayer(cfg *datalayer.Config) error {
	if err := r.dlRuntime.Configure(cfg, setupLog); err != nil {
		return err
	}
	r.dlRuntime.RegisterCrossReplicaSyncer(r.flowControlSyncer)
	return nil
}

// crossReplicaSyncers returns the data layer's cross-replica syncer and the flow control one,
// each once, skipping unset ones.
func (r *Runner) crossReplicaSyncers() []fwkplugin.Plugin {
	var syncers []fwkplugin.Plugin
	dl := r.PluginHandle.CrossReplicaSyncer()
	if dl != nil {
		syncers = append(syncers, dl)
	}
	if r.flowControlSyncer != nil && (dl == nil || r.flowControlSyncer.TypedName() != dl.TypedName()) {
		syncers = append(syncers, r.flowControlSyncer)
	}
	return syncers
}

func (r *Runner) setupMetricsCollection(opts *runserver.Options) datalayer.EndpointFactory {
	r.dlRuntime = datalayer.NewRuntime(opts.RefreshMetricsInterval)
	return r.dlRuntime
}

// newHealthGRPCServer builds the gRPC health server. draining may be nil (graceful
// drain disabled); when non-nil and set, non-liveness checks report NOT_SERVING.
func newHealthGRPCServer(logger logr.Logger, ds datastore.Datastore, isLeader, draining *atomic.Bool, leaderElectionEnabled bool, supporters []appProtocolSupporter, readinessCheckers []fwkplugin.ReadinessChecker) *grpc.Server {
	// Envoy health-checks over the ext_proc cluster's connection, so it sends that cluster's keepalive pings here too.
	srv := grpc.NewServer(runserver.KeepaliveEnforcementPolicy())
	healthPb.RegisterHealthServer(srv, &healthServer{
		logger:                logger,
		datastore:             ds,
		isLeader:              isLeader,
		leaderElectionEnabled: leaderElectionEnabled,
		supporters:            supporters,
		readinessCheckers:     readinessCheckers,
		draining:              draining,
	})
	return srv
}

func pluginReadinessCheckers(plugins []fwkplugin.Plugin) []fwkplugin.ReadinessChecker {
	checkers := make([]fwkplugin.ReadinessChecker, 0)
	for _, p := range plugins {
		if checker, ok := p.(fwkplugin.ReadinessChecker); ok {
			checkers = append(checkers, checker)
		}
	}
	return checkers
}

// podNameAlphabet is the alphabet of the generated parts of a Deployment Pod
// name: the pod-template-hash of its ReplicaSet and the Pod's own suffix
// (k8s.io/apimachinery/pkg/util/rand). It has no vowels and no 0, 1 or 3.
const podNameAlphabet = "bcdfghjklmnpqrstvwxz2456789"

var (
	// deploymentPodNameRE matches <deployment>-<pod-template-hash>-<5 chars>.
	deploymentPodNameRE = regexp.MustCompile(`^(.+)-[` + podNameAlphabet + `]{1,10}-[` + podNameAlphabet + `]{5}$`)
	// statefulSetPodNameRE matches <statefulset>-<ordinal>.
	statefulSetPodNameRE = regexp.MustCompile(`^(.+)-(0|[1-9][0-9]*)$`)
)

// extractWorkloadName returns the name and kind of the Deployment or
// StatefulSet that owns the Pod named podName. A Deployment name is tried
// first: its generated suffixes use podNameAlphabet, which a StatefulSet
// ordinal such as "0" never matches.
func extractWorkloadName(podName string) (string, schema.GroupKind, error) {
	if m := deploymentPodNameRE.FindStringSubmatch(podName); m != nil {
		return m[1], schema.GroupKind{Group: "apps", Kind: "Deployment"}, nil
	}
	if m := statefulSetPodNameRE.FindStringSubmatch(podName); m != nil {
		return m[1], schema.GroupKind{Group: "apps", Kind: "StatefulSet"}, nil
	}
	return "", schema.GroupKind{}, fmt.Errorf("failed to parse a Deployment or StatefulSet name from pod name %s", podName)
}

// validateKubernetesDiscoveryFlags checks the flags the Kubernetes discovery path
// needs: an InferencePool name or an endpoint selector, but not both.
func validateKubernetesDiscoveryFlags(opts *runserver.Options) error {
	if opts.PoolName != "" && opts.EndpointSelector != nil {
		return errors.New("pool-name and endpoint-selector cannot both be set")
	}
	if opts.PoolName == "" && opts.EndpointSelector == nil {
		return errors.New("either pool-name or endpoint-selector must be set")
	}
	if opts.ObjectivesFile != "" {
		return errObjectivesFileRequiresFileDiscovery
	}
	return nil
}

func extractGKNN(poolName, poolGroup, poolNamespace string, endpointSelector labels.Selector) (*common.GKNN, error) {
	if poolName != "" {
		resolvedPoolNamespace := resolvePoolNamespace(poolNamespace)
		poolNamespacedName := types.NamespacedName{
			Name:      poolName,
			Namespace: resolvedPoolNamespace,
		}
		poolGroupKind := schema.GroupKind{
			Group: poolGroup,
			Kind:  "InferencePool",
		}
		return &common.GKNN{
			NamespacedName: poolNamespacedName,
			GroupKind:      poolGroupKind,
		}, nil
	}

	if endpointSelector != nil {
		// --pool-name cannot be combined with --endpoint-selector, so POD_NAME
		// is the only way to name the EPP.
		gknn, err := eppWorkloadGKNN(poolNamespace)
		if err != nil {
			return nil, fmt.Errorf("%w; with --endpoint-selector the EPP is named after its Deployment or StatefulSet: "+
				"run it as one and set POD_NAME from metadata.name with the Downward API", err)
		}
		return gknn, nil
	}
	return nil, errors.New("can't construct gknn as both pool-name and endpoint-selector are missing")
}

// eppWorkloadGKNN identifies the EPP by its own Deployment or StatefulSet,
// whose name is derived from the POD_NAME environment variable. Discovery that
// serves no InferencePool uses it, so the leader election lease, metrics and
// flow control scope use the name of the EPP workload. Callers add the hint
// that fits their discovery mode to its errors.
func eppWorkloadGKNN(poolNamespace string) (*common.GKNN, error) {
	eppPodNameEnv := os.Getenv("POD_NAME")
	if eppPodNameEnv == "" {
		return nil, errors.New("failed to get environment variable POD_NAME")
	}
	eppName, kind, err := extractWorkloadName(eppPodNameEnv)
	if err != nil {
		return nil, err
	}
	return &common.GKNN{
		NamespacedName: types.NamespacedName{Namespace: resolvePoolNamespace(poolNamespace), Name: eppName},
		GroupKind:      kind,
	}, nil
}

// pluginDiscoveryGKNN identifies the EPP when a configured discovery plugin
// supplies the endpoints. No InferencePool is read: --pool-name, when set, is a
// logical name, as in file-discovery mode, so that replicas of different
// workloads (such as a blue-green pair) share one name. Otherwise the name of
// the EPP's Deployment or StatefulSet is derived from POD_NAME.
func pluginDiscoveryGKNN(poolName, poolNamespace string) (*common.GKNN, error) {
	if poolName != "" {
		return &common.GKNN{
			NamespacedName: types.NamespacedName{Namespace: resolvePoolNamespace(poolNamespace), Name: poolName},
		}, nil
	}
	gknn, err := eppWorkloadGKNN(poolNamespace)
	if err != nil {
		return nil, fmt.Errorf("%w; set --pool-name to name the EPP", err)
	}
	return gknn, nil
}

func resolvePoolNamespace(poolNamespace string) string {
	if poolNamespace != "" {
		return poolNamespace
	}
	if nsEnv := os.Getenv("NAMESPACE"); nsEnv != "" {
		return nsEnv
	}
	return runserver.DefaultPoolNamespace
}

// resolveDiscovery returns the discovery plugin identified by
// rawConfig.DataLayer.Discovery.Endpoints.PluginRef. The plugin is expected to
// have already been instantiated and registered in r.PluginHandle by
// parseConfigurationPhaseTwo; this function only looks it up and verifies its
// type, so the loader-created instance (with its real Handle wired in) is the
// one the runner drives.
func (r *Runner) resolveDiscovery(rawConfig *configapiv1.EndpointPickerConfig) (fwkdl.EndpointDiscovery, error) {
	ref := rawConfig.DataLayer.Discovery.Endpoints.PluginRef
	p := r.PluginHandle.Plugin(ref)
	if p == nil {
		return nil, fmt.Errorf("discovery: no plugin found with name %q", ref)
	}
	disc, ok := p.(fwkdl.EndpointDiscovery)
	if !ok {
		return nil, fmt.Errorf("discovery: plugin %q does not implement EndpointDiscovery", ref)
	}
	return disc, nil
}

// setupPeerDiscovery runs the PeerDiscovery plugin referenced by
// rawConfig.DataLayer.Discovery.Peers, when set, as a manager runnable on
// every replica. See peerDiscoveryRunner.
func (r *Runner) setupPeerDiscovery(mgr ctrl.Manager, rawConfig *configapiv1.EndpointPickerConfig, poolNamespace string) error {
	run, err := r.peerDiscoveryRunner(rawConfig, poolNamespace)
	if err != nil || run == nil {
		return err
	}
	return mgr.Add(runnable.NoLeaderElection(manager.RunnableFunc(run)))
}

// peerDiscoveryRunner returns a function that runs the PeerDiscovery plugin
// referenced by rawConfig.DataLayer.Discovery.Peers, or nil when it is unset.
// Discovered peers land in a store handed to each cross-replica syncer that
// consumes them. A syncer that consumes them fails setup without it, since it
// would never exchange state. The plugin is expected to have been
// instantiated and registered in r.PluginHandle by parseConfigurationPhaseTwo.
func (r *Runner) peerDiscoveryRunner(rawConfig *configapiv1.EndpointPickerConfig, poolNamespace string) (func(context.Context) error, error) {
	disc, err := r.resolvePeerDiscovery(rawConfig, poolNamespace)
	if err != nil || disc == nil {
		return nil, err
	}

	peerStore := statesync.NewMemoryPeerStore()
	r.connectPeerStore(peerStore)
	notifier := fwkdl.NewPeerNotifier(peerStore)
	return func(ctx context.Context) error {
		return disc.Start(ctx, notifier)
	}, nil
}

// resolvePeerDiscovery returns the PeerDiscovery plugin referenced by
// rawConfig.DataLayer.Discovery.Peers, or nil when no peer discovery is
// configured. It fails when peers are not configured but the cross-replica
// syncer consumes them, or when the reference names no plugin, a plugin that
// is not a PeerDiscovery, or a k8s-peer-discovery plugin outside poolNamespace.
func (r *Runner) resolvePeerDiscovery(rawConfig *configapiv1.EndpointPickerConfig, poolNamespace string) (fwkdl.PeerDiscovery, error) {
	dl := rawConfig.DataLayer
	if dl == nil || dl.Discovery == nil || dl.Discovery.Peers == nil {
		for _, syncer := range r.crossReplicaSyncers() {
			if _, ok := syncer.(fwkdl.PeerConsumer); ok {
				return nil, fmt.Errorf("peerDiscovery: cross-replica syncer %q consumes the peer set, but dataLayer.discovery.peers is not configured",
					syncer.TypedName().Name)
			}
		}
		return nil, nil //nolint:nilnil // no peer discovery configured is not an error
	}

	ref := dl.Discovery.Peers.PluginRef
	p := r.PluginHandle.Plugin(ref)
	if p == nil {
		return nil, fmt.Errorf("peerDiscovery: no plugin found with name %q", ref)
	}
	disc, ok := p.(fwkdl.PeerDiscovery)
	if !ok {
		return nil, fmt.Errorf("peerDiscovery: plugin %q does not implement PeerDiscovery", ref)
	}
	if k8sPeers, ok := p.(*k8speer.Plugin); ok && k8sPeers.Namespace() != poolNamespace {
		return nil, fmt.Errorf("peerDiscovery: plugin %q namespace %q must match pool namespace %q: the EPP Pod cache only covers the pool namespace, so peer Pods would never be seen",
			ref, k8sPeers.Namespace(), poolNamespace)
	}
	return disc, nil
}

// connectPeerStore gives the peer set to each configured cross-replica syncer
// that consumes peers. A syncer backed by its own store does not implement
// PeerConsumer, so discovery runs and the set stays unread; the log line says
// so, because the peer set is then maintained for nothing.
func (r *Runner) connectPeerStore(source fwkdl.PeerSource) {
	syncers := r.crossReplicaSyncers()
	connected := false
	for _, syncer := range syncers {
		if consumer, ok := syncer.(fwkdl.PeerConsumer); ok {
			consumer.SetPeerSource(source)
			connected = true
			setupLog.Info("Connected the peer set to the cross-replica syncer",
				"syncer", syncer.TypedName().String())
		}
	}
	if !connected {
		setupLog.Info("Peer discovery is configured but no cross-replica syncer consumes the peer set",
			"syncerConfigured", len(syncers) > 0)
	}
}

// initAdmissionControl builds the request admission controller, gated by the
// FlowControl feature gate. With FC on it constructs the FlowRegistry and
// FlowController; with FC off it returns the legacy saturation-only controller.
// Shared by the K8s and file-discovery startup paths so the two cannot drift.
// poolName is the resolved pool name that labels the flow control metrics and
// admission records, so it is set even when --pool-name is not.
func (r *Runner) initAdmissionControl(
	ctx context.Context,
	opts *runserver.Options,
	eppConfig *config.Config,
	endpointCandidates contracts.EndpointCandidates,
	poolName string,
	crossReplicaScope string,
) (contracts.EndpointCandidates, requestcontrol.AdmissionController, contracts.PriorityBandControlPlane, *fceviction.RequestEvictor) {
	if !r.featureGates[flowcontrol.FeatureGate] {
		setupLog.Info("Flow Control layer is disabled via the flowControl feature gate, using legacy admission control")
		return endpointCandidates,
			requestcontrol.NewLegacyAdmissionController(eppConfig.SaturationDetector, endpointCandidates),
			nil,
			nil
	}
	setupLog.Info("Initializing Flow Control layer")
	registry := fcregistry.NewFlowRegistry(eppConfig.FlowControlConfig.Registry, setupLog)

	deps := fccontroller.Deps{
		Registry:            registry,
		SaturationDetector:  eppConfig.SaturationDetector,
		EndpointCandidates:  endpointCandidates,
		UsageLimitPolicy:    eppConfig.FlowControlConfig.UsageLimitPolicy,
		BandSelectionPolicy: eppConfig.FlowControlConfig.BandSelectionPolicy,
		CrossReplica:        eppConfig.FlowControlConfig.CrossReplica,
	}
	deps.CrossReplica.Scope = crossReplicaScope

	var requestEvictor *fceviction.RequestEvictor
	if eppConfig.FlowControlConfig.Controller.EnableEviction {
		var err error
		requestEvictor, err = buildRequestEvictor()
		if err != nil {
			setupLog.Error(err, "Failed to build eviction plumbing; in-flight eviction disabled")
		} else {
			deps.InFlightEvictor = requestEvictor
			grace := deriveEvictionConfirmationGrace(eppConfig.SaturationDetector, opts)
			eppConfig.FlowControlConfig.Controller.EvictionConfirmationGrace = grace
			setupLog.Info("In-flight eviction plumbing initialized",
				"filter", evictfiltering.SheddableFilterType,
				"ordering", evictordering.PriorityThenTimeOrderingType,
				"confirmationGrace", grace)
		}
	}

	fc := fccontroller.NewFlowController(ctx, poolName, eppConfig.FlowControlConfig.Controller, deps)
	return endpointCandidates,
		requestcontrol.NewFlowControlAdmissionController(fc, poolName, endpointCandidates),
		registry,
		requestEvictor
}

const (
	// evictionEngineReclaimBudget covers the engine-side abort and KV garbage-collection time
	// between a revoked request's stream termination and the freed capacity appearing in scraped
	// metrics.
	evictionEngineReclaimBudget = 250 * time.Millisecond
	// evictionLeadingSensorGrace covers scheduling jitter for sensors whose gauge updates in the
	// same event chain as the confirmation (a few dispatch ticks).
	evictionLeadingSensorGrace = 10 * time.Millisecond
)

// deriveEvictionConfirmationGrace computes the reclamation pacing grace from the paired saturation
// detector's confirmation-to-visibility lag. The grace is a property of the sensor, not a
// preference, so it is derived rather than configured (see docs/flow-control-eviction.md).
func deriveEvictionConfirmationGrace(detector fwkfc.SaturationDetector, opts *runserver.Options) time.Duration {
	if detector != nil && detector.TypedName().Type == concurrency.ConcurrencyDetectorType {
		// The concurrency detector's counters decrement when the stream terminates: the gauge leads
		// physical reclamation, and only dispatch-loop jitter separates confirmation from visibility.
		return evictionLeadingSensorGrace
	}
	// Scraped sensors (utilization detector, or any custom detector, conservatively): the freed
	// capacity is visible only after the engine reclaims it and the next non-stale scrape lands.
	// The utilization detector's staleness window is its metricsStalenessThreshold parameter. For
	// any other detector the window is unknown, so the grace falls back to
	// --metrics-staleness-threshold. The grace takes the larger of the two, so raising the
	// detector's threshold above the flag lengthens the grace and the default is unchanged.
	staleness := opts.MetricsStalenessThreshold
	if d, ok := detector.(*utilization.Detector); ok {
		staleness = max(staleness, d.MetricsStalenessThreshold())
	}
	return opts.RefreshMetricsInterval + staleness + evictionEngineReclaimBudget
}

// buildRequestEvictor assembles the in-flight eviction plumbing: the victim filter and ordering
// policies, the ImmediateResponse eviction mechanism, and the tracking queue that ties them
// together. See docs/flow-control-eviction.md.
func buildRequestEvictor() (*fceviction.RequestEvictor, error) {
	orderingPlugin, err := evictordering.PriorityThenTimeOrderingFactory(evictordering.PriorityThenTimeOrderingType, fwkplugin.StrictDecoder(nil), nil)
	if err != nil {
		return nil, fmt.Errorf("failed to create eviction ordering policy: %w", err)
	}
	filterPlugin, err := evictfiltering.SheddableFilterFactory(evictfiltering.SheddableFilterType, fwkplugin.StrictDecoder(nil), nil)
	if err != nil {
		return nil, fmt.Errorf("failed to create eviction filter policy: %w", err)
	}
	return fceviction.NewRequestEvictor(
		orderingPlugin.(fwkfc.EvictionOrderingPolicy),
		filterPlugin.(fwkfc.EvictionFilterPolicy),
		fceviction.NewImmediateResponseEvictor(),
	), nil
}

// bindFileModeNotifications binds the data layer notification sources, such as the Pod source
// k8s-peer-discovery registers, to a manager that only runs their watches, since file-discovery
// mode has no EPP controller manager. It returns nil when no source is configured. As in
// Kubernetes mode, Pods are watched in namespace, a scoped source keeps its scope and other
// kinds are watched cluster-wide.
func (r *Runner) bindFileModeNotifications(namespace string) (ctrl.Manager, error) {
	if !r.dlRuntime.HasNotificationSources() {
		return nil, nil //nolint:nilnil // no notification source is not an error
	}
	cfg, err := ctrl.GetConfig()
	if err != nil {
		return nil, fmt.Errorf("notification sources need Kubernetes API access: %w", err)
	}
	mgrOpts := ctrl.Options{
		Scheme: clientgoscheme.Scheme,
		Cache: cache.Options{ByObject: map[client.Object]cache.ByObject{
			&corev1.Pod{}: {Namespaces: map[string]cache.Config{namespace: {}}},
		}},
		Metrics: metricsserver.Options{BindAddress: "0"},
	}
	notificationCacheOverride(r.dlRuntime.NotificationCacheByObject())(&mgrOpts)
	mgr, err := ctrl.NewManager(cfg, mgrOpts)
	if err != nil {
		return nil, err
	}
	if err := r.dlRuntime.BindNotificationSources(mgr); err != nil {
		return nil, fmt.Errorf("failed to bind notification sources: %w", err)
	}
	return mgr, nil
}

// validateConfig runs the configuration checks of a real start against an
// empty datastore: the discovery flags of Kubernetes mode, the objectives
// file of file-discovery mode, plugin instantiation and the config checks of
// phase two, the discovery plugin of file-discovery mode, the peer discovery
// of both modes, plugin stability, and the data layer configuration. It
// needs no Kubernetes cluster and starts no server or data source.
func (r *Runner) validateConfig(ctx context.Context, opts *runserver.Options, rawConfig *configapiv1.EndpointPickerConfig) error {
	ctx, cancel := context.WithCancel(ctx)
	defer cancel()

	source, mode, err := selectDiscovery(opts, rawConfig)
	if err != nil {
		return err
	}

	namespace := resolvePoolNamespace(opts.PoolNamespace)
	pool := datalayer.NewEndpointPool(namespace, "epp")
	ds := datastore.NewDatastore(ctx, r.setupMetricsCollection(opts)).WithEndpointPool(pool)
	if _, err := loadObjectivesFile(opts.ObjectivesFile, ds); err != nil {
		return err
	}
	if mode == runModeK8s && source != discoverySourceConfig {
		// Without a configured Kubernetes discovery plugin, setup adds the
		// built-in one to the handle before Configure, where it registers its
		// notification sources, so validate the data layer with it too. Use a
		// synthetic GKNN so --validate-config works offline with
		// --endpoint-selector when POD_NAME is unset.
		gknn := common.GKNN{
			NamespacedName: types.NamespacedName{Namespace: namespace, Name: "epp"},
			GroupKind:      schema.GroupKind{Group: opts.PoolGroup, Kind: "InferencePool"},
		}
		r.endpointDiscovery = newKubernetesDiscoveryForGKNN(source, gknn)
	}
	eppConfig, err := r.parseConfigurationPhaseTwo(ctx, rawConfig, ds, opts.RefreshMetricsInterval)
	if err != nil {
		return err
	}
	var configuredDisc fwkdl.EndpointDiscovery
	if source == discoverySourceConfig {
		if configuredDisc, err = r.resolveDiscovery(rawConfig); err != nil {
			return fmt.Errorf("failed to resolve discovery plugin: %w", err)
		}
	}
	if _, err := r.resolvePeerDiscovery(rawConfig, resolvePoolNamespace(opts.PoolNamespace)); err != nil {
		return err
	}
	if err := fwkplugin.ValidatePluginStability(r.PluginHandle, opts.AllowExperimentalPlugins); err != nil {
		return err
	}
	if err := r.configureDatalayer(eppConfig.DataConfig); err != nil {
		return fmt.Errorf("failed to configure datalayer: %w", err)
	}
	if mode == runModeK8s && configuredDisc != nil {
		if err := r.checkKubernetesDiscoveryNotificationSource(configuredDisc); err != nil {
			return err
		}
	}
	if r.schedulerConfig == nil {
		return errSchedulerConfigMissing
	}
	return nil
}

// checkKubernetesDiscoveryNotificationSource fails for a configured
// Kubernetes-backed discovery plugin that registers no notification source,
// which would otherwise never become ready. It runs after dlRuntime.Configure,
// in both setup and validateConfig.
func (r *Runner) checkKubernetesDiscoveryNotificationSource(disc fwkdl.EndpointDiscovery) error {
	if r.dlRuntime.HasNotificationExtractor(disc.TypedName()) {
		return nil
	}
	return fmt.Errorf("discovery plugin %s is registered as Kubernetes-backed but registers no notification source; "+
		"it must implement datalayer.Registrant and register a k8s-notification-source extractor", disc.TypedName())
}

// runWithFileDiscovery runs the EPP in runModeNonK8s: it builds the EPP
// server stack without a Kubernetes cluster or controller manager and runs the
// configured discovery plugin in a runnable group.
// SIGTERM starts GracefulStop immediately, without a DrainTimeout window or
// readiness draining. Only already-open streams finish.
func (r *Runner) runWithFileDiscovery(ctx context.Context, opts *runserver.Options, rawConfig *configapiv1.EndpointPickerConfig) error {
	r.servingCtx, r.cancelServing = context.WithCancel(context.WithoutCancel(ctx))
	defer r.cancelServing()

	// The standalone metrics server serves its handlers without the
	// metrics-endpoint authentication and authorization filters, and a
	// scheduling decision exposes request IDs and model names, so decision
	// history is refused here rather than served unauthenticated.
	if opts.SchedulingDecisionsHistory > 0 {
		err := fmt.Errorf("flag %q is not supported in file-discovery mode: the standalone metrics server serves the decision endpoint without metrics-endpoint authentication", "scheduling-decisions-history")
		setupLog.Error(err, "Failed to start EPP")
		return err
	}

	epf := r.setupMetricsCollection(opts)

	namespace := resolvePoolNamespace(opts.PoolNamespace)
	poolName := opts.PoolName
	if poolName == "" {
		poolName = "epp"
	}
	pool := datalayer.NewEndpointPool(namespace, poolName)
	ds := datastore.NewDatastore(r.servingCtx, epf).WithEndpointPool(pool)
	objectivePriorities, err := loadObjectivesFile(opts.ObjectivesFile, ds)
	if err != nil {
		return fmt.Errorf("failed to load objectives file %q: %w", opts.ObjectivesFile, err)
	}

	// On bare metal / Slurm / Ray (or any deployment without the K8s Downward
	// API), neither --pool-namespace nor the NAMESPACE env var is set, so the
	// pool ends up labeled with the literal "default" -- a Kubernetes-flavored
	// string that is meaningless outside K8s. Behavior is unaffected; only
	// metrics labels and log fields look wrong. Warn so operators set
	// --pool-namespace explicitly for their environment.
	if opts.PoolNamespace == "" && os.Getenv("NAMESPACE") == "" {
		setupLog.Info("file-discovery mode: pool namespace defaulted to "+
			runserver.DefaultPoolNamespace+"; pass --pool-namespace to label "+
			"metrics and logs for your environment",
			"namespace", runserver.DefaultPoolNamespace)
	}

	// File mode runs without a controller manager, so several Kubernetes-only
	// features are inactive: the InferenceModelRewrite and InferenceObjective
	// reconcilers never start. Data layer notification sources, such as
	// "k8s-notification-source", still run on a manager of their own when
	// configured. Cross-replica syncing remains active.
	// Surface this once at startup so operators porting a K8s config see why
	// related behavior differs.
	//
	// Note on InferenceObjective: without --objectives-file, per-request
	// priority falls back to Director.defaultPriority (see
	// pkg/epp/requestcontrol/director.go). Static priority bands configured in
	// EndpointPickerConfig.flowControl are honored and applied via the FlowControl
	// layer when the feature gate is enabled.
	setupLog.Info("file-discovery mode: Kubernetes-only features are inactive " +
		"(InferenceModelRewrite and InferenceObjective reconcilers); see docs/discovery.md")

	eppConfig, err := r.parseConfigurationPhaseTwo(r.servingCtx, rawConfig, ds, opts.RefreshMetricsInterval)
	if err != nil {
		return err
	}

	disc, err := r.resolveDiscovery(rawConfig)
	if err != nil {
		return fmt.Errorf("failed to resolve discovery plugin: %w", err)
	}
	runPeerDiscovery, err := r.peerDiscoveryRunner(rawConfig, namespace)
	if err != nil {
		return err
	}
	scheduler, err := r.configureServing(opts, eppConfig)
	if err != nil {
		return err
	}
	notificationMgr, err := r.bindFileModeNotifications(namespace)
	if err != nil {
		return err
	}
	// Syncers start before newServerRunner, whose flow control publisher uses them right away.
	if err := r.dlRuntime.StartCrossReplicaSync(r.servingCtx); err != nil {
		return err
	}

	gknn := common.GKNN{
		NamespacedName: types.NamespacedName{Name: poolName, Namespace: namespace},
	}
	// Per-request priority comes from --objectives-file; a request whose
	// objective is not loaded gets Director.defaultPriority. Static bands from
	// config apply at registry construction; --objectives-file bands are
	// provisioned before the server starts serving.
	// The objectives-file bands are provisioned inside newServerRunner. The server
	// runner's band control plane is read only by SetupWithManager, which this
	// mode never calls, and NewControllerConfig(false) starts no
	// InferenceObjective reconciler, so nothing updates the bands at runtime.
	serverRunner := r.newServerRunner(r.servingCtx, opts, eppConfig, ds, scheduler, gknn,
		runserver.NewControllerConfig(false), objectivePriorities)
	if r.grpcListener != nil {
		serverRunner.GrpcListener = r.grpcListener
	}

	r.registerMetrics(opts, rawConfig, ds, poolName)

	setupLog.Info("EPP starting (file discovery mode)",
		"grpcPort", opts.GRPCPort,
		"pool", poolName,
		"namespace", namespace,
		"discoveryPlugin", disc.TypedName())

	isLeader := &atomic.Bool{}
	isLeader.Store(true)

	readinessCheckers := append(pluginReadinessCheckers(r.PluginHandle.GetAllPlugins()), extProcReadiness{serverRunner})
	if notificationMgr != nil {
		// As in Kubernetes mode, stay not ready until every source has processed its initial list.
		readinessCheckers = append(readinessCheckers, r.dlRuntime)
	}
	healthSrv := grpc.NewServer()
	healthPb.RegisterHealthServer(healthSrv, &healthServer{
		logger:                ctrl.Log.WithName("health"),
		datastore:             ds,
		isLeader:              isLeader,
		leaderElectionEnabled: false,
		supporters:            r.appProtocolSupporters(),
		readinessCheckers:     readinessCheckers,
	})

	// Before discovery adds endpoints, as dlRuntime.Start does in Kubernetes mode.
	if err := r.dlRuntime.StartPollingSources(r.servingCtx); err != nil {
		return err
	}

	g := newRunnableGroup()
	if opts.WatchConfigFile {
		g.Add("config-watcher", func(ctx context.Context) error {
			return r.runConfigWatcher(ctx, opts)
		})
	}
	g.Add("discovery", func(ctx context.Context) error {
		return disc.Start(ctx, fwkdl.NewDiscoveryNotifier(ds))
	})
	if runPeerDiscovery != nil {
		g.Add("peer-discovery", runPeerDiscovery)
	}
	if notificationMgr != nil {
		g.Add("notification-sources", notificationMgr.Start)
	}
	// epp-server and health wait for the discovery plugin's initial sync before
	// going live, so requests and probes never observe an empty datastore. See
	// EndpointDiscovery.Ready contract.
	g.Add("epp-server", func(ctx context.Context) error {
		select {
		case <-disc.Ready():
		case <-ctx.Done():
			return ctx.Err()
		}
		return serverRunner.AsRunnable(ctrl.Log.WithName("ext-proc")).Start(ctx)
	})
	g.Add("health", func(ctx context.Context) error {
		select {
		case <-disc.Ready():
		case <-ctx.Done():
			return ctx.Err()
		}
		if r.healthListener != nil {
			return runnable.NoLeaderElection(runnable.GRPCServerOnListener("health", healthSrv, r.healthListener)).Start(ctx)
		}
		return runnable.NoLeaderElection(runnable.GRPCServer("health", healthSrv, opts.GRPCHealthPort)).Start(ctx)
	})
	g.Add("metrics", func(ctx context.Context) error {
		var endpointsAPI http.Handler
		if opts.EnableEndpointsAPI {
			endpointsAPI = runserver.NewEndpointsAPIHandler(ds, func() bool {
				select {
				case <-disc.Ready():
					return true
				default:
					return false
				}
			})
		}
		return serveMetrics(ctx, opts.MetricsAddr(), opts.EnablePprof, r.PluginHandle, endpointsAPI)
	})
	// A canceled context is the normal shutdown. Any other error ends the
	// process with exit status 1 and is logged by runFileDiscovery. The error is
	// returned unwrapped so errors.Is still matches context.Canceled.
	return g.Run(ctx)
}

// runFileDiscovery runs the EPP in runModeNonK8s and logs the error it
// returns, so every failure of the mode is named in one place. A canceled
// context is the normal shutdown and stays unlogged. The mode serves every
// configured discovery plugin that needs no Kubernetes objects; file-discovery
// is the in-tree one.
func (r *Runner) runFileDiscovery(ctx context.Context, opts *runserver.Options, rawConfig *configapiv1.EndpointPickerConfig) error {
	err := r.runWithFileDiscovery(ctx, opts, rawConfig)
	if err != nil && !errors.Is(err, context.Canceled) {
		setupLog.Error(err, "File discovery mode failed")
	}
	return err
}

// metricsShutdownTimeout bounds graceful shutdown of the metrics server so a
// scraper holding a connection at process exit cannot block termination.
const metricsShutdownTimeout = 5 * time.Second

// serveMetrics starts a standalone Prometheus metrics HTTP server.
//
// EPP metrics are registered with controller-runtime's registry (see
// pkg/epp/metrics.Register), not the prometheus default registry. The handler
// must serve ctrlmetrics.Registry directly; promhttp.Handler() would expose only
// Go runtime/process metrics and silently omit every EPP metric.
// endpointsAPI is served at runserver.EndpointsAPIPath when non-nil.
func serveMetrics(ctx context.Context, addr string, enablePprof bool, plugins fwkplugin.HandlePlugins, endpointsAPI http.Handler) error {
	mux := http.NewServeMux()
	mux.Handle("/metrics", promhttp.HandlerFor(ctrlmetrics.Registry, promhttp.HandlerOpts{EnableOpenMetrics: true}))
	if enablePprof {
		for path, h := range profiling.PprofHandlers() {
			mux.Handle(path, h)
		}
	}
	mux.Handle(runserver.PluginStateDebugPath, runserver.NewPluginStateDebugHandler(plugins))
	if endpointsAPI != nil {
		mux.Handle(runserver.EndpointsAPIPath, endpointsAPI)
	}
	srv := &http.Server{Addr: addr, Handler: mux, ReadHeaderTimeout: 10 * time.Second}
	go func() {
		<-ctx.Done()
		shutdownCtx, cancel := context.WithTimeout(context.WithoutCancel(ctx), metricsShutdownTimeout)
		defer cancel()
		_ = srv.Shutdown(shutdownCtx)
	}()
	if err := srv.ListenAndServe(); err != nil && !errors.Is(err, http.ErrServerClosed) {
		return fmt.Errorf("metrics server: %w", err)
	}
	return nil
}

func toRawMap(cfg *configapiv1.EndpointPickerConfig) map[string]any {
	if cfg == nil {
		return nil
	}
	var rawMap map[string]any
	bytes, err := json.Marshal(cfg)
	if err != nil {
		return map[string]any{
			"error": fmt.Sprintf("failed to marshal raw config: %v", err),
		}
	}
	if err := json.Unmarshal(bytes, &rawMap); err != nil {
		return map[string]any{
			"error": fmt.Sprintf("failed to unmarshal raw config map: %v", err),
		}
	}
	return rawMap
}
