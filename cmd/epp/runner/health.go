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

package runner

import (
	"context"
	"fmt"
	"sync/atomic"

	extProcPb "github.com/envoyproxy/go-control-plane/envoy/service/ext_proc/v3"
	"github.com/go-logr/logr"
	"google.golang.org/grpc/codes"
	healthPb "google.golang.org/grpc/health/grpc_health_v1"
	"google.golang.org/grpc/status"

	logutil "github.com/llm-d/llm-d-router/pkg/common/observability/logging"
	"github.com/llm-d/llm-d-router/pkg/epp/datastore"
	"github.com/llm-d/llm-d-router/pkg/epp/engine"
	fwkplugin "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
)

type appProtocolSupporter = engine.AppProtocolSupporter

type healthServer struct {
	logger                logr.Logger
	engine                *engine.Engine
	datastore             datastore.Datastore
	isLeader              *atomic.Bool
	leaderElectionEnabled bool
	supporters            []appProtocolSupporter
	readinessCheckers     []fwkplugin.ReadinessChecker
	draining              *atomic.Bool // nil or false: not draining. Set on SIGTERM during graceful shutdown.
}

const (
	LivenessCheckService  = "liveness"
	ReadinessCheckService = "readiness"
)

func (s *healthServer) Check(ctx context.Context, in *healthPb.HealthCheckRequest) (*healthPb.HealthCheckResponse, error) {
	if s.leaderElectionEnabled && in.Service == LivenessCheckService {
		// Any pod that is running and can respond to this gRPC check is considered "live".
		// The datastore sync status should not affect liveness, only readiness.
		// This is to prevent the non-leader node from continuous restarts.
		// Liveness stays SERVING while draining so we are not restarted mid-drain.
		s.logger.V(logutil.TRACE).Info("gRPC liveness check serving", "service", in.Service)
		return &healthPb.HealthCheckResponse{Status: healthPb.HealthCheckResponse_SERVING}, nil
	}

	isLive, protocolMatches, pluginReadinessErr := s.evaluateHealth(in.Service)
	pluginsReady := pluginReadinessErr == nil
	// While draining (graceful shutdown), every non-liveness check reports
	// NOT_SERVING so Kubernetes removes the EPP from the Service endpoints, while
	// the ext_proc server keeps serving. Liveness stays SERVING to avoid a
	// restart mid-drain.
	draining := s.draining != nil && s.draining.Load()

	// Without leader election, named liveness still excludes plugin readiness.
	if !s.leaderElectionEnabled {
		notServingOnDrain := draining && in.Service != LivenessCheckService
		if !isLive || !protocolMatches || !pluginsReady || notServingOnDrain {
			s.logger.Error(pluginReadinessErr, "gRPC health check not serving (leader election disabled)", "service", in.Service, "isLive", isLive, "protocolMatches", protocolMatches, "pluginsReady", pluginsReady, "draining", draining)
			return &healthPb.HealthCheckResponse{Status: healthPb.HealthCheckResponse_NOT_SERVING}, nil
		}
		s.logger.V(logutil.TRACE).Info("gRPC health check serving (leader election disabled)", "service", in.Service)
		return &healthPb.HealthCheckResponse{Status: healthPb.HealthCheckResponse_SERVING}, nil
	}

	// When leader election is enabled, differentiate between liveness and readiness.
	// The service name in the request determines which check to perform.
	var checkName string
	var isPassing bool
	isLeader := s.isLeader.Load()

	switch in.Service {
	case ReadinessCheckService:
		checkName = "readiness"
		isPassing = isLive && isLeader && protocolMatches && pluginsReady && !draining
	case "": // Handle overall server health for load balancers that use an empty service name.
		checkName = "empty service name (considered as overall health)"
		// The overall health for a load balancer should reflect readiness to accept traffic,
		// which is true only for the leader pod that has synced its data.
		isPassing = isLive && isLeader && protocolMatches && pluginsReady && !draining
	case extProcPb.ExternalProcessor_ServiceDesc.ServiceName:
		// The main service is considered ready only on the leader.
		checkName = "ext_proc"
		isPassing = isLive && isLeader && protocolMatches && pluginsReady && !draining
	default:
		s.logger.Error(nil, "gRPC health check requested unknown service", "available-services", []string{LivenessCheckService, ReadinessCheckService, extProcPb.ExternalProcessor_ServiceDesc.ServiceName}, "requested-service", in.Service)
		return &healthPb.HealthCheckResponse{Status: healthPb.HealthCheckResponse_SERVICE_UNKNOWN}, nil
	}

	if !isPassing {
		if isLive && !isLeader && protocolMatches && pluginsReady && !draining {
			s.logger.V(logutil.TRACE).Info(fmt.Sprintf("gRPC %s check not serving", checkName), "service", in.Service)
		} else {
			s.logger.Error(pluginReadinessErr, fmt.Sprintf("gRPC %s check not serving", checkName), "service", in.Service, "isLive", isLive, "isLeader", isLeader, "pluginsReady", pluginsReady)
		}
		return &healthPb.HealthCheckResponse{Status: healthPb.HealthCheckResponse_NOT_SERVING}, nil
	}

	s.logger.V(logutil.TRACE).Info(fmt.Sprintf("gRPC %s check serving", checkName), "service", in.Service)
	return &healthPb.HealthCheckResponse{Status: healthPb.HealthCheckResponse_SERVING}, nil
}

func isReadinessService(service string) bool {
	return service == "" || service == ReadinessCheckService || service == extProcPb.ExternalProcessor_ServiceDesc.ServiceName
}

func (s *healthServer) evaluateHealth(service string) (isLive, protocolMatches bool, readinessErr error) {
	if s.engine != nil {
		if isReadinessService(service) {
			readinessErr = s.engine.Ready()
			if readinessErr == nil {
				readinessErr = engine.CheckPluginReadiness(s.readinessCheckers)
			}
			return true, true, readinessErr
		}
		if err := s.engine.CheckLiveness(); err != nil {
			return false, false, err
		}
		return true, true, nil
	}
	isLive = s.datastore.PoolHasSynced()
	protocolMatches = s.checkProtocolSupport(isLive)
	readinessErr = s.checkPluginReadiness(service)
	return isLive, protocolMatches, readinessErr
}

func (s *healthServer) checkPluginReadiness(service string) error {
	if !isReadinessService(service) {
		return nil
	}
	return engine.CheckPluginReadiness(s.readinessCheckers)
}

func (s *healthServer) checkProtocolSupport(isLive bool) bool {
	if !isLive {
		return true
	}
	return engine.CheckProtocolSupport(s.logger, s.datastore, s.supporters)
}

func (s *healthServer) List(ctx context.Context, _ *healthPb.HealthListRequest) (*healthPb.HealthListResponse, error) {
	statuses := make(map[string]*healthPb.HealthCheckResponse)

	services := []string{extProcPb.ExternalProcessor_ServiceDesc.ServiceName}
	if s.leaderElectionEnabled {
		services = append(services, LivenessCheckService, ReadinessCheckService)
	}

	for _, service := range services {
		resp, err := s.Check(ctx, &healthPb.HealthCheckRequest{Service: service})
		if err != nil {
			// Check can return an error for unknown services, but here we are iterating known services.
			// If another error occurs, we should probably return it.
			return nil, err
		}
		statuses[service] = resp
	}

	return &healthPb.HealthListResponse{
		Statuses: statuses,
	}, nil
}

func (s *healthServer) Watch(in *healthPb.HealthCheckRequest, srv healthPb.Health_WatchServer) error {
	return status.Error(codes.Unimplemented, "Watch is not implemented")
}
