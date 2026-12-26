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

package server

import (
	"crypto/tls"
	"math"
	"os"
	"path/filepath"
	"runtime/debug"
	"strings"
	"testing"
	"time"

	"github.com/google/go-cmp/cmp"
	"github.com/spf13/pflag"
	"github.com/stretchr/testify/require"
	ctrl "sigs.k8s.io/controller-runtime"

	metricsutil "github.com/llm-d/llm-d-router/pkg/common/observability/metrics"
)

const (
	testPoolName   = "test-pool"
	testConfigFile = "fake-config.yaml"
)

func TestRequestBodyMemoryLimitOption(t *testing.T) {
	for _, tc := range []struct {
		value   string
		want    int64
		wantErr bool
	}{
		{value: "128MiB", want: 128 << 20},
		{value: "0", wantErr: true},
		{value: "-1Mi", wantErr: true},
		{value: "invalid", wantErr: true},
		{value: "10Ei", wantErr: true},
	} {
		t.Run(tc.value, func(t *testing.T) {
			opts := NewOptions()
			flags := pflag.NewFlagSet("request-body-budget", pflag.ContinueOnError)
			opts.AddFlags(flags)
			require.NoError(t, flags.Parse([]string{"--request-body-memory-limit", tc.value}))
			err := opts.Complete()
			if err == nil {
				err = opts.Validate()
			}
			if tc.wantErr {
				require.ErrorContains(t, err, "request-body-memory-limit")
				return
			}
			require.NoError(t, err)
			require.Equal(t, tc.want, opts.RequestBodyMemoryLimit)
		})
	}
}

func TestRequestBodyMemoryLimitDefaultFromGOMEMLIMIT(t *testing.T) {
	prev := debug.SetMemoryLimit(-1)
	t.Cleanup(func() { debug.SetMemoryLimit(prev) })

	for _, tc := range []struct {
		name        string
		goMemLimit  int64
		wantBudget  int64
		wantMaxBody int
	}{
		{name: "unset falls back to 256MiB", goMemLimit: math.MaxInt64, wantBudget: 256 << 20, wantMaxBody: DefaultMaxRequestBodySize},
		{name: "512MiB pod clamps default max body to half budget", goMemLimit: 512 << 20, wantBudget: 32 << 20, wantMaxBody: 16 << 20},
		{name: "1GiB pod keeps 32MiB default max body", goMemLimit: 1 << 30, wantBudget: 64 << 20, wantMaxBody: DefaultMaxRequestBodySize},
		{name: "16GiB pod", goMemLimit: 16 << 30, wantBudget: 1 << 30, wantMaxBody: DefaultMaxRequestBodySize},
		{name: "128MiB pod clamps default max body", goMemLimit: 128 << 20, wantBudget: 8 << 20, wantMaxBody: 4 << 20},
		{name: "tiny GOMEMLIMIT keeps minimum 1 byte cap", goMemLimit: 16, wantBudget: 1, wantMaxBody: 1},
	} {
		t.Run(tc.name, func(t *testing.T) {
			debug.SetMemoryLimit(tc.goMemLimit)
			opts := NewOptions()
			require.Equal(t, tc.wantBudget, opts.RequestBodyMemoryLimit)
			require.Equal(t, tc.wantMaxBody, opts.MaxRequestBodySize)
		})
	}

	t.Run("explicit memory limit restores default max body after small GOMEMLIMIT", func(t *testing.T) {
		debug.SetMemoryLimit(128 << 20)
		opts := NewOptions()
		flags := pflag.NewFlagSet("override", pflag.ContinueOnError)
		opts.AddFlags(flags)
		require.NoError(t, flags.Parse([]string{"--request-body-memory-limit", "128MiB"}))
		require.NoError(t, opts.Complete())
		require.NoError(t, opts.Validate())
		require.EqualValues(t, 128<<20, opts.RequestBodyMemoryLimit)
		require.Equal(t, DefaultMaxRequestBodySize, opts.MaxRequestBodySize)
	})
}

func TestRequestBodyTimeoutOption(t *testing.T) {
	opts := NewOptions()
	require.Equal(t, DefaultRequestBodyTimeout, opts.RequestBodyTimeout)

	for _, tc := range []struct {
		value   string
		want    time.Duration
		wantErr bool
	}{
		{value: "5s", want: 5 * time.Second},
		{value: "0", want: 0},
		{value: "-1s", wantErr: true},
	} {
		t.Run(tc.value, func(t *testing.T) {
			opts := NewOptions()
			flags := pflag.NewFlagSet("request-body-timeout", pflag.ContinueOnError)
			opts.AddFlags(flags)
			require.NoError(t, flags.Parse([]string{"--request-body-timeout", tc.value}))
			require.NoError(t, opts.Complete())
			err := opts.Validate()
			if tc.wantErr {
				require.ErrorContains(t, err, "request-body-timeout")
				return
			}
			require.NoError(t, err)
			require.Equal(t, tc.want, opts.RequestBodyTimeout)
		})
	}
}

func TestGRPCReceiveWindows(t *testing.T) {
	for _, tc := range []struct {
		name       string
		bodyLimit  int64
		wantStream int32
		wantConn   int32
	}{
		{name: "tiny budget clamps to floor", bodyLimit: 512 << 10, wantStream: 256 << 10, wantConn: 256 << 10},
		{name: "512MiB pod (32MiB budget)", bodyLimit: 32 << 20, wantStream: 1 << 20, wantConn: 4 << 20},
		{name: "16GiB pod (1GiB budget)", bodyLimit: 1 << 30, wantStream: 1 << 20, wantConn: 16 << 20},
	} {
		t.Run(tc.name, func(t *testing.T) {
			gotStream, gotConn := grpcReceiveWindows(tc.bodyLimit)
			require.Equal(t, tc.wantStream, gotStream)
			require.Equal(t, tc.wantConn, gotConn)
		})
	}
}

func TestToolCallingTelemetryOption(t *testing.T) {
	opts := NewOptions()
	require.False(t, opts.EnableToolCallingTelemetry)
	fs := pflag.NewFlagSet(t.Name(), pflag.ContinueOnError)
	opts.AddFlags(fs)
	require.NoError(t, fs.Parse([]string{"--enable-tool-calling-telemetry"}))
	require.True(t, opts.EnableToolCallingTelemetry)
}

// The request ID returns to the client unless an operator turns it off, and the
// trace context only when one turns it on.
func TestCorrelationResponseHeaderOptions(t *testing.T) {
	opts := NewOptions()
	require.True(t, opts.EnableRequestIDResponseHeader)
	require.False(t, opts.EnableTraceparentResponseHeader)
	fs := pflag.NewFlagSet(t.Name(), pflag.ContinueOnError)
	opts.AddFlags(fs)
	require.NoError(t, fs.Parse([]string{
		"--enable-request-id-response-header=false",
		"--enable-traceparent-response-header",
	}))
	require.False(t, opts.EnableRequestIDResponseHeader)
	require.True(t, opts.EnableTraceparentResponseHeader)
}

func TestTraceBaggageKeysOption(t *testing.T) {
	opts := NewOptions()
	require.Empty(t, opts.TraceBaggageKeys)
	fs := pflag.NewFlagSet(t.Name(), pflag.ContinueOnError)
	opts.AddFlags(fs)
	require.NoError(t, fs.Parse([]string{"--trace-baggage-keys=workload.id,task.id"}))
	require.Equal(t, []string{"workload.id", "task.id"}, opts.TraceBaggageKeys)
}

// TestEndpointTargetPorts
func TestEndpointTargetPorts(t *testing.T) {
	tests := []struct {
		name          string
		fs            *pflag.FlagSet
		args          []string
		expectError   bool // expect validation error
		expectedPorts []int
	}{
		{
			name: "Valid multiple flags order check",
			args: []string{
				"--endpoint-target-ports", "8080",
				"--endpoint-target-ports", "9090",
				"--endpoint-target-ports", "80",
			},
			expectError:   false,
			expectedPorts: []int{8080, 9090, 80},
		},
		{
			name: "Valid comma separated list",
			args: []string{
				"--endpoint-target-ports", "8080,9090,80",
			},
			expectError:   false,
			expectedPorts: []int{8080, 9090, 80},
		},
		{
			name: "Handle duplicates order preservation",
			args: []string{
				"--endpoint-target-ports", "8080",
				"--endpoint-target-ports", "9090",
				"--endpoint-target-ports", "8080",
				"--endpoint-target-ports", "9090",
			},
			expectError:   false,
			expectedPorts: []int{8080, 9090},
		},
		{
			name: "Invalid negative port number",
			args: []string{
				"--endpoint-target-ports", "8080",
				"--endpoint-target-ports", "-1",
			},
			expectError:   true,
			expectedPorts: []int{8080, -1},
		},
		{
			name: "Invalid zero port",
			args: []string{
				"--endpoint-target-ports", "0",
			},
			expectError:   true,
			expectedPorts: []int{0},
		},
		{
			name: "Invalid over max port range",
			args: []string{
				"--endpoint-target-ports", "65536",
			},
			expectError:   true,
			expectedPorts: []int{65536},
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			tt.fs = pflag.NewFlagSet(tt.name, pflag.ContinueOnError)

			opts := NewOptions()
			opts.AddFlags(tt.fs)

			argv := make([]string, 0, 4+len(tt.args))
			argv = append(argv, "--endpoint-selector", "app=vllm", "--config-file", testConfigFile) // avoid an options validation error
			argv = append(argv, tt.args...)

			if err := tt.fs.Parse(argv); err != nil {
				t.Fatalf("Failed to parse flags: %v", err)
			}

			if err := opts.Complete(); err != nil {
				if !tt.expectError {
					t.Fatalf("Complete failed unexpectedly with error: %v", err)
				}
				return
			}

			err := opts.Validate()
			if tt.expectError {
				if err == nil {
					t.Fatalf("Expected a validation error but got none.")
				}
				return
			}

			if err != nil {
				t.Fatalf("Validate failed unexpectedly with error: %v", err)
			}

			if diff := cmp.Diff(tt.expectedPorts, opts.EndpointTargetPorts); diff != "" {
				t.Errorf("Resulting ports mismatch (-want +got):\n%s", diff)
			}
		})
	}
}

func TestGRPCFlags(t *testing.T) {
	tests := []struct {
		name                string
		args                []string
		expectedMaxRecvSize int
		expectedMaxSendSize int
		expectError         bool
	}{
		{
			name: "Valid flags (raw integers)",
			args: []string{
				"--grpc-max-recv-msg-size", "10485760",
				"--grpc-max-send-msg-size", "20971520",
			},
			expectedMaxRecvSize: 10485760,
			expectedMaxSendSize: 20971520,
		},
		{
			name: "Valid flags with units",
			args: []string{
				"--grpc-max-recv-msg-size", "10Mi",
				"--grpc-max-send-msg-size", "20M",
			},
			expectedMaxRecvSize: 10485760, // 10 * 1024 * 1024
			expectedMaxSendSize: 20000000, // 20 * 1000 * 1000
		},
		{
			name: "Valid flags with B suffix",
			args: []string{
				"--grpc-max-recv-msg-size", "10MiB",
				"--grpc-max-send-msg-size", "20MB",
			},
			expectedMaxRecvSize: 10485760,
			expectedMaxSendSize: 20000000,
		},
		{
			name:                "Defaults",
			args:                []string{},
			expectedMaxRecvSize: 0,
			expectedMaxSendSize: 0,
		},
		{
			name: "Invalid recv size unit",
			args: []string{
				"--grpc-max-recv-msg-size", "10invalid",
			},
			expectError: true,
		},
		{
			name: "Invalid send size unit",
			args: []string{
				"--grpc-max-send-msg-size", "abc",
			},
			expectError: true,
		},
		{
			name: "Negative recv size",
			args: []string{
				"--grpc-max-recv-msg-size", "-10Mi",
			},
			expectError: true,
		},
		{
			name: "Overflow recv size",
			args: []string{
				"--grpc-max-recv-msg-size", "10Ei",
			},
			expectError: true,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			fs := pflag.NewFlagSet(tt.name, pflag.ContinueOnError)
			opts := NewOptions()
			opts.AddFlags(fs)

			argv := make([]string, 0, 4+len(tt.args))
			argv = append(argv, "--pool-name", testPoolName, "--config-file", testConfigFile)
			argv = append(argv, tt.args...)

			if err := fs.Parse(argv); err != nil {
				t.Fatalf("Failed to parse flags: %v", err)
			}

			err := opts.Complete()
			if err == nil {
				err = opts.Validate()
			}

			if tt.expectError {
				if err == nil {
					t.Fatalf("Expected Complete() or Validate() to fail, but it succeeded")
				}
				return
			}
			if err != nil {
				t.Fatalf("Complete/Validate failed unexpectedly with error: %v", err)
			}

			if opts.GRPCMaxRecvMsgSize != tt.expectedMaxRecvSize {
				t.Errorf("GRPCMaxRecvMsgSize mismatch: got %v, want %v", opts.GRPCMaxRecvMsgSize, tt.expectedMaxRecvSize)
			}
			if opts.GRPCMaxSendMsgSize != tt.expectedMaxSendSize {
				t.Errorf("GRPCMaxSendMsgSize mismatch: got %v, want %v", opts.GRPCMaxSendMsgSize, tt.expectedMaxSendSize)
			}
		})
	}
}

func TestMaxRequestBodySizeFlag(t *testing.T) {
	prev := debug.SetMemoryLimit(math.MaxInt64)
	t.Cleanup(func() { debug.SetMemoryLimit(prev) })

	tests := []struct {
		name        string
		args        []string
		want        int
		expectError bool
	}{
		{name: "Default is 32MiB", want: DefaultMaxRequestBodySize},
		{name: "Zero disables cap", args: []string{"--max-request-body-size", "0"}, want: 0},
		{name: "Raw integer", args: []string{"--max-request-body-size", "1048576"}, want: 1048576},
		{name: "Binary unit with B suffix", args: []string{"--max-request-body-size", "64MiB"}, want: 64 << 20},
		{name: "Decimal unit", args: []string{"--max-request-body-size", "64M"}, want: 64000000},
		{name: "Exceeds memory limit", args: []string{"--max-request-body-size", "128MiB", "--request-body-memory-limit", "64MiB"}, expectError: true},
		{name: "Explicit max body up to memory limit", args: []string{"--max-request-body-size", "16MiB", "--request-body-memory-limit", "16MiB"}, want: 16 << 20},
		{name: "Small memory limit clamps default max body to half", args: []string{"--request-body-memory-limit", "16MiB"}, want: 8 << 20},
		{name: "Large grpc receive size works with default budget", args: []string{"--grpc-max-recv-msg-size", "200MiB"}, want: DefaultMaxRequestBodySize},
		{name: "Invalid unit", args: []string{"--max-request-body-size", "64invalid"}, expectError: true},
		{name: "Negative", args: []string{"--max-request-body-size", "-1Mi"}, expectError: true},
		{name: "Overflow", args: []string{"--max-request-body-size", "10Ei"}, expectError: true},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			fs := pflag.NewFlagSet(tt.name, pflag.ContinueOnError)
			opts := NewOptions()
			opts.AddFlags(fs)

			argv := append([]string{"--pool-name", testPoolName, "--config-file", testConfigFile}, tt.args...)
			if err := fs.Parse(argv); err != nil {
				t.Fatalf("Failed to parse flags: %v", err)
			}

			err := opts.Complete()
			if err == nil {
				err = opts.Validate()
			}
			if tt.expectError {
				if err == nil {
					t.Fatalf("Expected Complete() or Validate() to fail, but it succeeded")
				}
				return
			}
			if err != nil {
				t.Fatalf("Complete/Validate failed unexpectedly with error: %v", err)
			}
			if opts.MaxRequestBodySize != tt.want {
				t.Errorf("MaxRequestBodySize mismatch: got %v, want %v", opts.MaxRequestBodySize, tt.want)
			}
		})
	}
}

// TestPortFlags exercises --grpc-port, --metrics-port, and --grpc-health-port
// as uint16-backed flags: defaults, valid values including the boundary
// 65535, and rejection of values outside the uint16 range at parse time.
func TestPortFlags(t *testing.T) {
	tests := []struct {
		name               string
		args               []string
		expectParseError   bool
		expectedGRPCPort   uint16
		expectedMetricsPrt uint16
		expectedHealthPort uint16
	}{
		{
			name:               "defaults",
			args:               []string{},
			expectedGRPCPort:   DefaultGrpcPort,
			expectedMetricsPrt: 9090,
			expectedHealthPort: 9003,
		},
		{
			name: "valid explicit values",
			args: []string{
				"--grpc-port", "8080",
				"--metrics-port", "8081",
				"--grpc-health-port", "8082",
			},
			expectedGRPCPort:   8080,
			expectedMetricsPrt: 8081,
			expectedHealthPort: 8082,
		},
		{
			name:               "max uint16 boundary",
			args:               []string{"--grpc-port", "65535"},
			expectedGRPCPort:   65535,
			expectedMetricsPrt: 9090,
			expectedHealthPort: 9003,
		},
		{
			name:             "value over uint16 range is rejected at parse time",
			args:             []string{"--grpc-port", "65536"},
			expectParseError: true,
		},
		{
			name:             "negative value is rejected at parse time",
			args:             []string{"--metrics-port", "-1"},
			expectParseError: true,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			fs := pflag.NewFlagSet(tt.name, pflag.ContinueOnError)
			opts := NewOptions()
			opts.AddFlags(fs)

			argv := append([]string{"--pool-name", testPoolName, "--config-file", testConfigFile}, tt.args...)
			err := fs.Parse(argv)

			if tt.expectParseError {
				require.Error(t, err, "expected flag parsing to fail")
				return
			}
			require.NoError(t, err, "flag parsing failed unexpectedly")

			require.Equal(t, tt.expectedGRPCPort, opts.GRPCPort)
			require.Equal(t, tt.expectedMetricsPrt, opts.MetricsPort)
			require.Equal(t, tt.expectedHealthPort, opts.GRPCHealthPort)
		})
	}
}

func TestMetricsBindAddressFlag(t *testing.T) {
	tests := []struct {
		name         string
		args         []string
		expectedAddr string
	}{
		{name: "default", args: []string{}, expectedAddr: ":9090"},
		{name: "ipv4_loopback", args: []string{"--metrics-bind-address", "127.0.0.1"}, expectedAddr: "127.0.0.1:9090"},
		{name: "ipv6_loopback", args: []string{"--metrics-bind-address", "::1"}, expectedAddr: "[::1]:9090"},
		{name: "unspecified_ipv4", args: []string{"--metrics-bind-address", "0.0.0.0"}, expectedAddr: "0.0.0.0:9090"},
		{name: "ipv6_link_local_with_zone", args: []string{"--metrics-bind-address", "fe80::1%eth0"}, expectedAddr: "[fe80::1%eth0]:9090"},
		{name: "ephemeral_metrics_port", args: []string{"--metrics-bind-address", "127.0.0.1", "--metrics-port", "0"}, expectedAddr: "127.0.0.1:0"},
		{name: "explicit_empty", args: []string{"--metrics-bind-address", ""}, expectedAddr: ":9090"},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			opts := parseMetricsBindAddressFlags(t, tt.args)
			require.NoError(t, opts.Validate())
			require.Equal(t, tt.expectedAddr, opts.MetricsAddr())
		})
	}
}

func TestMetricsBindAddressFlagRejectsNonIP(t *testing.T) {
	tests := []struct {
		name  string
		value string
	}{
		{name: "hostname", value: "localhost"},
		{name: "bracketed_ipv6", value: "[::1]"},
		{name: "host_port", value: "127.0.0.1:9090"},
		{name: "cidr", value: "127.0.0.0/8"},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			opts := parseMetricsBindAddressFlags(t, []string{"--metrics-bind-address", tt.value})
			require.ErrorContains(t, opts.Validate(), "metrics-bind-address")
		})
	}
}

func parseMetricsBindAddressFlags(t *testing.T, args []string) *Options {
	t.Helper()
	fs := pflag.NewFlagSet(t.Name(), pflag.ContinueOnError)
	opts := NewOptions()
	opts.AddFlags(fs)
	argv := append([]string{"--pool-name", testPoolName, "--config-file", testConfigFile}, args...)
	require.NoError(t, fs.Parse(argv), "flag parsing failed unexpectedly")
	return opts
}

func TestValidateDirectValues(t *testing.T) {
	opts := NewOptions()
	opts.PoolName = testPoolName // bypass other validations
	opts.GRPCMaxRecvMsgSize = -5
	if err := opts.Validate(); err == nil {
		t.Errorf("Expected Validate() to fail for negative GRPCMaxRecvMsgSize, but it succeeded")
	}

	opts = NewOptions()
	opts.PoolName = testPoolName
	opts.GRPCMaxSendMsgSize = -5
	if err := opts.Validate(); err == nil {
		t.Errorf("Expected Validate() to fail for negative GRPCMaxSendMsgSize, but it succeeded")
	}

	opts = NewOptions()
	opts.PoolName = testPoolName
	opts.FairnessIDMetricLabelLimit = -1
	if err := opts.Validate(); err == nil {
		t.Errorf("Expected Validate() to fail for negative FairnessIDMetricLabelLimit, but it succeeded")
	}

	opts = NewOptions()
	opts.AddFlags(pflag.NewFlagSet("test", pflag.ContinueOnError))
	opts.PoolName = testPoolName
	opts.FairnessIDMetricLabelLimit = 0
	if err := opts.Validate(); err != nil {
		t.Errorf("Expected Validate() to allow a zero FairnessIDMetricLabelLimit, got %v", err)
	}
}

func TestFairnessIDMetricLabelLimitDefault(t *testing.T) {
	if got := NewOptions().FairnessIDMetricLabelLimit; got != metricsutil.DefaultFairnessIDLabelLimit {
		t.Errorf("default FairnessIDMetricLabelLimit: got %d, want %d", got, metricsutil.DefaultFairnessIDLabelLimit)
	}
}

func TestValidateRefreshMetricsIntervalFloor(t *testing.T) {
	opts := NewOptions()
	opts.AddFlags(pflag.NewFlagSet("test", pflag.ContinueOnError))
	opts.PoolName = testPoolName
	opts.RefreshMetricsInterval = 10 * time.Millisecond
	if err := opts.Validate(); err != nil {
		t.Fatalf("Expected Validate() to clamp, not fail: %v", err)
	}
	if opts.RefreshMetricsInterval != MinRefreshMetricsInterval {
		t.Errorf("Expected RefreshMetricsInterval to be clamped to %s, got %s",
			MinRefreshMetricsInterval, opts.RefreshMetricsInterval)
	}

	opts = NewOptions()
	opts.AddFlags(pflag.NewFlagSet("test", pflag.ContinueOnError))
	opts.PoolName = testPoolName
	opts.RefreshMetricsInterval = 50 * time.Millisecond
	if err := opts.Validate(); err != nil {
		t.Errorf("Expected Validate() to pass for RefreshMetricsInterval of 50ms, got %v", err)
	}
}

func TestPprofProfileRateFlags(t *testing.T) {
	tests := []struct {
		name              string
		args              []string
		wantMutexFraction int
		wantBlockRate     int
	}{
		{name: "defaults"},
		{name: "explicit_zero", args: []string{"--pprof-mutex-profile-fraction=0", "--pprof-block-profile-rate=0"}},
		{name: "mutex_only", args: []string{"--pprof-mutex-profile-fraction=100"}, wantMutexFraction: 100},
		{name: "block_only", args: []string{"--pprof-block-profile-rate=10000"}, wantBlockRate: 10000},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			opts := parsePprofFlags(t, tt.args)
			if err := opts.Validate(); err != nil {
				t.Fatalf("Validate() = %v, want nil", err)
			}
			if opts.PprofMutexProfileFraction != tt.wantMutexFraction {
				t.Errorf("PprofMutexProfileFraction = %d, want %d", opts.PprofMutexProfileFraction, tt.wantMutexFraction)
			}
			if opts.PprofBlockProfileRate != tt.wantBlockRate {
				t.Errorf("PprofBlockProfileRate = %d, want %d", opts.PprofBlockProfileRate, tt.wantBlockRate)
			}
		})
	}
}

func TestPprofProfileRateFlagsRejectNegative(t *testing.T) {
	for _, flag := range []string{"pprof-mutex-profile-fraction", "pprof-block-profile-rate"} {
		t.Run(flag, func(t *testing.T) {
			err := parsePprofFlags(t, []string{"--" + flag + "=-1"}).Validate()
			if err == nil || !strings.Contains(err.Error(), flag) {
				t.Errorf("Validate() = %v, want an error naming %q", err, flag)
			}
		})
	}
}

func parsePprofFlags(t *testing.T, args []string) *Options {
	t.Helper()
	opts := NewOptions()
	opts.PoolName = testPoolName
	fs := pflag.NewFlagSet(t.Name(), pflag.ContinueOnError)
	opts.AddFlags(fs)
	if err := fs.Parse(args); err != nil {
		t.Fatalf("Parse(%v) = %v", args, err)
	}
	return opts
}

func TestValidateMetricsTimingFlags(t *testing.T) {
	opts := NewOptions()
	opts.AddFlags(pflag.NewFlagSet("test", pflag.ContinueOnError))
	opts.PoolName = testPoolName
	opts.RefreshPrometheusMetricsInterval = 0
	if err := opts.Validate(); err == nil {
		t.Errorf("Expected Validate() to fail for zero RefreshPrometheusMetricsInterval, but it succeeded")
	} else if !strings.Contains(err.Error(), "refresh-prometheus-metrics-interval") {
		t.Errorf("Expected error to reference the flag, got: %v", err)
	}

	opts = NewOptions()
	opts.AddFlags(pflag.NewFlagSet("test", pflag.ContinueOnError))
	opts.PoolName = testPoolName
	opts.RefreshPrometheusMetricsInterval = -time.Second
	if err := opts.Validate(); err == nil {
		t.Errorf("Expected Validate() to fail for negative RefreshPrometheusMetricsInterval, but it succeeded")
	}

	opts = NewOptions()
	opts.AddFlags(pflag.NewFlagSet("test", pflag.ContinueOnError))
	opts.PoolName = testPoolName
	opts.MetricsStalenessThreshold = 0
	if err := opts.Validate(); err == nil {
		t.Errorf("Expected Validate() to fail for zero MetricsStalenessThreshold, but it succeeded")
	} else if !strings.Contains(err.Error(), "metrics-staleness-threshold") {
		t.Errorf("Expected error to reference the flag, got: %v", err)
	}

	opts = NewOptions()
	opts.AddFlags(pflag.NewFlagSet("test", pflag.ContinueOnError))
	opts.PoolName = testPoolName
	opts.MetricsStalenessThreshold = -5 * time.Second
	if err := opts.Validate(); err == nil {
		t.Errorf("Expected Validate() to fail for negative MetricsStalenessThreshold, but it succeeded")
	}

	opts = NewOptions()
	opts.AddFlags(pflag.NewFlagSet("test", pflag.ContinueOnError))
	opts.PoolName = testPoolName
	if err := opts.Validate(); err != nil {
		t.Errorf("Expected Validate() to pass for default timing values, got: %v", err)
	}
}

func TestDrainTimeoutFlag(t *testing.T) {
	// Defaults to DefaultDrainTimeout.
	def := NewOptions()
	def.AddFlags(pflag.NewFlagSet("default", pflag.ContinueOnError))
	if def.DrainTimeout != DefaultDrainTimeout {
		t.Errorf("DrainTimeout default = %v, want %v", def.DrainTimeout, DefaultDrainTimeout)
	}

	// The flag parses a duration.
	opts := NewOptions()
	fs := pflag.NewFlagSet("set", pflag.ContinueOnError)
	opts.AddFlags(fs)
	if err := fs.Parse([]string{"--drain-timeout=30s"}); err != nil {
		t.Fatalf("Parse() failed: %v", err)
	}
	if opts.DrainTimeout != 30*time.Second {
		t.Errorf("DrainTimeout = %v, want 30s", opts.DrainTimeout)
	}
}

func TestValidateConfigFlagsMutuallyExclusive(t *testing.T) {
	opts := NewOptions()
	opts.PoolName = "config-flags-pool" // bypass the pool/selector validation
	opts.ConfigFile = testConfigFile
	opts.ConfigText = "fake: config"

	err := opts.Validate()
	if err == nil {
		t.Fatalf("Expected Validate() to fail when both config flags are set, but it succeeded")
	}
	for _, want := range []string{"config-file", "config-text"} {
		if !strings.Contains(err.Error(), want) {
			t.Errorf("Validate() error must reference the %q flag, got: %v", want, err)
		}
	}
}

func TestValidateWithoutPoolNameOrEndpointSelector(t *testing.T) {
	opts := NewOptions()
	opts.AddFlags(pflag.NewFlagSet("pool-selector", pflag.ContinueOnError))
	opts.ConfigFile = testConfigFile
	require.NoError(t, opts.Validate(), "file discovery runs without pool-name or endpoint-selector")
}

func TestValidateWatchConfigFile(t *testing.T) {
	tests := []struct {
		name       string
		configFile string
		configText string
		wantErr    bool
	}{
		{name: "config file", configFile: testConfigFile},
		{name: "missing config file", wantErr: true},
		{name: "config text", configText: "fake: config", wantErr: true},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			opts := NewOptions()
			opts.AddFlags(pflag.NewFlagSet(tt.name, pflag.ContinueOnError))
			opts.PoolName = testPoolName
			opts.ConfigFile = tt.configFile
			opts.ConfigText = tt.configText
			opts.WatchConfigFile = true
			err := opts.Validate()
			if tt.wantErr {
				require.Error(t, err)
				require.Contains(t, err.Error(), "watch-config-file")
				return
			}
			require.NoError(t, err)
		})
	}
}

func TestMetricsMTLSFlags(t *testing.T) {
	fs := pflag.NewFlagSet("metrics-mtls", pflag.ContinueOnError)
	opts := NewOptions()
	opts.AddFlags(fs)
	require.NoError(t, fs.Parse([]string{
		"--pool-name", testPoolName, "--config-file", testConfigFile,
		"--metrics-cert-dir", "/etc/epp-tls",
		"--metrics-client-ca-file", "/etc/epp-ca/ca.crt",
	}))
	require.Equal(t, "/etc/epp-tls", opts.MetricsCertDir)
	require.Equal(t, "/etc/epp-ca/ca.crt", opts.MetricsClientCAFile)
}

func TestValidateMetricsMTLS(t *testing.T) {
	tests := []struct {
		name         string
		clientCA     string
		certDir      string
		endpointAuth bool
		wantErr      error
	}{
		{name: "neither set"},
		{name: "endpoint auth only", endpointAuth: true},
		{name: "mTLS (cert dir + client CA)", clientCA: "ca.crt", certDir: "tls"},
		{name: "cert dir + endpoint auth", certDir: "tls", endpointAuth: true},
		{name: "cert dir + client CA + auth", clientCA: "ca.crt", certDir: "tls", endpointAuth: true},
		{name: "cert dir only, no auth (fail-open)", certDir: "tls", wantErr: errMetricsTLSWithoutAuth},
		{name: "client CA without cert dir", clientCA: "ca.crt", wantErr: errMetricsClientCARequiresCertDir},
		{name: "client CA without cert dir, auth on", clientCA: "ca.crt", endpointAuth: true, wantErr: errMetricsClientCARequiresCertDir},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			opts := NewOptions()
			opts.AddFlags(pflag.NewFlagSet(tc.name, pflag.ContinueOnError))
			opts.PoolName = testPoolName
			opts.MetricsClientCAFile = tc.clientCA
			opts.MetricsCertDir = tc.certDir
			opts.MetricsEndpointAuth = tc.endpointAuth
			err := opts.Validate()
			if tc.wantErr == nil {
				require.NoError(t, err)
				return
			}
			require.ErrorIs(t, err, tc.wantErr)
		})
	}
}

func TestValidateSchedulingCaptureAuth(t *testing.T) {
	tests := []struct {
		name         string
		capture      bool
		endpointAuth bool
		mTLS         bool
		wantErr      error
	}{
		{name: "capture_with_endpoint_auth", capture: true, endpointAuth: true},
		{name: "capture_without_auth", capture: true, wantErr: errSchedulingCaptureWithoutAuth},
		{name: "capture_with_mtls_only", capture: true, mTLS: true, wantErr: errSchedulingCaptureWithoutAuth},
		{name: "no_capture_and_no_auth"},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			opts := NewOptions()
			opts.AddFlags(pflag.NewFlagSet(tc.name, pflag.ContinueOnError))
			opts.PoolName = testPoolName
			opts.EnableSchedulingCapture = tc.capture
			opts.MetricsEndpointAuth = tc.endpointAuth
			if tc.mTLS {
				opts.MetricsCertDir = "tls"
				opts.MetricsClientCAFile = "ca.crt"
			}
			require.ErrorIs(t, opts.Validate(), tc.wantErr)
		})
	}
}

func TestValidateSessionsAPIAuth(t *testing.T) {
	tests := []struct {
		name         string
		sessionsAPI  bool
		endpointAuth bool
		mTLS         bool
		wantErr      error
	}{
		{name: "sessions_api_with_endpoint_auth", sessionsAPI: true, endpointAuth: true},
		{name: "sessions_api_without_auth", sessionsAPI: true, wantErr: errSessionsAPIWithoutAuth},
		{name: "sessions_api_with_mtls_only", sessionsAPI: true, mTLS: true, wantErr: errSessionsAPIWithoutAuth},
		{name: "no_sessions_api_and_no_auth"},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			opts := NewOptions()
			opts.AddFlags(pflag.NewFlagSet(tc.name, pflag.ContinueOnError))
			opts.PoolName = testPoolName
			opts.EnableSessionsAPI = tc.sessionsAPI
			opts.MetricsEndpointAuth = tc.endpointAuth
			if tc.mTLS {
				opts.MetricsCertDir = "tls"
				opts.MetricsClientCAFile = "ca.crt"
			}
			require.ErrorIs(t, opts.Validate(), tc.wantErr)
		})
	}
}

// The serving-listener client CA mirrors the metrics one: it is only
// meaningful with TLS on, and Complete parses it so a bad file fails startup.
func TestClientCAFile(t *testing.T) {
	validCA := writeCAFile(t)
	badPEM := filepath.Join(t.TempDir(), "bad.crt")
	require.NoError(t, os.WriteFile(badPEM, []byte("not a pem"), 0o600))

	t.Run("flag", func(t *testing.T) {
		opts := NewOptions()
		fs := pflag.NewFlagSet("flag", pflag.ContinueOnError)
		opts.AddFlags(fs)
		require.NoError(t, fs.Parse([]string{"--pool-name", testPoolName, "--client-ca-file", validCA}))
		require.Equal(t, validCA, opts.ClientCAFile)
	})

	t.Run("requires secure serving", func(t *testing.T) {
		opts := NewOptions()
		opts.AddFlags(pflag.NewFlagSet("validate", pflag.ContinueOnError))
		opts.PoolName = testPoolName
		opts.ClientCAFile = validCA
		opts.SecureServing = false
		require.ErrorIs(t, opts.Validate(), errClientCARequiresSecureServing)
		opts.SecureServing = true
		require.NoError(t, opts.Validate())
	})

	t.Run("complete", func(t *testing.T) {
		for _, tc := range []struct {
			name    string
			path    string
			wantErr error
		}{
			{name: "valid CA", path: validCA},
			{name: "missing file", path: filepath.Join(t.TempDir(), "missing.crt"), wantErr: errReadClientCA},
			{name: "not a certificate", path: badPEM, wantErr: errNoValidClientCA},
		} {
			t.Run(tc.name, func(t *testing.T) {
				opts := NewOptions()
				opts.AddFlags(pflag.NewFlagSet(tc.name, pflag.ContinueOnError))
				opts.ClientCAFile = tc.path
				err := opts.Complete()
				if tc.wantErr != nil {
					require.ErrorIs(t, err, tc.wantErr)
					require.Nil(t, opts.ClientCAPool())
					return
				}
				require.NoError(t, err)
				require.NotNil(t, opts.ClientCAPool())
			})
		}
		empty := NewOptions()
		empty.AddFlags(pflag.NewFlagSet("empty", pflag.ContinueOnError))
		require.NoError(t, empty.Complete())
		require.Nil(t, empty.ClientCAPool(), "no flag means no client certificate requirement")
	})
}

func TestCompleteMetricsCertFiles(t *testing.T) {
	dir := t.TempDir()

	missing := NewOptions()
	missing.AddFlags(pflag.NewFlagSet("missing", pflag.ContinueOnError))
	missing.MetricsCertDir = dir
	require.ErrorIs(t, missing.Complete(), errMetricsCertUnreadable)

	// tls.crt present but tls.key still missing: partial cert must fail.
	require.NoError(t, os.WriteFile(filepath.Join(dir, "tls.crt"), []byte("x"), 0o600))
	partial := NewOptions()
	partial.AddFlags(pflag.NewFlagSet("partial", pflag.ContinueOnError))
	partial.MetricsCertDir = dir
	require.ErrorIs(t, partial.Complete(), errMetricsCertUnreadable)

	require.NoError(t, os.WriteFile(filepath.Join(dir, "tls.key"), []byte("x"), 0o600))

	present := NewOptions()
	present.AddFlags(pflag.NewFlagSet("present", pflag.ContinueOnError))
	present.MetricsCertDir = dir
	require.NoError(t, present.Complete())
}

func TestTLSMinVersionFlag(t *testing.T) {
	tests := []struct {
		name            string
		args            []string
		wantVersion     uint16
		wantErrContains string
	}{
		{
			name:        "VersionTLS12",
			args:        []string{"--tls-min-version", "VersionTLS12"},
			wantVersion: tls.VersionTLS12,
		},
		{
			name:        "VersionTLS13",
			args:        []string{"--tls-min-version", "VersionTLS13"},
			wantVersion: tls.VersionTLS13,
		},
		{
			name:        "not set",
			args:        []string{},
			wantVersion: 0,
		},
		{
			name:            "TLS1.2",
			args:            []string{"--tls-min-version", "TLS1.2"},
			wantErrContains: "unknown TLS version",
		},
		{
			name:            "lowercase versiontls12",
			args:            []string{"--tls-min-version", "versiontls12"},
			wantErrContains: "unknown TLS version",
		},
		{
			name:            "VersionTLS10",
			args:            []string{"--tls-min-version", "VersionTLS10"},
			wantErrContains: "below the TLS 1.2 minimum",
		},
		{
			name:            "VersionTLS11",
			args:            []string{"--tls-min-version", "VersionTLS11"},
			wantErrContains: "below the TLS 1.2 minimum",
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			fs := pflag.NewFlagSet(tt.name, pflag.ContinueOnError)
			opts := NewOptions()
			opts.AddFlags(fs)

			argv := append([]string{"--pool-name", testPoolName, "--config-file", testConfigFile}, tt.args...)
			require.NoError(t, fs.Parse(argv))

			err := opts.Complete()
			if tt.wantErrContains != "" {
				require.ErrorContains(t, err, tt.wantErrContains)
				return
			}
			require.NoError(t, err)
			require.Equal(t, tt.wantVersion, opts.TLSMinVersionValue())
		})
	}
}

func TestTLSCipherSuitesFlag(t *testing.T) {
	tests := []struct {
		name            string
		args            []string
		wantSuites      []uint16
		wantErrContains string
	}{
		{
			name: "single cipher",
			args: []string{"--tls-cipher-suites", "TLS_ECDHE_RSA_WITH_AES_128_GCM_SHA256"},
			wantSuites: []uint16{
				tls.TLS_ECDHE_RSA_WITH_AES_128_GCM_SHA256,
			},
		},
		{
			name: "multiple ciphers",
			args: []string{"--tls-cipher-suites", "TLS_ECDHE_RSA_WITH_AES_128_GCM_SHA256,TLS_ECDHE_RSA_WITH_AES_256_GCM_SHA384"},
			wantSuites: []uint16{
				tls.TLS_ECDHE_RSA_WITH_AES_128_GCM_SHA256,
				tls.TLS_ECDHE_RSA_WITH_AES_256_GCM_SHA384,
			},
		},
		{
			name:       "leading space",
			args:       []string{"--tls-cipher-suites", " TLS_ECDHE_RSA_WITH_AES_128_GCM_SHA256"},
			wantSuites: []uint16{tls.TLS_ECDHE_RSA_WITH_AES_128_GCM_SHA256},
		},
		{
			name: "space after comma",
			args: []string{"--tls-cipher-suites", "TLS_ECDHE_RSA_WITH_AES_128_GCM_SHA256, TLS_ECDHE_RSA_WITH_AES_256_GCM_SHA384"},
			wantSuites: []uint16{
				tls.TLS_ECDHE_RSA_WITH_AES_128_GCM_SHA256,
				tls.TLS_ECDHE_RSA_WITH_AES_256_GCM_SHA384,
			},
		},
		{
			name:       "trailing comma",
			args:       []string{"--tls-cipher-suites", "TLS_ECDHE_RSA_WITH_AES_128_GCM_SHA256,"},
			wantSuites: []uint16{tls.TLS_ECDHE_RSA_WITH_AES_128_GCM_SHA256},
		},
		{
			// Stays nil so tls.Config falls back to its defaults; a non-nil empty slice would disable every TLS 1.2 suite.
			name:       "only empty elements",
			args:       []string{"--tls-cipher-suites=,"},
			wantSuites: nil,
		},
		{
			name:       "not set",
			args:       []string{},
			wantSuites: nil,
		},
		{
			name:       "legacy CHACHA20 alias",
			args:       []string{"--tls-cipher-suites", "TLS_ECDHE_RSA_WITH_CHACHA20_POLY1305"},
			wantSuites: []uint16{tls.TLS_ECDHE_RSA_WITH_CHACHA20_POLY1305_SHA256},
		},
		{
			name:            "unknown cipher",
			args:            []string{"--tls-cipher-suites", "FAKE_CIPHER_SUITE"},
			wantErrContains: "invalid tls-cipher-suites: Cipher suite FAKE_CIPHER_SUITE not supported or doesn't exist",
		},
		{
			name:            "insecure cipher",
			args:            []string{"--tls-cipher-suites", "TLS_RSA_WITH_RC4_128_SHA"},
			wantErrContains: `invalid tls-cipher-suites: insecure cipher suite "TLS_RSA_WITH_RC4_128_SHA"`,
		},
		{
			name:            "insecure cipher among secure ones",
			args:            []string{"--tls-cipher-suites", "TLS_ECDHE_RSA_WITH_AES_128_GCM_SHA256,TLS_ECDHE_RSA_WITH_AES_128_CBC_SHA256"},
			wantErrContains: `invalid tls-cipher-suites: insecure cipher suite "TLS_ECDHE_RSA_WITH_AES_128_CBC_SHA256"`,
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			fs := pflag.NewFlagSet(tt.name, pflag.ContinueOnError)
			opts := NewOptions()
			opts.AddFlags(fs)

			argv := append([]string{"--pool-name", testPoolName, "--config-file", testConfigFile}, tt.args...)
			require.NoError(t, fs.Parse(argv))

			err := opts.Complete()
			if tt.wantErrContains != "" {
				require.ErrorContains(t, err, tt.wantErrContains)
				return
			}
			require.NoError(t, err)
			require.Equal(t, tt.wantSuites, opts.TLSCipherSuiteValues())
		})
	}
}

func TestValidatePoolGroupFlag(t *testing.T) {
	opts := NewOptions()
	opts.AddFlags(pflag.NewFlagSet("test", pflag.ContinueOnError))
	opts.PoolName = testPoolName
	opts.PoolGroup = "inference.networking.k8s.io/v1"
	if err := opts.Validate(); err == nil {
		t.Errorf("Expected Validate() to fail for PoolGroup %q recommended by the flag help text, but it succeeded", opts.PoolGroup)
	} else if !strings.Contains(err.Error(), "pool-group") {
		t.Errorf("Expected error to reference the flag, got: %v", err)
	}

	opts = NewOptions()
	opts.AddFlags(pflag.NewFlagSet("test", pflag.ContinueOnError))
	opts.PoolName = testPoolName
	opts.PoolGroup = ""
	if err := opts.Validate(); err == nil {
		t.Errorf("Expected Validate() to fail for empty PoolGroup, but it succeeded")
	}

	opts = NewOptions()
	opts.AddFlags(pflag.NewFlagSet("test", pflag.ContinueOnError))
	opts.PoolName = testPoolName
	opts.PoolGroup = "inference.networking.x-k8s.io"
	if err := opts.Validate(); err == nil {
		t.Errorf("Expected Validate() to reject the inference.networking.x-k8s.io PoolGroup, but it succeeded")
	}

	opts = NewOptions()
	opts.AddFlags(pflag.NewFlagSet("test", pflag.ContinueOnError))
	opts.PoolName = testPoolName
	if err := opts.Validate(); err != nil {
		t.Errorf("Expected Validate() to accept the default PoolGroup, got: %v", err)
	}
}

// TestLeaderElectionFlags covers the lease name and timing flags: defaults, explicit values, the
// validation that mirrors client-go's leader elector, and the manager option override.
func TestLeaderElectionFlags(t *testing.T) {
	tests := []struct {
		name          string
		args          []string
		wantLeaseName string
		wantDuration  time.Duration
		wantRenew     time.Duration
		wantRetry     time.Duration
		expectError   bool
	}{
		{
			name:         "defaults",
			args:         []string{"--ha-enable-leader-election"},
			wantDuration: DefaultLeaseDuration,
			wantRenew:    DefaultRenewDeadline,
			wantRetry:    DefaultRetryPeriod,
		},
		{
			name: "explicit values",
			args: []string{
				"--ha-enable-leader-election", "--ha-lease-name", "epp-replacement",
				"--ha-lease-duration", "40s", "--ha-renew-deadline", "30s", "--ha-retry-period", "3s",
			},
			wantLeaseName: "epp-replacement",
			wantDuration:  40 * time.Second,
			wantRenew:     30 * time.Second,
			wantRetry:     3 * time.Second,
		},
		{
			name:        "renew deadline not shorter than lease duration",
			args:        []string{"--ha-enable-leader-election", "--ha-lease-duration", "30s", "--ha-renew-deadline", "30s"},
			expectError: true,
		},
		{
			name:        "renew deadline within the retry jitter",
			args:        []string{"--ha-enable-leader-election", "--ha-renew-deadline", "2s", "--ha-retry-period", "2s"},
			expectError: true,
		},
		{
			name:        "non-positive retry period",
			args:        []string{"--ha-enable-leader-election", "--ha-retry-period", "0s"},
			expectError: true,
		},
		{
			name:         "timings are not validated without leader election",
			args:         []string{"--ha-lease-duration", "5s", "--ha-renew-deadline", "30s"},
			wantDuration: 5 * time.Second,
			wantRenew:    30 * time.Second,
			wantRetry:    DefaultRetryPeriod,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			fs := pflag.NewFlagSet(tt.name, pflag.ContinueOnError)
			opts := NewOptions()
			opts.AddFlags(fs)
			argv := append([]string{"--pool-name", testPoolName, "--config-file", testConfigFile}, tt.args...)
			if err := fs.Parse(argv); err != nil {
				t.Fatalf("Failed to parse flags: %v", err)
			}
			err := opts.Complete()
			if err == nil {
				err = opts.Validate()
			}
			if tt.expectError {
				if err == nil {
					t.Fatalf("Expected Complete() or Validate() to fail, but it succeeded")
				}
				return
			}
			if err != nil {
				t.Fatalf("Complete/Validate failed unexpectedly with error: %v", err)
			}
			if opts.LeaseName != tt.wantLeaseName || opts.LeaseDuration != tt.wantDuration ||
				opts.RenewDeadline != tt.wantRenew || opts.RetryPeriod != tt.wantRetry {
				t.Errorf("got name=%q duration=%s renew=%s retry=%s, want name=%q duration=%s renew=%s retry=%s",
					opts.LeaseName, opts.LeaseDuration, opts.RenewDeadline, opts.RetryPeriod,
					tt.wantLeaseName, tt.wantDuration, tt.wantRenew, tt.wantRetry)
			}
		})
	}
}

func TestLeaderElectionOverride(t *testing.T) {
	opts := NewOptions()
	opts.LeaseName = "epp-replacement"
	opts.LeaseDuration, opts.RenewDeadline, opts.RetryPeriod = 40*time.Second, 30*time.Second, 3*time.Second

	enabled := ctrl.Options{LeaderElection: true, LeaderElectionID: "epp-ns-pool.llm-d.ai"}
	opts.LeaderElectionOverride()(&enabled)
	if enabled.LeaderElectionID != "epp-replacement" {
		t.Errorf("LeaderElectionID = %q, want %q", enabled.LeaderElectionID, "epp-replacement")
	}
	if enabled.LeaseDuration == nil || *enabled.LeaseDuration != 40*time.Second ||
		enabled.RenewDeadline == nil || *enabled.RenewDeadline != 30*time.Second ||
		enabled.RetryPeriod == nil || *enabled.RetryPeriod != 3*time.Second {
		t.Errorf("lease timings not applied: %v %v %v", enabled.LeaseDuration, enabled.RenewDeadline, enabled.RetryPeriod)
	}

	opts.LeaseName = ""
	derived := ctrl.Options{LeaderElection: true, LeaderElectionID: "epp-ns-pool.llm-d.ai"}
	opts.LeaderElectionOverride()(&derived)
	if derived.LeaderElectionID != "epp-ns-pool.llm-d.ai" {
		t.Errorf("empty lease name changed LeaderElectionID to %q", derived.LeaderElectionID)
	}

	disabled := ctrl.Options{}
	opts.LeaderElectionOverride()(&disabled)
	if disabled.LeaseDuration != nil || disabled.LeaderElectionID != "" {
		t.Errorf("override changed manager options with leader election disabled: %+v", disabled)
	}
}

func TestSessionsAPI_EnableFlagDefaultOff(t *testing.T) {
	t.Parallel()

	opts := NewOptions()
	require.False(t, opts.EnableSessionsAPI)

	fs := pflag.NewFlagSet("test", pflag.ContinueOnError)
	opts.AddFlags(fs)
	require.NoError(t, fs.Parse([]string{"--enable-sessions-api"}))
	require.True(t, opts.EnableSessionsAPI)
}
