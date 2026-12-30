/*
Copyright 2025 The llm-d Authors.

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

package proxy

import (
	"crypto/tls"
	"errors"
	"flag"
	"fmt"
	"net/url"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"testing"
	"time"

	"github.com/spf13/pflag"
	"github.com/stretchr/testify/require"

	"github.com/llm-d/llm-d-router/pkg/sidecar/constants"
)

func writeTempYAML(t *testing.T, name, content string) string {
	t.Helper()
	path := filepath.Join(t.TempDir(), name)
	require.NoError(t, os.WriteFile(path, []byte(content), 0o644))
	return path
}

func createConfigWithValidYAML(t *testing.T) string {
	t.Helper()
	return writeTempYAML(t, "valid.yaml", fmt.Sprintf(`
port: 8100
model-server-port: 8001
data-parallel-size: 5
kv-connector: %q
ec-connector: %q
enable-ssrf-protection: true
enable-prefiller-sampling: true
enable-p2p-pull: true
forward-prompt-token-ids: true
enable-tls:
- prefiller
- decoder
tls-insecure-skip-verify:
- prefiller
secure-serving: false
cert-path: "/etc/certificates-file"
inference-pool: "file-ns/inference-pool-file"
pool-group: "pool-group-file"
max-idle-conns-per-host: 300
prefill-max-retries: 3
prefill-retry-backoff: "500ms"
prefill-timeout: "5s"
decode-header-timeout: "20s"
decode-chunk-size: 128
mooncake-bootstrap-port: 9000
tracing: true
`, constants.KVConnectorNIXLV2, constants.ECExampleConnector))
}

func createConfigWithUnknownKeys(t *testing.T) string {
	t.Helper()
	return writeTempYAML(t, "valid.yaml", `
port: 8100
model-server-port: 8001
unknown-key: 1001
`)
}

func createConfigWithInvalidYAML(t *testing.T) string {
	t.Helper()
	return writeTempYAML(t, "invalid.yaml", `
port: 8100
invalid-yaml,
`)
}

func TestSidecarConfiguration(t *testing.T) {
	// --- inline YAML for testing ---
	inlineYAML := fmt.Sprintf(`{
		port: 8011,
		model-server-port: 8021,
		data-parallel-size: 3,
		kv-connector: %s,
		ec-connector: %s,
		enable-ssrf-protection: true,
		enable-prefiller-sampling: true,
		enable-p2p-pull: true,
		forward-prompt-token-ids: true,
		enable-tls: ['prefiller', 'decoder'],
		tls-insecure-skip-verify: ['decoder'],
		secure-serving: false,
		cert-path: '/etc/certificates-inline',
		inference-pool: inline-ns/inference-pool-inline,
		pool-group: pool-group-inline,
		max-idle-conns-per-host: 200,
		prefill-max-retries: 2,
		prefill-retry-backoff: '300ms',
		prefill-timeout: '150ms',
		decode-header-timeout: '250ms',
		decode-chunk-size: 256,
		mooncake-bootstrap-port: 9001,
		tracing: true,
		health-path: /inline/health
	}`, constants.KVConnectorNIXLV2, constants.ECExampleConnector)
	invalidInlineYAML := "{port: 8200, invalid-yaml}"
	invalidDurationsYAML := "{prefill-retry-backoff: 100, prefill-timeout: soon, decode-header-timeout: 5}"

	// -- file YAML for testing ---
	validYAMLPath := createConfigWithValidYAML(t)
	invalidYAMLPath := createConfigWithInvalidYAML(t)
	unknownKeysYAMLPath := createConfigWithUnknownKeys(t)

	tests := []struct {
		name          string
		expected      func(*Options)
		expectedError error
		inputFlags    map[string]any
		inputEnvVar   map[string]any
	}{
		{
			name: "inline YAML overrides default",
			inputFlags: map[string]any{
				inlineConfiguration: &inlineYAML,
			},
			expected: func(o *Options) {
				o.Port = "8011"
				o.modelServerPort = "8021"
				o.DataParallelSize = 3
				o.MaxIdleConnsPerHost = 200
				o.MooncakeBootstrapPort = 9001

				o.KVConnector = constants.KVConnectorNIXLV2
				o.ECConnector = constants.ECExampleConnector

				o.EnableSSRFProtection = true
				o.EnablePrefillerSampling = true
				o.EnableP2PPull = true
				o.ForwardPromptTokenIDs = true

				o.enableTLS = []string{prefillStage, decodeStage}
				o.UseTLSForPrefiller = true
				o.UseTLSForDecoder = true
				o.UseTLSForEncoder = false

				o.tlsInsecureSkipVerify = []string{decodeStage}
				o.InsecureSkipVerifyForPrefiller = false
				o.InsecureSkipVerifyForDecoder = true
				o.InsecureSkipVerifyForEncoder = false

				o.SecureServing = false
				o.CertPath = "/etc/certificates-inline"

				o.inferencePool = "inline-ns/inference-pool-inline"
				o.InferencePoolNamespace = "inline-ns"
				o.InferencePoolName = "inference-pool-inline"
				o.PoolGroup = "pool-group-inline"

				o.PrefillMaxRetries = 2
				o.PrefillRetryBackoff = 300 * time.Millisecond
				o.PrefillTimeout = 150 * time.Millisecond
				o.DecodeHeaderTimeout = 250 * time.Millisecond

				o.DecodeChunkSize = 256
				o.Tracing = true
				o.HealthPath = "/inline/health"

				o.inlineConfiguration = inlineYAML
				o.fileConfiguration = ""
			},
			expectedError: nil,
		},
		{
			name: "file YAML overrides default",
			inputFlags: map[string]any{
				configurationFile: validYAMLPath,
			},
			expected: func(o *Options) {
				o.Port = "8100"
				o.modelServerPort = "8001"
				o.DataParallelSize = 5
				o.MaxIdleConnsPerHost = 300
				o.MooncakeBootstrapPort = 9000

				o.KVConnector = constants.KVConnectorNIXLV2
				o.ECConnector = constants.ECExampleConnector

				o.EnableSSRFProtection = true
				o.EnablePrefillerSampling = true
				o.EnableP2PPull = true
				o.ForwardPromptTokenIDs = true

				o.enableTLS = []string{prefillStage, decodeStage}
				o.UseTLSForPrefiller = true
				o.UseTLSForDecoder = true
				o.UseTLSForEncoder = false

				o.tlsInsecureSkipVerify = []string{prefillStage}
				o.InsecureSkipVerifyForPrefiller = true
				o.InsecureSkipVerifyForDecoder = false
				o.InsecureSkipVerifyForEncoder = false

				o.SecureServing = false
				o.CertPath = "/etc/certificates-file"

				o.inferencePool = "file-ns/inference-pool-file"
				o.InferencePoolNamespace = "file-ns"
				o.InferencePoolName = "inference-pool-file"
				o.PoolGroup = "pool-group-file"

				o.PrefillMaxRetries = 3
				o.PrefillRetryBackoff = 500 * time.Millisecond
				o.PrefillTimeout = 5 * time.Second
				o.DecodeHeaderTimeout = 20 * time.Second

				o.DecodeChunkSize = 128
				o.Tracing = true

				o.inlineConfiguration = ""
				o.fileConfiguration = validYAMLPath
			},
			expectedError: nil,
		},
		{
			name: "flags override inline YAML",
			inputFlags: map[string]any{
				port:                    "8111",
				modelServerPort:         "8222",
				dataParallelSize:        2,
				kvConnector:             constants.KVConnectorNIXLV2,
				ecConnector:             constants.ECExampleConnector,
				enableSSRFProtection:    true,
				enablePrefillerSampling: true,
				enableTLS:               &[]string{prefillStage},
				tlsInsecureSkipVerify:   &[]string{prefillStage},
				secureServing:           false,
				certPath:                "/etc/certificates",
				inferencePool:           "ns/inference-pool",
				poolGroup:               "pool-group",
				enableP2PPull:           false, // overrides enable-p2p-pull: true in the inline YAML
				healthPath:              "/flag/health",
				inlineConfiguration:     &inlineYAML,
			},
			expected: func(o *Options) {
				o.Port = "8111"
				o.modelServerPort = "8222"
				o.DataParallelSize = 2
				o.MaxIdleConnsPerHost = 200
				o.MooncakeBootstrapPort = 9001

				o.KVConnector = constants.KVConnectorNIXLV2
				o.ECConnector = constants.ECExampleConnector

				o.EnableSSRFProtection = true
				o.EnablePrefillerSampling = true
				o.EnableP2PPull = false
				o.ForwardPromptTokenIDs = true // from forward-prompt-token-ids: true in the inline YAML

				o.enableTLS = []string{prefillStage}
				o.UseTLSForPrefiller = true
				o.UseTLSForDecoder = false
				o.UseTLSForEncoder = false

				o.tlsInsecureSkipVerify = []string{prefillStage}
				o.InsecureSkipVerifyForPrefiller = true
				o.InsecureSkipVerifyForDecoder = false
				o.InsecureSkipVerifyForEncoder = false

				o.SecureServing = false
				o.CertPath = "/etc/certificates"

				o.inferencePool = "ns/inference-pool"
				o.InferencePoolNamespace = "ns"
				o.InferencePoolName = "inference-pool"
				o.PoolGroup = "pool-group"

				o.PrefillMaxRetries = 2
				o.PrefillRetryBackoff = 300 * time.Millisecond
				o.PrefillTimeout = 150 * time.Millisecond
				o.DecodeHeaderTimeout = 250 * time.Millisecond

				o.DecodeChunkSize = 256
				o.Tracing = true
				o.HealthPath = "/flag/health"

				o.inlineConfiguration = inlineYAML
				o.fileConfiguration = ""
			},
			expectedError: nil,
		},
		{
			name: "flags set ECConnectorNIXL",
			inputFlags: map[string]any{
				ecConnector: constants.ECConnectorNIXL,
			},
			expected: func(o *Options) {
				o.modelServerPort = defaultModelServerPort
				o.KVConnector = constants.KVConnectorNIXLV2
				o.ECConnector = constants.ECConnectorNIXL
			},
			expectedError: nil,
		},
		{
			name: "flags override file YAML",
			inputFlags: map[string]any{
				port:                      "8111",
				modelServerPort:           "8222",
				dataParallelSize:          2,
				kvConnector:               constants.KVConnectorNIXLV2,
				ecConnector:               constants.ECExampleConnector,
				enableSSRFProtection:      true,
				enablePrefillerSampling:   true,
				forwardPromptTokenIDs:     false, // overrides forward-prompt-token-ids: true in the file YAML
				enableTLS:                 &[]string{prefillStage},
				tlsInsecureSkipVerify:     &[]string{prefillStage},
				secureServing:             false,
				certPath:                  "/etc/certificates",
				inferencePool:             "ns/inference-pool",
				poolGroup:                 "pool-group",
				configurationFile:         validYAMLPath,
				maxIdleConnsPerHost:       400,
				mooncakeBootstrapPortFlag: 9002,
			},
			expected: func(o *Options) {
				o.Port = "8111"
				o.modelServerPort = "8222"
				o.DataParallelSize = 2
				o.MaxIdleConnsPerHost = 400
				o.MooncakeBootstrapPort = 9002

				o.KVConnector = constants.KVConnectorNIXLV2
				o.ECConnector = constants.ECExampleConnector

				o.EnableSSRFProtection = true
				o.EnablePrefillerSampling = true
				o.EnableP2PPull = true
				o.ForwardPromptTokenIDs = false

				o.enableTLS = []string{prefillStage}
				o.UseTLSForPrefiller = true
				o.UseTLSForDecoder = false
				o.UseTLSForEncoder = false

				o.tlsInsecureSkipVerify = []string{prefillStage}
				o.InsecureSkipVerifyForPrefiller = true
				o.InsecureSkipVerifyForDecoder = false
				o.InsecureSkipVerifyForEncoder = false

				o.SecureServing = false
				o.CertPath = "/etc/certificates"

				o.inferencePool = "ns/inference-pool"
				o.InferencePoolNamespace = "ns"
				o.InferencePoolName = "inference-pool"
				o.PoolGroup = "pool-group"

				o.PrefillMaxRetries = 3
				o.PrefillRetryBackoff = 500 * time.Millisecond
				o.PrefillTimeout = 5 * time.Second
				o.DecodeHeaderTimeout = 20 * time.Second

				o.DecodeChunkSize = 128
				o.Tracing = true

				o.inlineConfiguration = ""
				o.fileConfiguration = validYAMLPath
			},
			expectedError: nil,
		},
		{
			name: "invalid inline YAML ",
			inputFlags: map[string]any{
				inlineConfiguration: invalidInlineYAML,
			},
			expectedError: errors.New("failed to unmarshal sidecar configuration"),
		},
		{
			name: "invalid file YAML",
			inputFlags: map[string]any{
				configurationFile: invalidYAMLPath,
			},
			expectedError: errors.New("failed to unmarshal sidecar configuration"),
		},
		{
			name: "unknown keys in YAML",
			inputFlags: map[string]any{
				configurationFile: unknownKeysYAMLPath,
			},
			expectedError: errors.New("failed to unmarshal sidecar configuration"),
		},
		{
			name: "removed connector key in YAML is rejected",
			inputFlags: map[string]any{
				inlineConfiguration: "{port: 8011, connector: nixlv2}",
			},
			expectedError: errors.New("failed to unmarshal sidecar configuration"),
		},
		{
			name: "both inline and file YAML",
			inputFlags: map[string]any{
				inlineConfiguration: inlineYAML,
				configurationFile:   validYAMLPath,
			},
			expectedError: fmt.Errorf("flags --%s and --%s are mutually exclusive", inlineConfiguration, configurationFile),
		},
		{
			name: "unitless_yaml_prefill_retry_backoff",
			inputFlags: map[string]any{
				inlineConfiguration: "prefill-retry-backoff: 100",
			},
			expectedError: errors.New(`invalid prefill-retry-backoff in sidecar configuration: time: missing unit in duration "100"`),
		},
		{
			name: "unitless_yaml_prefill_timeout",
			inputFlags: map[string]any{
				inlineConfiguration: "prefill-timeout: 30",
			},
			expectedError: errors.New(`invalid prefill-timeout in sidecar configuration: time: missing unit in duration "30"`),
		},
		{
			name: "unitless_yaml_decode_header_timeout",
			inputFlags: map[string]any{
				inlineConfiguration: "decode-header-timeout: 5",
			},
			expectedError: errors.New(`invalid decode-header-timeout in sidecar configuration: time: missing unit in duration "5"`),
		},
		{
			name: "flags_beat_invalid_yaml_durations",
			inputFlags: map[string]any{
				inlineConfiguration: invalidDurationsYAML,
				prefillRetryBackoff: "2s",
				prefillTimeout:      "3s",
				decodeHeaderTimeout: "4s",
			},
			expected: func(o *Options) {
				o.PrefillRetryBackoff = 2 * time.Second
				o.PrefillTimeout = 3 * time.Second
				o.DecodeHeaderTimeout = 4 * time.Second
				o.inlineConfiguration = invalidDurationsYAML
			},
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			setEnv(t, tt.inputEnvVar)

			opts, testPFlagSet := newTestOptions(t)

			for name, value := range tt.inputFlags {
				setFlag(t, testPFlagSet, name, value)
			}

			require.NoError(t, testPFlagSet.Parse(nil))

			err := opts.Complete()
			if tt.expectedError != nil {
				require.ErrorContains(t, err, tt.expectedError.Error(), "Error should be: %v, got: %v", tt.expectedError, err)
				return
			}

			require.NoError(t, err, "Complete() error: %v", err)
			require.NoError(t, opts.Validate(), "Validate() error: %v", err)

			expected := NewOptions()
			if tt.expected != nil {
				tt.expected(expected)
			}

			compareOptions(t, expected, opts)
		})
	}
}

func TestDecodeChunkSizeFlagDeprecated(t *testing.T) {
	_, fs := newTestOptions(t)

	decodeChunkSizeFlag := fs.Lookup(decodeChunkSize)
	require.NotNil(t, decodeChunkSizeFlag)
	require.Contains(t, decodeChunkSizeFlag.Usage, "Deprecated")
	require.False(t, decodeChunkSizeFlag.Hidden, "a deprecated flag without a replacement stays visible in help")
}

func TestSecureServingFlag(t *testing.T) {
	_, fs := newTestOptions(t)

	require.NotNil(t, fs.Lookup(secureServing))
	require.NotNil(t, fs.Lookup(secureProxy))
	require.Equal(t, "use --secure-serving instead", fs.Lookup(secureProxy).Deprecated)
}

func TestDeprecatedSecureProxyFlag(t *testing.T) {
	opts, fs := newTestOptions(t)
	setFlag(t, fs, secureProxy, false)
	require.NoError(t, fs.Parse(nil))

	require.NoError(t, opts.Complete())
	require.False(t, opts.SecureServing)
}

func TestDeprecatedSecureProxyYAML(t *testing.T) {
	opts, fs := newTestOptions(t)
	yaml := "{secure-proxy: false}"
	setFlag(t, fs, inlineConfiguration, &yaml)
	require.NoError(t, fs.Parse(nil))

	require.NoError(t, opts.Complete())
	require.False(t, opts.SecureServing)
}

func TestSecureServingFlagBeatsYAML(t *testing.T) {
	opts, fs := newTestOptions(t)
	yaml := "{secure-serving: true}"
	setFlag(t, fs, inlineConfiguration, &yaml)
	setFlag(t, fs, secureProxy, false)
	require.NoError(t, fs.Parse(nil))

	require.NoError(t, opts.Complete())
	require.False(t, opts.SecureServing)
}

func newTestOptions(t *testing.T) (*Options, *pflag.FlagSet) {
	t.Helper()

	opts := NewOptions()

	goFlagSet := flag.NewFlagSet(t.Name(), flag.ContinueOnError)
	pFlagSet := pflag.NewFlagSet(t.Name(), pflag.ContinueOnError)

	opts.loggingOptions.BindFlags(goFlagSet)
	opts.AddFlags(pFlagSet)
	pFlagSet.AddGoFlagSet(goFlagSet)

	return opts, pFlagSet
}

func compareOptions(t *testing.T, expected, actual *Options) {
	t.Helper()

	assertEqual := func(name string, expected, actual any) {
		require.Equal(t, expected, actual,
			"expected %v to be %v but got %v", name, expected, actual)
	}
	assertSlice := func(name string, expected, actual []string) {
		ok, missing, extra := compareSlices(expected, actual)
		require.True(t, ok,
			"%s mismatch:\nexpected: %v\ngot: %v\nextra: %v\nmissing: %v",
			name, expected, actual, extra, missing)
	}

	assertEqual(port, expected.Port, actual.Port)
	assertEqual(healthPath, expected.HealthPath, actual.HealthPath)
	assertEqual(modelServerPort, expected.modelServerPort, actual.modelServerPort)
	assertEqual(dataParallelSize, expected.DataParallelSize, actual.DataParallelSize)
	assertEqual(maxIdleConnsPerHost, expected.MaxIdleConnsPerHost, actual.MaxIdleConnsPerHost)

	assertEqual(kvConnector, expected.KVConnector, actual.KVConnector)
	assertEqual(ecConnector, expected.ECConnector, actual.ECConnector)

	assertEqual(enableSSRFProtection, expected.EnableSSRFProtection, actual.EnableSSRFProtection)
	assertEqual(enablePrefillerSampling, expected.EnablePrefillerSampling, actual.EnablePrefillerSampling)
	assertEqual(enableP2PPull, expected.EnableP2PPull, actual.EnableP2PPull)
	assertEqual(forwardPromptTokenIDs, expected.ForwardPromptTokenIDs, actual.ForwardPromptTokenIDs)

	assertEqual("UseTLSForPrefiller", expected.UseTLSForPrefiller, actual.UseTLSForPrefiller)
	assertEqual("UseTLSForDecoder", expected.UseTLSForDecoder, actual.UseTLSForDecoder)
	assertEqual("UseTLSForEncoder", expected.UseTLSForEncoder, actual.UseTLSForEncoder)

	assertEqual("InsecureSkipVerifyForPrefiller", expected.InsecureSkipVerifyForPrefiller, actual.InsecureSkipVerifyForPrefiller)
	assertEqual("InsecureSkipVerifyForDecoder", expected.InsecureSkipVerifyForDecoder, actual.InsecureSkipVerifyForDecoder)
	assertEqual("InsecureSkipVerifyForEncoder", expected.InsecureSkipVerifyForEncoder, actual.InsecureSkipVerifyForEncoder)

	assertSlice(enableTLS, expected.enableTLS, actual.enableTLS)
	assertSlice(tlsInsecureSkipVerify, expected.tlsInsecureSkipVerify, actual.tlsInsecureSkipVerify)

	assertEqual(certPath, expected.CertPath, actual.CertPath)
	assertEqual(secureServing, expected.SecureServing, actual.SecureServing)

	assertEqual(inferencePool, expected.inferencePool, actual.inferencePool)
	assertEqual("InferencePoolNamespace", expected.InferencePoolNamespace, actual.InferencePoolNamespace)
	assertEqual("InferencePoolName", expected.InferencePoolName, actual.InferencePoolName)
	assertEqual(poolGroup, expected.PoolGroup, actual.PoolGroup)

	assertEqual(prefillMaxRetries, expected.PrefillMaxRetries, actual.PrefillMaxRetries)
	assertEqual(prefillRetryBackoff, expected.PrefillRetryBackoff, actual.PrefillRetryBackoff)
	assertEqual(prefillTimeout, expected.PrefillTimeout, actual.PrefillTimeout)
	assertEqual(decodeHeaderTimeout, expected.DecodeHeaderTimeout, actual.DecodeHeaderTimeout)

	assertEqual(decodeChunkSize, expected.DecodeChunkSize, actual.DecodeChunkSize)
	assertEqual(tracingFlag, expected.Tracing, actual.Tracing)

	assertEqual(inlineConfiguration, expected.inlineConfiguration, actual.inlineConfiguration)
	assertEqual(configurationFile, expected.fileConfiguration, actual.fileConfiguration)

	assertEqual("decoderURL", calculateURL(t, expected.UseTLSForDecoder, expected.modelServerPort), actual.DecoderURL)
}

// setEnv sets environment variables for testing and ensures they are cleaned up after the test finishes
func setEnv(t *testing.T, env map[string]any) {
	t.Helper()
	for k, v := range env {
		switch val := v.(type) {
		case string:
			t.Setenv(k, val)
		case bool:
			t.Setenv(k, strconv.FormatBool(val))
		case int:
			t.Setenv(k, strconv.Itoa(val))
		default:
			require.FailNow(t, "unsupported env var type", "key=%s type=%T", k, v)
		}
	}
}

// setFlag sets command-line flags for testing and fails the test if the flag name is unknown or if the value type is unsupported
func setFlag(t *testing.T, fs *pflag.FlagSet, name string, value any) {
	t.Helper()
	if fs.Lookup(name) == nil {
		require.FailNow(t, "unknown flag", "flag=%s", name)
	}
	switch v := value.(type) {
	case string:
		require.NoError(t, fs.Set(name, v))
	case int:
		require.NoError(t, fs.Set(name, strconv.Itoa(v)))
	case float64:
		require.NoError(t, fs.Set(name, fmt.Sprintf("%v", v)))
	case bool:
		require.NoError(t, fs.Set(name, strconv.FormatBool(v)))
	case *string:
		require.NoError(t, fs.Set(name, *v))
	case *[]string:
		require.NoError(t, fs.Set(name, strings.Join(*v, ",")))
	case []string:
		require.NoError(t, fs.Set(name, strings.Join(v, ",")))
	default:
		require.FailNow(t, "unsupported flag type", "flag=%s type=%T", name, value)
	}
}

// calculateURL calculates decoder URL
func calculateURL(t *testing.T, useTLSForDecoder bool, vllmport string) *url.URL {
	expectedScheme := "http"
	if useTLSForDecoder {
		expectedScheme = schemeHTTPS
	}
	expectedURL, err := url.Parse(expectedScheme + "://localhost:" + vllmport)
	require.NoError(t, err)
	return expectedURL
}

// compareSlices returns:
// 1. true when two slices contain same elements irrespective of order
// 2. false when two slices contain different elements and
// - what elements are missing in `got` slice compared to `expected` slice
// - what elements are extra in `got` slice compared to `expected` slice
func compareSlices(expected, got []string) (bool, []string, []string) {
	temp := make(map[string]int)
	var missing []string
	var extra []string
	if len(expected) == 0 && len(got) == 0 {
		return true, nil, nil
	}
	for _, v := range expected {
		temp[v]++
	}
	for _, v := range got {
		temp[v]--
	}
	for k, v := range temp {
		if v > 0 {
			for i := 0; i < v; i++ {
				missing = append(missing, k)
			}
		} else if v < 0 {
			for i := 0; i < -v; i++ {
				extra = append(extra, k)
			}
		}
	}
	return len(missing) == 0 && len(extra) == 0, missing, extra
}

func TestNewOptionsWithEnvVars(t *testing.T) {
	// Set environment variables - t.Setenv automatically handles cleanup
	t.Setenv("INFERENCE_POOL", "test-namespace/test-pool")
	t.Setenv("ENABLE_PREFILLER_SAMPLING", "true")

	opts := NewOptions()
	require.NoError(t, opts.Complete())

	require.False(t, opts.Tracing, "Expected Tracing to default to false")
	if opts.InferencePoolNamespace != "test-namespace" {
		t.Errorf("Expected InferencePoolNamespace to be 'test-namespace', got '%s'", opts.InferencePoolNamespace)
	}
	if opts.InferencePoolName != "test-pool" {
		t.Errorf("Expected InferencePoolName to be 'test-pool', got '%s'", opts.InferencePoolName)
	}
	if !opts.EnablePrefillerSampling {
		t.Error("Expected EnablePrefillerSampling to be true")
	}
}

func TestToolCallingTelemetryOption(t *testing.T) {
	opts := NewOptions()
	require.False(t, opts.EnableToolCallingTelemetry)
	enabled := true
	require.NoError(t, opts.mergeYAMLConfiguration(yamlConfiguration{EnableToolCallingTelemetry: &enabled}))
	require.True(t, opts.EnableToolCallingTelemetry)

	opts = NewOptions()
	fs := pflag.NewFlagSet(t.Name(), pflag.ContinueOnError)
	opts.AddFlags(fs)
	require.NoError(t, fs.Parse([]string{"--enable-tool-calling-telemetry=false"}))
	require.NoError(t, opts.mergeYAMLConfiguration(yamlConfiguration{EnableToolCallingTelemetry: &enabled}))
	require.False(t, opts.EnableToolCallingTelemetry)

	opts = NewOptions()
	fs = pflag.NewFlagSet(t.Name()+"-enabled", pflag.ContinueOnError)
	opts.AddFlags(fs)
	require.NoError(t, fs.Parse([]string{"--enable-tool-calling-telemetry"}))
	require.True(t, opts.EnableToolCallingTelemetry)
}

func TestECMooncakeOptions(t *testing.T) {
	t.Run("defaults to vLLM's ec_port and POD_IP", func(t *testing.T) {
		t.Setenv("POD_IP", "10.0.0.9")
		opts := NewOptions()
		opts.ECConnector = constants.ECConnectorMooncake
		require.NoError(t, opts.Complete())
		require.NoError(t, opts.Validate())
		require.Equal(t, defaultECMooncakePort, opts.ECMooncakePort)
		require.Equal(t, "10.0.0.9", opts.ECMooncakePodIP)
	})

	t.Run("env var overrides default port", func(t *testing.T) {
		t.Setenv(envECMooncakePort, "19019")
		opts := NewOptions()
		require.Equal(t, 19019, opts.ECMooncakePort)
	})

	t.Run("rejects out-of-range port", func(t *testing.T) {
		opts := NewOptions()
		opts.ECConnector = constants.ECConnectorMooncake
		opts.ECMooncakePort = 70000
		require.NoError(t, opts.Complete())
		require.ErrorContains(t, opts.Validate(), "--ec-mooncake-port must be between 1 and 65535")
	})

	t.Run("rejects data-parallel-size > 1", func(t *testing.T) {
		opts := NewOptions()
		opts.ECConnector = constants.ECConnectorMooncake
		opts.DataParallelSize = 2
		require.NoError(t, opts.Complete())
		require.ErrorContains(t, opts.Validate(), "does not support --data-parallel-size > 1")
	})

	t.Run("YAML sets port and local host", func(t *testing.T) {
		opts := NewOptions()
		require.NoError(t, opts.mergeYAMLConfiguration(yamlConfiguration{ECMooncakePort: 19019, ECMooncakePodIP: "decode.local"}))
		require.Equal(t, 19019, opts.ECMooncakePort)
		require.Equal(t, "decode.local", opts.ECMooncakePodIP)
	})
}

func TestValidateOffloadingDP(t *testing.T) {
	t.Run("allows offloading with data-parallel-size > 1", func(t *testing.T) {
		opts := NewOptions()
		opts.KVConnector = constants.KVConnectorOffloading
		opts.DataParallelSize = 2
		require.NoError(t, opts.Complete())
		require.NoError(t, opts.Validate())
	})

	t.Run("allows offloading with data-parallel-size 1", func(t *testing.T) {
		opts := NewOptions()
		opts.KVConnector = constants.KVConnectorOffloading
		opts.DataParallelSize = 1
		require.NoError(t, opts.Complete())
		require.NoError(t, opts.Validate())
	})
}

func TestValidateEnableP2PPull(t *testing.T) {
	t.Run("rejects enable-p2p-pull with non-NIXLv2 connector", func(t *testing.T) {
		opts := NewOptions()
		opts.KVConnector = constants.KVConnectorSharedStorage
		opts.EnableP2PPull = true
		require.NoError(t, opts.Complete())
		require.ErrorContains(t, opts.Validate(), "--enable-p2p-pull requires --kv-connector=nixlv2")
	})

	t.Run("rejects enable-p2p-pull with offloading connector", func(t *testing.T) {
		opts := NewOptions()
		opts.KVConnector = constants.KVConnectorOffloading
		opts.EnableP2PPull = true
		require.NoError(t, opts.Complete())
		require.ErrorContains(t, opts.Validate(), "--enable-p2p-pull requires --kv-connector=nixlv2")
	})

	t.Run("allows enable-p2p-pull with NIXLv2 connector", func(t *testing.T) {
		opts := NewOptions()
		opts.KVConnector = constants.KVConnectorNIXLV2
		opts.EnableP2PPull = true
		require.NoError(t, opts.Complete())
		require.NoError(t, opts.Validate())
	})
}

func TestValidateConnector(t *testing.T) {
	tests := []struct {
		name      string
		connector string
		wantErr   bool
	}{
		{"valid nixlv2", constants.KVConnectorNIXLV2, false},
		{"valid shared-storage", constants.KVConnectorSharedStorage, false},
		{"valid sglang", constants.KVConnectorSGLang, false},
		{"valid mooncake", constants.KVConnectorMooncake, false},
		{"valid offloading", constants.KVConnectorOffloading, false},
		{"invalid connector", "invalid", true},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			opts := NewOptions()
			opts.KVConnector = tt.connector
			_ = opts.Complete() // Complete must be called before Validate
			err := opts.Validate()
			if (err != nil) != tt.wantErr {
				t.Errorf("Validate() error = %v, wantErr %v", err, tt.wantErr)
			}
		})
	}
}

func TestValidateTLSStages(t *testing.T) {
	tests := []struct {
		name      string
		enableTLS []string
		wantErr   bool
	}{
		{name: "valid prefiller", enableTLS: []string{"prefiller"}, wantErr: false},
		{name: "valid decoder", enableTLS: []string{"decoder"}, wantErr: false},
		{name: "valid both", enableTLS: []string{"prefiller", "decoder"}, wantErr: false},
		{name: "invalid stage", enableTLS: []string{"invalid"}, wantErr: true},
		{name: "mixed valid and invalid", enableTLS: []string{"prefiller", "invalid"}, wantErr: true},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			opts := NewOptions()
			opts.enableTLS = tt.enableTLS
			_ = opts.Complete() // Complete must be called before Validate
			err := opts.Validate()
			if (err != nil) != tt.wantErr {
				t.Errorf("Validate() error = %v, wantErr %v", err, tt.wantErr)
			}
		})
	}
}

func TestValidateSSRFProtection(t *testing.T) {
	tests := []struct {
		name      string
		enabled   bool
		namespace string
		poolName  string
		wantErr   bool
	}{
		{name: "disabled", enabled: false, namespace: "", poolName: "", wantErr: false},
		{name: "enabled with both", enabled: true, namespace: "ns", poolName: "pool", wantErr: false},
		{name: "enabled missing namespace", enabled: true, namespace: "", poolName: "pool", wantErr: true},
		{name: "enabled missing pool name", enabled: true, namespace: "ns", poolName: "", wantErr: true},
		{name: "enabled missing both", enabled: true, namespace: "", poolName: "", wantErr: true},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			opts := NewOptions()
			opts.EnableSSRFProtection = tt.enabled
			opts.InferencePoolNamespace = tt.namespace
			opts.InferencePoolName = tt.poolName
			_ = opts.Complete() // Complete must be called before Validate
			err := opts.Validate()
			if (err != nil) != tt.wantErr {
				t.Errorf("Validate() error = %v, wantErr %v", err, tt.wantErr)
			}
		})
	}
}

func TestValidateDataParallelSize(t *testing.T) {
	tests := []struct {
		name             string
		dataParallelSize int
		wantErr          bool
	}{
		{"default valid", 1, false},
		{"positive valid", 2, false},
		{"zero invalid", 0, true},
		{"negative invalid", -5, true},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			opts := NewOptions()
			opts.DataParallelSize = tt.dataParallelSize
			_ = opts.Complete()
			err := opts.Validate()
			if (err != nil) != tt.wantErr {
				t.Errorf("Validate() error = %v, wantErr %v", err, tt.wantErr)
			}
		})
	}
}

func TestValidatePrefillTimeout(t *testing.T) {
	tests := []struct {
		name    string
		timeout time.Duration
		wantErr bool
	}{
		{"zero disables it", 0, false},
		{"positive valid", 5 * time.Second, false},
		{"negative invalid", -time.Second, true},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			opts := NewOptions()
			opts.PrefillTimeout = tt.timeout
			_ = opts.Complete()
			err := opts.Validate()
			if (err != nil) != tt.wantErr {
				t.Errorf("Validate() error = %v, wantErr %v", err, tt.wantErr)
			}
		})
	}
}

func TestValidateDecodeHeaderTimeout(t *testing.T) {
	opts := NewOptions()
	opts.DecodeHeaderTimeout = -time.Second
	_ = opts.Complete()
	require.ErrorContains(t, opts.Validate(), "--decode-header-timeout must be non-negative")
}

func TestSidecarYAMLMergeKeys(t *testing.T) {
	const separate = "<<: {health-path: /review}\n<<: {secure-serving: false}"
	const sequence = "<<: [{health-path: /review}, {secure-serving: false}]"
	for _, tc := range []struct {
		name string
		arg  string
	}{
		{"separate_inline", "--configuration=" + separate},
		{"separate_file", "--configuration-file=" + writeTempYAML(t, "separate.yaml", separate)},
		{"sequence_inline", "--configuration=" + sequence},
		{"sequence_file", "--configuration-file=" + writeTempYAML(t, "sequence.yaml", sequence)},
	} {
		t.Run(tc.name, func(t *testing.T) {
			opts, fs := newTestOptions(t)
			require.NoError(t, fs.Parse([]string{tc.arg}))
			require.NoError(t, opts.Complete())
			require.NoError(t, opts.Validate())
			require.Equal(t, "/review", opts.HealthPath)
			require.False(t, opts.SecureServing)
			require.Zero(t, opts.PrefillMinTokens)
		})
	}
}

func TestPrefillMinTokensOptions(t *testing.T) {
	for _, tc := range []struct {
		name string
		args []string
		want int
	}{
		{"default", nil, 0},
		{"yaml_omitted", []string{"--configuration=port: 8080"}, 0},
		{"yaml_zero", []string{"--configuration=prefill-min-tokens: 0"}, 0},
		{"disabled", []string{"--prefill-min-tokens=0", "--kv-connector=mooncake"}, 0},
		{"enabled", []string{"--prefill-min-tokens=1"}, 1},
		{"yaml_enabled", []string{"--configuration=prefill-min-tokens: 1"}, 1},
		{"yaml_integer_alias", []string{"--configuration=data-parallel-size: &one 1\nprefill-min-tokens: *one"}, 1},
		{"cli_overrides_yaml", []string{"--configuration=prefill-min-tokens: 1", "--prefill-min-tokens=0"}, 0},
	} {
		t.Run(tc.name, func(t *testing.T) {
			opts, fs := newTestOptions(t)
			require.NoError(t, fs.Parse(tc.args))
			require.NoError(t, opts.Complete())
			require.NoError(t, opts.Validate())
			require.Equal(t, tc.want, opts.PrefillMinTokens)
		})
	}
}

func TestInvalidPrefillMinTokens(t *testing.T) {
	for _, tc := range []struct {
		name string
		args []string
	}{
		{"negative", []string{"--prefill-min-tokens=-1"}},
		{"above_one", []string{"--prefill-min-tokens=2"}},
		{"other_connector", []string{"--kv-connector=shared-storage", "--prefill-min-tokens=1"}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			opts, fs := newTestOptions(t)
			require.NoError(t, fs.Parse(tc.args))
			require.NoError(t, opts.Complete())
			require.ErrorContains(t, opts.Validate(), "--prefill-min-tokens")
		})
	}
	t.Run("non_integer", func(t *testing.T) {
		_, fs := newTestOptions(t)
		require.ErrorContains(t, fs.Parse([]string{"--prefill-min-tokens=1.5"}), "--prefill-min-tokens")
	})
}

func TestInvalidYAMLPrefillMinTokens(t *testing.T) {
	for _, tc := range []struct {
		name  string
		value string
	}{
		{"null", "null"},
		{"empty", ""},
		{"rounded_fraction", "1.0000000000000001"},
		{"float", "1.0"},
		{"fraction", "0.5"},
		{"boolean", "true"},
		{"quoted_integer", `"1"`},
	} {
		t.Run(tc.name, func(t *testing.T) {
			opts, fs := newTestOptions(t)
			file := writeTempYAML(t, "sidecar.yaml", "prefill-min-tokens: "+tc.value+"\n")
			require.NoError(t, fs.Parse([]string{"--configuration-file=" + file}))
			require.ErrorContains(t, opts.Complete(), prefillMinTokens)
		})
	}
}

func TestValidateDataParallelPortRange(t *testing.T) {
	tests := []struct {
		name             string
		port             string
		modelServerPort  string
		dataParallelSize int
		wantErr          bool
	}{
		{"derived ports valid", "65534", "65534", 2, false},
		{"derived sidecar port too high", "65535", "8000", 2, true},
		{"derived vLLM port too high", "8000", "65535", 2, true},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			opts := NewOptions()
			opts.Port = tt.port
			opts.modelServerPort = tt.modelServerPort
			opts.DataParallelSize = tt.dataParallelSize
			_ = opts.Complete()
			err := opts.Validate()
			if (err != nil) != tt.wantErr {
				t.Errorf("Validate() error = %v, wantErr %v", err, tt.wantErr)
			}
		})
	}
}

func TestValidatePorts(t *testing.T) {
	tests := []struct {
		name            string
		port            string
		modelServerPort string
		wantErr         string
	}{
		{"valid ports", "8000", "8001", ""},
		{"invalid port format", "abc", "8001", `--port must be a valid integer, got "abc"`},
		{"invalid model server port format", "8000", "xyz", `--model-server-port must be a valid integer, got "xyz"`},
		{"port too low", "0", "8001", "--port start port 0 is out of valid range [1, 65535]"},
		{"port too high", "65536", "8001", "--port start port 65536 is out of valid range [1, 65535]"},
		{"model server port too low", "8000", "0", "--model-server-port start port 0 is out of valid range [1, 65535]"},
		{"model server port too high", "8000", "65536", "--model-server-port start port 65536 is out of valid range [1, 65535]"},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			opts := NewOptions()
			opts.Port = tt.port
			opts.modelServerPort = tt.modelServerPort
			_ = opts.Complete()
			err := opts.Validate()
			if tt.wantErr == "" {
				require.NoError(t, err)
			} else {
				require.EqualError(t, err, tt.wantErr)
			}
		})
	}
}

func TestValidatePortRange(t *testing.T) {
	tests := []struct {
		name      string
		startPort int
		rangeSize int
		wantErr   string
	}{
		{"valid range", 1, 65534, ""},
		{"zero range size", 1, 0, "invalid port range"},
		{"range size at maximum", 1, 65535, "invalid port range"},
		{"range size too large", 1, 65536, "invalid port range"},
		{"start port too low", 0, 1, "start port 0 is out of valid range [1, 65535]"},
		{"start port too high", 65536, 1, "start port 65536 is out of valid range [1, 65535]"},
		{"end port too high", 65535, 2, "port range [65535, 65536] exceeds maximum port value"},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			err := validatePortRange(tt.startPort, tt.rangeSize)
			if tt.wantErr == "" {
				require.NoError(t, err)
			} else {
				require.EqualError(t, err, tt.wantErr)
			}
		})
	}
}

func TestCompleteInferencePoolParsing(t *testing.T) {
	tests := []struct {
		name              string
		inferencePool     string
		expectedNamespace string
		expectedName      string
	}{
		{
			name:              "namespace/name format",
			inferencePool:     "my-namespace/my-pool",
			expectedNamespace: "my-namespace",
			expectedName:      "my-pool",
		},
		{
			name:              "name only implies default namespace",
			inferencePool:     "my-pool",
			expectedNamespace: "default",
			expectedName:      "my-pool",
		},
		{
			name:              "empty string does not set values",
			inferencePool:     "",
			expectedNamespace: "",
			expectedName:      "",
		},
		{
			name:              "deprecated flags take precedence when InferencePool is empty",
			inferencePool:     "",
			expectedNamespace: "",
			expectedName:      "",
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			opts := NewOptions()
			opts.inferencePool = tt.inferencePool

			err := opts.Complete()
			if err != nil {
				t.Fatalf("Complete() unexpected error: %v", err)
			}

			if opts.InferencePoolNamespace != tt.expectedNamespace {
				t.Errorf("InferencePoolNamespace = %v, want %v", opts.InferencePoolNamespace, tt.expectedNamespace)
			}
			if opts.InferencePoolName != tt.expectedName {
				t.Errorf("InferencePoolName = %v, want %v", opts.InferencePoolName, tt.expectedName)
			}
		})
	}
}

// TestValidateWideEPHosts covers the multi-pod Wide-EP fan-out invariants
// (2P2D DP=EP=16) introduced by the Wide-EP fan-out commit.  vLLM maps every
// global DP rank to a pod via pod_idx = dp_rank / dp_size_local and indexes
// hosts[pod_idx], so the helper must reject any host-list / dp-size-local
// combination that would leave a DP rank unmapped or divide by zero -- while
// tolerating the single-pod degenerate cases (0 or 1 host) so the same
// templated flag works on a 1P1D overlay.
func TestValidateWideEPHosts(t *testing.T) {
	tests := []struct {
		name    string
		flag    string
		hosts   []string
		dpSize  int
		dpLocal int
		wantErr string // substring; "" means expect nil
	}{
		{
			name:    "2P2D DP16 valid (2 pods, local 8)",
			flag:    "--moriio-decode-hosts",
			hosts:   []string{testDecodeHostIP, testDecodeHostIP2},
			dpSize:  16,
			dpLocal: 8,
			wantErr: "",
		},
		{
			name:    "empty host list is single-pod, skipped",
			flag:    "--moriio-remote-hosts",
			hosts:   nil,
			dpSize:  8,
			dpLocal: 0,
			wantErr: "",
		},
		{
			name:    "single host is degenerate, tolerated",
			flag:    "--moriio-remote-hosts",
			hosts:   []string{testPrefillHostIP1},
			dpSize:  8,
			dpLocal: 0,
			wantErr: "",
		},
		{
			name:    "multi-pod missing dp-size-local",
			flag:    "--moriio-remote-hosts",
			hosts:   []string{testPrefillHostIP1, testPrefillHostIP2},
			dpSize:  16,
			dpLocal: 0,
			wantErr: "requires dp-size-local > 0",
		},
		{
			name:    "dp-size not divisible by dp-size-local",
			flag:    "--moriio-decode-hosts",
			hosts:   []string{testDecodeHostIP, testDecodeHostIP2},
			dpSize:  15,
			dpLocal: 8,
			wantErr: "must be divisible",
		},
		{
			name:    "host count does not match pod count",
			flag:    "--moriio-remote-hosts",
			hosts:   []string{testPrefillHostIP1, testPrefillHostIP2, "10.0.0.3"},
			dpSize:  16,
			dpLocal: 8,
			wantErr: "dp-size/dp-size-local = 2",
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			err := validateWideEPHosts(tt.flag, tt.hosts, tt.dpSize, tt.dpLocal)
			if tt.wantErr == "" {
				require.NoError(t, err)
				return
			}
			require.Error(t, err)
			require.Contains(t, err.Error(), tt.wantErr)
			// Error text must name the offending flag so operators can act.
			require.Contains(t, err.Error(), tt.flag[:len("--moriio-")])
		})
	}
}

// TestCompleteWideEPValidation drives the Wide-EP validation through
// Options.Complete() to confirm BOTH host lists are checked and a valid
// 2P2D config passes end-to-end.
func TestCompleteWideEPValidation(t *testing.T) {
	// Skip when MoRI-IO feature is dormant since all test cases set MoRI-IO
	// flags that will be rejected by the dormant feature gate.
	if !MoRIIOFeatureEnabled {
		t.Skip("MoRI-IO feature is dormant; skipping Wide-EP validation tests")
	}
	tests := []struct {
		name        string
		remoteHosts []string
		decodeHosts []string
		dpSize      int
		dpLocal     int
		wantErr     string
	}{
		{
			name:        "valid 2P2D DP16 both lists",
			remoteHosts: []string{testLocalHostname, testLocalHostname},
			decodeHosts: []string{testLocalHostname, testLocalHostname},
			dpSize:      16,
			dpLocal:     8,
			wantErr:     "",
		},
		{
			name:        "1P1D DP8 single-pod (no host lists) passes",
			remoteHosts: nil,
			decodeHosts: nil,
			dpSize:      8,
			dpLocal:     0,
			wantErr:     "",
		},
		{
			name:        "remote-hosts list invalid",
			remoteHosts: []string{testPrefillHostIP1, testPrefillHostIP2},
			decodeHosts: nil,
			dpSize:      16,
			dpLocal:     0,
			wantErr:     "--moriio-remote-hosts",
		},
		{
			name:        "decode-hosts list invalid",
			remoteHosts: nil,
			decodeHosts: []string{testDecodeHostIP, testDecodeHostIP2, testDecodeHostIP3},
			dpSize:      16,
			dpLocal:     8,
			wantErr:     "--moriio-decode-hosts",
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			opts := NewOptions()
			opts.MoRIIORemoteHosts = tt.remoteHosts
			opts.MoRIIODecodeHosts = tt.decodeHosts
			opts.MoRIIODPSize = tt.dpSize
			opts.MoRIIODPSizeLocal = tt.dpLocal

			err := opts.Complete()
			if tt.wantErr == "" {
				require.NoError(t, err)
				return
			}
			require.Error(t, err)
			require.Contains(t, err.Error(), tt.wantErr)
		})
	}
}

// TestCompleteMoRIIOWriteModeGuards covers the WRITE-mode / parallel-dispatch
// preconditions added by the WRITE-mode sidecar commit: WRITE mode needs a
// routable decode pod IP, and concurrent dispatch is WRITE-mode-only.
func TestCompleteMoRIIOWriteModeGuards(t *testing.T) {
	// When MoRIIOFeatureEnabled is false (dormant), ALL MoRI-IO flags should
	// be rejected with the dormant feature message.
	if !MoRIIOFeatureEnabled {
		t.Run("dormant feature rejects write-mode", func(t *testing.T) {
			opts := NewOptions()
			opts.MoRIIOWriteMode = true
			opts.MoRIIODecodePodIP = testDecodeHostIP
			err := opts.Complete()
			require.Error(t, err)
			require.Contains(t, err.Error(), "not yet enabled")
		})
		t.Run("dormant feature rejects dp-size > 1", func(t *testing.T) {
			opts := NewOptions()
			opts.MoRIIODPSize = 8 // non-default, affects routing
			err := opts.Complete()
			require.Error(t, err)
			require.Contains(t, err.Error(), "not yet enabled")
		})
		t.Run("dormant feature rejects remote-hosts", func(t *testing.T) {
			opts := NewOptions()
			opts.MoRIIORemoteHosts = []string{testPrefillHostIP1, testPrefillHostIP2}
			opts.MoRIIODPSize = 16
			opts.MoRIIODPSizeLocal = 8
			err := opts.Complete()
			require.Error(t, err)
			require.Contains(t, err.Error(), "not yet enabled")
		})
		t.Run("dormant feature rejects dp-size-local > 0", func(t *testing.T) {
			opts := NewOptions()
			opts.MoRIIODPSizeLocal = 8
			err := opts.Complete()
			require.Error(t, err)
			require.Contains(t, err.Error(), "not yet enabled")
		})
		t.Skip("MoRI-IO feature is dormant; skipping enabled-mode tests")
	}

	t.Run("write-mode without pod IP errors", func(t *testing.T) {
		opts := NewOptions()
		opts.MoRIIOWriteMode = true
		opts.MoRIIODecodePodIP = ""
		require.ErrorContains(t, opts.Complete(), "--moriio-local-pod-ip")
	})

	t.Run("write-mode with pod IP passes", func(t *testing.T) {
		opts := NewOptions()
		opts.MoRIIOWriteMode = true
		opts.MoRIIODecodePodIP = testDecodeHostIP
		require.NoError(t, opts.Complete())
	})

	t.Run("parallel-dispatch requires write-mode", func(t *testing.T) {
		opts := NewOptions()
		opts.MoRIIOParallelDispatch = true
		opts.MoRIIOWriteMode = false
		require.ErrorContains(t, opts.Complete(), "--moriio-write-mode")
	})
}

func TestModelServerPort(t *testing.T) {
	tests := []struct {
		name  string
		flags []string
		want  string
	}{
		{"default", nil, "http://localhost:8200"},
		{"CLI", []string{"--model-server-port=9000"}, "http://localhost:9000"},
		{"inline YAML", []string{"--configuration={model-server-port: 8203}"}, "http://localhost:8203"},
		{"file YAML", []string{"--configuration-file=" + writeTempYAML(t, "port.yaml", "model-server-port: 8203")}, "http://localhost:8203"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			opts, fs := newTestOptions(t)
			require.NoError(t, fs.Parse(tt.flags))
			require.NoError(t, opts.Complete())
			require.NoError(t, opts.Validate())
			require.Equal(t, tt.want, opts.DecoderURL.String())
		})
	}
}

func TestModelServerPortFlagBeatsYAML(t *testing.T) {
	for _, value := range []string{"9000", "8200"} {
		t.Run(value, func(t *testing.T) {
			opts, fs := newTestOptions(t)
			require.NoError(t, fs.Parse([]string{
				"--model-server-port=" + value,
				"--configuration={model-server-port: 8203}",
			}))
			require.NoError(t, opts.Complete())
			require.NoError(t, opts.Validate())
			require.Equal(t, "http://localhost:"+value, opts.DecoderURL.String())
		})
	}
}

func TestModelServerPortRejectsLegacyFlag(t *testing.T) {
	_, fs := newTestOptions(t)
	require.ErrorContains(t, fs.Parse([]string{"--vllm-port=9001"}), "unknown flag: --vllm-port")
}

func TestModelServerPortRejectsLegacyYAML(t *testing.T) {
	tests := []struct {
		name  string
		flags []string
	}{
		{"inline", []string{"--configuration={vllm-port: 9001}"}},
		{"file", []string{"--configuration-file=" + writeTempYAML(t, "legacy.yaml", "vllm-port: 9001")}},
		{"mixed keys", []string{"--configuration={model-server-port: 8203, vllm-port: 9001}"}},
		{"zero value", []string{"--configuration={vllm-port: 0}"}},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			opts, fs := newTestOptions(t)
			require.NoError(t, fs.Parse(tt.flags))
			require.ErrorContains(t, opts.Complete(), "vllm-port")
		})
	}
}

func TestMetricsCertDirYAML(t *testing.T) {
	opts, testPFlagSet := newTestOptions(t)
	yaml := "{metrics-cert-dir: /etc/metrics-certs}"
	setFlag(t, testPFlagSet, inlineConfiguration, &yaml)
	require.NoError(t, testPFlagSet.Parse(nil))

	require.NoError(t, opts.Complete())
	require.Equal(t, "/etc/metrics-certs", opts.MetricsCertDir)
}

// A CLI flag overrides the metrics-cert-dir YAML key.
func TestMetricsCertDirFlagBeatsYAML(t *testing.T) {
	opts, testPFlagSet := newTestOptions(t)
	yaml := "{metrics-cert-dir: /etc/metrics-certs}"
	setFlag(t, testPFlagSet, inlineConfiguration, &yaml)
	setFlag(t, testPFlagSet, metricsCertDir, "/etc/cli-flag-certs")
	require.NoError(t, testPFlagSet.Parse(nil))

	require.NoError(t, opts.Complete())
	require.Equal(t, "/etc/cli-flag-certs", opts.MetricsCertDir)
}

func TestCompleteTLSConfiguration(t *testing.T) {
	tests := []struct {
		name                         string
		enableTLS                    []string
		tlsInsecureSkipVerify        []string
		modelServerPort              string
		expectedDecoderURL           string
		expectedUseTLSForPrefiller   bool
		expectedUseTLSForDecoder     bool
		expectedInsecureForPrefiller bool
		expectedInsecureForDecoder   bool
	}{
		{
			name:                         "no TLS configuration",
			enableTLS:                    []string{},
			tlsInsecureSkipVerify:        []string{},
			modelServerPort:              "8001",
			expectedDecoderURL:           "http://localhost:8001",
			expectedUseTLSForPrefiller:   false,
			expectedUseTLSForDecoder:     false,
			expectedInsecureForPrefiller: false,
			expectedInsecureForDecoder:   false,
		},
		{
			name:                         "prefiller TLS only",
			enableTLS:                    []string{"prefiller"},
			tlsInsecureSkipVerify:        []string{},
			modelServerPort:              "8001",
			expectedDecoderURL:           "http://localhost:8001",
			expectedUseTLSForPrefiller:   true,
			expectedUseTLSForDecoder:     false,
			expectedInsecureForPrefiller: false,
			expectedInsecureForDecoder:   false,
		},
		{
			name:                         "decoder TLS only",
			enableTLS:                    []string{"decoder"},
			tlsInsecureSkipVerify:        []string{},
			modelServerPort:              "8001",
			expectedDecoderURL:           "https://localhost:8001",
			expectedUseTLSForPrefiller:   false,
			expectedUseTLSForDecoder:     true,
			expectedInsecureForPrefiller: false,
			expectedInsecureForDecoder:   false,
		},
		{
			name:                         "both stages TLS",
			enableTLS:                    []string{"prefiller", "decoder"},
			tlsInsecureSkipVerify:        []string{},
			modelServerPort:              "9000",
			expectedDecoderURL:           "https://localhost:9000",
			expectedUseTLSForPrefiller:   true,
			expectedUseTLSForDecoder:     true,
			expectedInsecureForPrefiller: false,
			expectedInsecureForDecoder:   false,
		},
		{
			name:                         "TLS with insecure skip verify",
			enableTLS:                    []string{"prefiller", "decoder"},
			tlsInsecureSkipVerify:        []string{"prefiller", "decoder"},
			modelServerPort:              "8001",
			expectedDecoderURL:           "https://localhost:8001",
			expectedUseTLSForPrefiller:   true,
			expectedUseTLSForDecoder:     true,
			expectedInsecureForPrefiller: true,
			expectedInsecureForDecoder:   true,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			opts := NewOptions()
			opts.enableTLS = tt.enableTLS
			opts.tlsInsecureSkipVerify = tt.tlsInsecureSkipVerify
			opts.modelServerPort = tt.modelServerPort

			err := opts.Complete()
			if err != nil {
				t.Fatalf("Complete() unexpected error: %v", err)
			}

			// Verify configuration fields
			if opts.UseTLSForPrefiller != tt.expectedUseTLSForPrefiller {
				t.Errorf("UseTLSForPrefiller = %v, want %v", opts.UseTLSForPrefiller, tt.expectedUseTLSForPrefiller)
			}
			if opts.UseTLSForDecoder != tt.expectedUseTLSForDecoder {
				t.Errorf("UseTLSForDecoder = %v, want %v", opts.UseTLSForDecoder, tt.expectedUseTLSForDecoder)
			}
			if opts.InsecureSkipVerifyForPrefiller != tt.expectedInsecureForPrefiller {
				t.Errorf("InsecureSkipVerifyForPrefiller = %v, want %v", opts.InsecureSkipVerifyForPrefiller, tt.expectedInsecureForPrefiller)
			}
			if opts.InsecureSkipVerifyForDecoder != tt.expectedInsecureForDecoder {
				t.Errorf("InsecureSkipVerifyForDecoder = %v, want %v", opts.InsecureSkipVerifyForDecoder, tt.expectedInsecureForDecoder)
			}
			if opts.DecoderURL == nil || opts.DecoderURL.String() != tt.expectedDecoderURL {
				t.Errorf("TargetURL = %v, want %v", opts.DecoderURL, tt.expectedDecoderURL)
			}

		})
	}
}

func TestCompleteTLSServingProfile(t *testing.T) {
	tests := []struct {
		name                 string
		flags                []string
		expectedMinVersion   uint16
		expectedCipherSuites []uint16
		expectedError        string
	}{
		{
			name: "valid profile",
			flags: []string{
				"--tls-min-version=VersionTLS13",
				"--tls-cipher-suites=TLS_ECDHE_RSA_WITH_AES_128_GCM_SHA256,TLS_ECDHE_RSA_WITH_AES_256_GCM_SHA384",
			},
			expectedMinVersion: tls.VersionTLS13,
			expectedCipherSuites: []uint16{
				tls.TLS_ECDHE_RSA_WITH_AES_128_GCM_SHA256,
				tls.TLS_ECDHE_RSA_WITH_AES_256_GCM_SHA384,
			},
		},
		{
			name:          "invalid minimum version",
			flags:         []string{"--tls-min-version=VersionTLS14"},
			expectedError: `invalid tls-min-version "VersionTLS14"`,
		},
		{
			name:          "TLS 1.0 below the floor",
			flags:         []string{"--tls-min-version=VersionTLS10"},
			expectedError: `below the TLS 1.2 minimum`,
		},
		{
			name:          "TLS 1.1 below the floor",
			flags:         []string{"--tls-min-version=VersionTLS11"},
			expectedError: `below the TLS 1.2 minimum`,
		},
		{
			name:               "VersionTLS12",
			flags:              []string{"--tls-min-version=VersionTLS12"},
			expectedMinVersion: tls.VersionTLS12,
		},
		{
			name:          "TLS1.2 is not a version name",
			flags:         []string{"--tls-min-version=TLS1.2"},
			expectedError: "unknown TLS version",
		},
		{
			name:          "lowercase versiontls12",
			flags:         []string{"--tls-min-version=versiontls12"},
			expectedError: "unknown TLS version",
		},
		{
			name:                 "single cipher",
			flags:                []string{"--tls-cipher-suites=TLS_ECDHE_RSA_WITH_AES_128_GCM_SHA256"},
			expectedCipherSuites: []uint16{tls.TLS_ECDHE_RSA_WITH_AES_128_GCM_SHA256},
		},
		{
			name:                 "leading space cipher",
			flags:                []string{"--tls-cipher-suites= TLS_ECDHE_RSA_WITH_AES_128_GCM_SHA256"},
			expectedCipherSuites: []uint16{tls.TLS_ECDHE_RSA_WITH_AES_128_GCM_SHA256},
		},
		{
			name:  "space after comma",
			flags: []string{"--tls-cipher-suites=TLS_ECDHE_RSA_WITH_AES_128_GCM_SHA256, TLS_ECDHE_RSA_WITH_AES_256_GCM_SHA384"},
			expectedCipherSuites: []uint16{
				tls.TLS_ECDHE_RSA_WITH_AES_128_GCM_SHA256,
				tls.TLS_ECDHE_RSA_WITH_AES_256_GCM_SHA384,
			},
		},
		{
			name:                 "trailing comma",
			flags:                []string{"--tls-cipher-suites=TLS_ECDHE_RSA_WITH_AES_128_GCM_SHA256,"},
			expectedCipherSuites: []uint16{tls.TLS_ECDHE_RSA_WITH_AES_128_GCM_SHA256},
		},
		{
			// Stays nil so tls.Config falls back to its defaults; a non-nil empty slice would disable every TLS 1.2 suite.
			name:  "only empty elements",
			flags: []string{"--tls-cipher-suites=,"},
		},
		{
			name:  "unset",
			flags: []string{},
		},
		{
			name:                 "legacy CHACHA20 alias",
			flags:                []string{"--tls-cipher-suites=TLS_ECDHE_RSA_WITH_CHACHA20_POLY1305"},
			expectedCipherSuites: []uint16{tls.TLS_ECDHE_RSA_WITH_CHACHA20_POLY1305_SHA256},
		},
		{
			name:          "invalid cipher suite",
			flags:         []string{"--tls-cipher-suites=FAKE_CIPHER_SUITE"},
			expectedError: `invalid tls-cipher-suites: Cipher suite FAKE_CIPHER_SUITE not supported or doesn't exist`,
		},
		{
			name:          "insecure cipher suite",
			flags:         []string{"--tls-cipher-suites=TLS_RSA_WITH_RC4_128_SHA"},
			expectedError: `invalid tls-cipher-suites: insecure cipher suite "TLS_RSA_WITH_RC4_128_SHA"`,
		},
		{
			name:          "insecure cipher suite among secure ones",
			flags:         []string{"--tls-cipher-suites=TLS_ECDHE_RSA_WITH_AES_128_GCM_SHA256,TLS_ECDHE_RSA_WITH_AES_128_CBC_SHA256"},
			expectedError: `invalid tls-cipher-suites: insecure cipher suite "TLS_ECDHE_RSA_WITH_AES_128_CBC_SHA256"`,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			opts, flagSet := newTestOptions(t)
			require.NoError(t, flagSet.Parse(tt.flags))

			err := opts.Complete()
			if tt.expectedError != "" {
				require.ErrorContains(t, err, tt.expectedError)
				return
			}

			require.NoError(t, err)
			require.Equal(t, tt.expectedMinVersion, opts.TLSMinVersion)
			require.Equal(t, tt.expectedCipherSuites, opts.TLSCipherSuites)
		})
	}
}

func TestCompleteTLSServingProfileFromYAML(t *testing.T) {
	opts, flagSet := newTestOptions(t)
	require.NoError(t, flagSet.Parse([]string{
		`--configuration={tls-min-version: VersionTLS12, tls-cipher-suites: [TLS_ECDHE_RSA_WITH_AES_128_GCM_SHA256]}`,
	}))

	require.NoError(t, opts.Complete())
	require.Equal(t, uint16(tls.VersionTLS12), opts.TLSMinVersion)
	require.Equal(t, []uint16{tls.TLS_ECDHE_RSA_WITH_AES_128_GCM_SHA256}, opts.TLSCipherSuites)
}

func TestCompleteTLSServingProfileFromYAMLSpacePadded(t *testing.T) {
	opts, flagSet := newTestOptions(t)
	require.NoError(t, flagSet.Parse([]string{
		`--configuration={tls-cipher-suites: [" TLS_ECDHE_RSA_WITH_AES_128_GCM_SHA256"]}`,
	}))

	require.NoError(t, opts.Complete())
	require.Equal(t, []uint16{tls.TLS_ECDHE_RSA_WITH_AES_128_GCM_SHA256}, opts.TLSCipherSuites)
}

// TestResolveHostsToIPs tests the DNS resolution helper function that
// automatically converts hostnames to IP addresses at startup, enabling
// LWS-compatible pod addressing (DNS names instead of hardcoded IPs).
func TestResolveHostsToIPs(t *testing.T) {
	t.Run("empty list returns empty", func(t *testing.T) {
		result, err := resolveHostsToIPs(nil)
		require.NoError(t, err)
		require.Empty(t, result)

		result, err = resolveHostsToIPs([]string{})
		require.NoError(t, err)
		require.Empty(t, result)
	})

	t.Run("raw IPv4 addresses are passed through", func(t *testing.T) {
		hosts := []string{testPrefillHostIP1}
		result, err := resolveHostsToIPs(hosts)
		require.NoError(t, err)
		require.Equal(t, []string{testPrefillHostIP1}, result)
	})

	t.Run("raw IPv6 addresses are passed through", func(t *testing.T) {
		hosts := []string{testLoopbackIPv6}
		result, err := resolveHostsToIPs(hosts)
		require.NoError(t, err)
		require.Equal(t, []string{testLoopbackIPv6}, result)
	})

	t.Run("localhost resolves to IP", func(t *testing.T) {
		hosts := []string{testLocalHostname}
		result, err := resolveHostsToIPs(hosts)
		require.NoError(t, err)
		require.Len(t, result, 1)
		// localhost should resolve to 127.0.0.1 or ::1
		require.True(t, result[0] == testLoopbackIP || result[0] == testLoopbackIPv6,
			"expected localhost to resolve to 127.0.0.1 or ::1, got %s", result[0])
	})

	t.Run("mixed IPs and hostnames both work", func(t *testing.T) {
		hosts := []string{testPrefillHostIP1, testLocalHostname}
		result, err := resolveHostsToIPs(hosts)
		require.NoError(t, err)
		require.Len(t, result, 2)
		require.Equal(t, testPrefillHostIP1, result[0])
		// localhost resolves to 127.0.0.1 or ::1
		require.True(t, result[1] == testLoopbackIP || result[1] == testLoopbackIPv6)
	})

	t.Run("multiple DNS names resolve correctly", func(t *testing.T) {
		hosts := []string{testLocalHostname, testLocalHostname}
		result, err := resolveHostsToIPs(hosts)
		require.NoError(t, err)
		require.Len(t, result, 2)
		for _, h := range result {
			require.True(t, h == testLoopbackIP || h == testLoopbackIPv6,
				"expected resolved IP, got %s", h)
		}
	})

	t.Run("unresolvable hostname errors", func(t *testing.T) {
		hosts := []string{"this-hostname-does-not-exist-12345.invalid"}
		_, err := resolveHostsToIPs(hosts)
		require.Error(t, err)
		require.Contains(t, err.Error(), "failed to resolve")
	})
}

// TestCompleteAutomaticDNSResolution tests that DNS hostnames in
// --moriio-remote-hosts and --moriio-decode-hosts are automatically resolved
// to IPs at startup, aligning with LWS (LeaderWorkerSet) patterns.
func TestCompleteAutomaticDNSResolution(t *testing.T) {
	if !MoRIIOFeatureEnabled {
		t.Skip("MoRI-IO feature is dormant; skipping DNS resolution tests")
	}

	t.Run("raw IP addresses are passed through", func(t *testing.T) {
		opts := NewOptions()
		opts.MoRIIOWriteMode = true
		opts.MoRIIODecodePodIP = testDecodeHostIP
		opts.MoRIIODPSize = 16
		opts.MoRIIODPSizeLocal = 8
		opts.MoRIIORemoteHosts = []string{testPrefillHostIP1, testPrefillHostIP2}
		opts.MoRIIODecodeHosts = []string{testDecodeHostIP, testDecodeHostIP2}
		require.NoError(t, opts.Complete())
		// IPs should be passed through unchanged
		require.Equal(t, []string{testPrefillHostIP1, testPrefillHostIP2}, opts.MoRIIORemoteHosts)
		require.Equal(t, []string{testDecodeHostIP, testDecodeHostIP2}, opts.MoRIIODecodeHosts)
	})

	t.Run("localhost automatically resolves to IP", func(t *testing.T) {
		opts := NewOptions()
		opts.MoRIIOWriteMode = true
		opts.MoRIIODecodePodIP = testDecodeHostIP
		opts.MoRIIODPSize = 8
		opts.MoRIIODPSizeLocal = 8
		opts.MoRIIORemoteHosts = []string{testLocalHostname}
		opts.MoRIIODecodeHosts = []string{testLocalHostname}
		require.NoError(t, opts.Complete())
		// localhost should be automatically resolved to an IP
		require.True(t, opts.MoRIIORemoteHosts[0] == testLoopbackIP || opts.MoRIIORemoteHosts[0] == testLoopbackIPv6)
		require.True(t, opts.MoRIIODecodeHosts[0] == testLoopbackIP || opts.MoRIIODecodeHosts[0] == testLoopbackIPv6)
	})

	t.Run("unresolvable hostname errors", func(t *testing.T) {
		opts := NewOptions()
		opts.MoRIIOWriteMode = true
		opts.MoRIIODecodePodIP = testDecodeHostIP
		opts.MoRIIODPSize = 8
		opts.MoRIIORemoteHosts = []string{"unresolvable-host-xyz.invalid"}
		err := opts.Complete()
		require.Error(t, err)
		require.Contains(t, err.Error(), "resolving --moriio-remote-hosts")
	})

	t.Run("local-pod-ip raw IP is passed through", func(t *testing.T) {
		opts := NewOptions()
		opts.MoRIIOWriteMode = true
		opts.MoRIIODecodePodIP = testDecodeHostIP
		opts.MoRIIODPSize = 8
		opts.MoRIIODPSizeLocal = 8
		require.NoError(t, opts.Complete())
		require.Equal(t, testDecodeHostIP, opts.MoRIIODecodePodIP)
	})

	t.Run("local-pod-ip DNS name resolves to IP", func(t *testing.T) {
		opts := NewOptions()
		opts.MoRIIOWriteMode = true
		opts.MoRIIODecodePodIP = testLocalHostname
		opts.MoRIIODPSize = 8
		opts.MoRIIODPSizeLocal = 8
		require.NoError(t, opts.Complete())
		require.True(t, opts.MoRIIODecodePodIP == testLoopbackIP || opts.MoRIIODecodePodIP == testLoopbackIPv6)
	})

	t.Run("local-pod-ip unresolvable hostname errors", func(t *testing.T) {
		opts := NewOptions()
		opts.MoRIIOWriteMode = true
		opts.MoRIIODecodePodIP = "unresolvable-host-xyz.invalid"
		opts.MoRIIODPSize = 8
		err := opts.Complete()
		require.Error(t, err)
		require.Contains(t, err.Error(), "resolving --moriio-local-pod-ip")
	})
}

// TestWideEPScenarios tests both 1P1D and 2P2D Wide-EP configurations to ensure
// automatic DNS resolution works correctly in both single-pod and multi-pod scenarios.
func TestWideEPScenarios(t *testing.T) {
	if !MoRIIOFeatureEnabled {
		t.Skip("MoRI-IO feature is dormant; skipping Wide-EP scenario tests")
	}

	// Scenario 1: 1P1D (DP=EP=8, TP=1, intra-node single pod)
	// This is the simplest Wide-EP case: all 8 DP ranks on a single pod pair.
	t.Run("1P1D DP=8 intra-node (no remote hosts)", func(t *testing.T) {
		opts := NewOptions()
		opts.MoRIIOWriteMode = true
		opts.MoRIIODecodePodIP = testPrefillHostIP1
		opts.MoRIIODPSize = 8
		opts.MoRIIOTPSize = 1
		// No remote hosts needed for single-pod 1P1D
		opts.MoRIIORemoteHosts = nil
		opts.MoRIIODecodeHosts = nil
		opts.MoRIIODPSizeLocal = 0 // Not needed for single pod

		require.NoError(t, opts.Complete())
		// Verify config is set correctly for 1P1D
		require.Equal(t, 8, opts.MoRIIODPSize)
		require.Equal(t, 1, opts.MoRIIOTPSize)
		require.Empty(t, opts.MoRIIORemoteHosts)
		require.Empty(t, opts.MoRIIODecodeHosts)
	})

	// Scenario 2: 2P2D (DP=EP=16, TP=1, inter-node multi-pod)
	// Two prefill pods + two decode pods, each with 8 DP ranks.
	// Both raw IPs and DNS names are supported.
	t.Run("2P2D DP=16 inter-node with IPs (static deployment)", func(t *testing.T) {
		opts := NewOptions()
		opts.MoRIIOWriteMode = true
		opts.MoRIIODecodePodIP = testDecodeHostIP
		opts.MoRIIODPSize = 16
		opts.MoRIIOTPSize = 1
		opts.MoRIIODPSizeLocal = 8
		// Raw IPs work for static IP deployments
		opts.MoRIIORemoteHosts = []string{testPrefillHostIP1, testPrefillHostIP2}
		opts.MoRIIODecodeHosts = []string{testDecodeHostIP, testDecodeHostIP2}

		require.NoError(t, opts.Complete())
		// IPs should be passed through unchanged
		require.Equal(t, []string{testPrefillHostIP1, testPrefillHostIP2}, opts.MoRIIORemoteHosts)
		require.Equal(t, []string{testDecodeHostIP, testDecodeHostIP2}, opts.MoRIIODecodeHosts)
	})

	t.Run("2P2D DP=16 inter-node with DNS names (LWS pattern)", func(t *testing.T) {
		opts := NewOptions()
		opts.MoRIIOWriteMode = true
		opts.MoRIIODecodePodIP = testDecodeHostIP
		opts.MoRIIODPSize = 16
		opts.MoRIIOTPSize = 1
		opts.MoRIIODPSizeLocal = 8
		// Use localhost as a resolvable DNS name for testing
		opts.MoRIIORemoteHosts = []string{testLocalHostname, testLocalHostname}
		opts.MoRIIODecodeHosts = []string{testLocalHostname, testLocalHostname}

		require.NoError(t, opts.Complete())
		// DNS names should be resolved to IPs
		require.Len(t, opts.MoRIIORemoteHosts, 2)
		require.Len(t, opts.MoRIIODecodeHosts, 2)
		// All entries should now be IPs (127.0.0.1 or ::1)
		for _, h := range opts.MoRIIORemoteHosts {
			require.True(t, h == testLoopbackIP || h == testLoopbackIPv6,
				"expected resolved IP, got %s", h)
		}
		for _, h := range opts.MoRIIODecodeHosts {
			require.True(t, h == testLoopbackIP || h == testLoopbackIPv6,
				"expected resolved IP, got %s", h)
		}
	})

	// Validation tests for multi-pod configuration invariants
	t.Run("2P2D validation: dp-size must be divisible by dp-size-local", func(t *testing.T) {
		opts := NewOptions()
		opts.MoRIIOWriteMode = true
		opts.MoRIIODecodePodIP = testDecodeHostIP
		opts.MoRIIODPSize = 15 // Not divisible by 8
		opts.MoRIIODPSizeLocal = 8
		opts.MoRIIORemoteHosts = []string{testPrefillHostIP1, testPrefillHostIP2}

		err := opts.Complete()
		require.Error(t, err)
		require.Contains(t, err.Error(), "must be divisible")
	})

	t.Run("2P2D validation: host count must match pod count", func(t *testing.T) {
		opts := NewOptions()
		opts.MoRIIOWriteMode = true
		opts.MoRIIODecodePodIP = testDecodeHostIP
		opts.MoRIIODPSize = 16
		opts.MoRIIODPSizeLocal = 8
		// 3 hosts but dp-size/dp-size-local = 2 pods
		opts.MoRIIORemoteHosts = []string{testPrefillHostIP1, testPrefillHostIP2, "10.0.0.3"}

		err := opts.Complete()
		require.Error(t, err)
		require.Contains(t, err.Error(), "count of hosts must match")
	})

	t.Run("2P2D validation: dp-size-local required for multi-host", func(t *testing.T) {
		opts := NewOptions()
		opts.MoRIIOWriteMode = true
		opts.MoRIIODecodePodIP = testDecodeHostIP
		opts.MoRIIODPSize = 16
		opts.MoRIIODPSizeLocal = 0 // Missing!
		opts.MoRIIORemoteHosts = []string{testPrefillHostIP1, testPrefillHostIP2}

		err := opts.Complete()
		require.Error(t, err)
		require.Contains(t, err.Error(), "dp-size-local")
	})
}
