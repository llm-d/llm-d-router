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

/*
Copyright 2025 The llm-d Authors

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
	"context"
	"errors"
	"fmt"
	"strings"
	"sync"
	"sync/atomic"
	"time"

	"github.com/go-logr/logr/funcr"
	. "github.com/onsi/ginkgo/v2" //nolint:revive
	. "github.com/onsi/gomega"    //nolint:revive

	"github.com/llm-d/llm-d-router/pkg/common/observability/logging"
	"github.com/llm-d/llm-d-router/pkg/common/routing"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/apis/meta/v1/unstructured"
	"k8s.io/apimachinery/pkg/labels"
	"k8s.io/apimachinery/pkg/runtime"
	"k8s.io/apimachinery/pkg/runtime/schema"
	dynamicfake "k8s.io/client-go/dynamic/fake"
	clientfeatures "k8s.io/client-go/features"
	clientfeaturestesting "k8s.io/client-go/features/testing"
	clienttesting "k8s.io/client-go/testing"
	"k8s.io/client-go/tools/cache"
	"k8s.io/utils/set"
)

// newTestAllowlistValidator creates an enabled validator with a fake Kubernetes client.
func newTestAllowlistValidator() *AllowlistValidator {
	GinkgoHelper()
	clientfeaturestesting.SetFeatureDuringTest(GinkgoTB(), clientfeatures.WatchListClient, false)
	poolGVR := schema.GroupVersionResource{Group: routing.InferencePoolAPIGroup, Version: "v1", Resource: inferencePoolResource}
	podGVR := schema.GroupVersionResource{Version: "v1", Resource: "pods"}
	client := dynamicfake.NewSimpleDynamicClientWithCustomListKinds(runtime.NewScheme(), map[schema.GroupVersionResource]string{
		poolGVR: "InferencePoolList",
		podGVR:  "PodList",
	})
	validator := &AllowlistValidator{
		enabled:        true,
		dynamicClient:  client,
		namespace:      "test",
		poolName:       "test",
		gvr:            poolGVR,
		allowedTargets: set.New[string](),
		podInformers:   make(map[string]cache.SharedInformer),
		podStopChans:   make(map[string]chan struct{}),
		poolPorts:      make(map[string][]string),
		stopCh:         make(chan struct{}),
	}
	return validator
}

// newTestPodInformer returns a pod informer whose store already holds pods.
// The allowlist is rebuilt from the store, so the informer need not run.
func newTestPodInformer(pods ...*unstructured.Unstructured) cache.SharedInformer {
	GinkgoHelper()
	informer := cache.NewSharedInformer(&cache.ListWatch{}, &unstructured.Unstructured{}, 0)
	for _, pod := range pods {
		Expect(informer.GetStore().Add(pod)).To(Succeed())
	}
	return informer
}

func newTestPhasePod(name, podIP, phase string) *unstructured.Unstructured {
	return &unstructured.Unstructured{Object: map[string]interface{}{
		"apiVersion": "v1",
		"kind":       "Pod",
		"metadata":   map[string]interface{}{"name": name, "namespace": "test"},
		"status":     map[string]interface{}{"podIP": podIP, "phase": phase},
	}}
}

var _ = Describe("AllowlistValidator", func() {
	Context("lifecycle", func() {
		var validator *AllowlistValidator

		BeforeEach(func() {
			validator = newTestAllowlistValidator()
			DeferCleanup(validator.Stop)
		})

		It("should reject repeated starts and allow repeated stops", func() {
			ctx := newTestContext()
			Expect(validator.Start(ctx)).To(Succeed())
			Expect(validator.Start(ctx)).To(HaveOccurred())
			validator.Stop()
			Expect(validator.Stop).ToNot(Panic())
			Expect(validator.Start(ctx)).To(HaveOccurred())
		})

		It("should stop concurrently without creating more pod informers", func() {
			Expect(validator.Start(newTestContext())).To(Succeed())
			validator.createPodInformer(validator.poolName, labels.Everything(), []string{"8000"})
			validator.podInformersMu.RLock()
			podInformer := validator.podInformers[validator.poolName]
			validator.podInformersMu.RUnlock()
			Eventually(podInformer.HasSynced, 3*time.Second, 10*time.Millisecond).Should(BeTrue())

			var callers sync.WaitGroup
			for range 8 {
				callers.Add(1)
				go func() {
					defer callers.Done()
					validator.Stop()
					validator.createPodInformer(validator.poolName, labels.Everything(), []string{"8000"})
				}()
			}
			callers.Wait()
			Eventually(validator.poolInformer.IsStopped, 3*time.Second, 10*time.Millisecond).Should(BeTrue())
			Eventually(podInformer.IsStopped, 3*time.Second, 10*time.Millisecond).Should(BeTrue())
			Expect(validator.podInformers).To(BeEmpty())
			Expect(validator.podStopChans).To(BeEmpty())
		})
	})

	DescribeTable("should interrupt cache synchronization", func(stopValidator bool) {
		validator := newTestAllowlistValidator()
		client := validator.dynamicClient.(*dynamicfake.FakeDynamicClient)
		listStarted := make(chan struct{}, 1)
		client.PrependReactor("list", inferencePoolResource, func(clienttesting.Action) (bool, runtime.Object, error) {
			select {
			case listStarted <- struct{}{}:
			default:
			}
			return true, nil, errors.New("pool list failed")
		})
		ctx, cancel := context.WithCancel(newTestContext())
		done := make(chan struct{})
		var startErr error
		go func() {
			defer close(done)
			startErr = validator.Start(ctx)
		}()
		DeferCleanup(func() {
			cancel()
			validator.Stop()
			Eventually(done, time.Second).Should(BeClosed())
		})
		Eventually(listStarted, 3*time.Second).Should(Receive())
		if stopValidator {
			validator.Stop()
		} else {
			cancel()
		}
		Eventually(done, time.Second).Should(BeClosed())
		Expect(startErr).To(HaveOccurred())
		Expect(validator.stopCh).To(BeClosed())
		if !stopValidator {
			Expect(startErr).To(MatchError(context.Canceled))
		}
	},
		Entry("when the context is canceled", false),
		Entry("when the validator is stopped", true),
	)

	Context("when the InferencePool is redelivered", func() {
		var (
			validator *AllowlistValidator
			client    *dynamicfake.FakeDynamicClient
			pool      *unstructured.Unstructured
		)
		podGVR := schema.GroupVersionResource{Version: "v1", Resource: "pods"}

		podLists := func() int {
			lists := 0
			for _, action := range client.Actions() {
				if action.GetVerb() == "list" && action.GetResource() == podGVR {
					lists++
				}
			}
			return lists
		}

		BeforeEach(func() {
			validator = newTestAllowlistValidator()
			DeferCleanup(validator.Stop)
			client = validator.dynamicClient.(*dynamicfake.FakeDynamicClient)
			ctx := context.Background()
			pool = &unstructured.Unstructured{Object: map[string]interface{}{
				"apiVersion": routing.InferencePoolAPIGroup + "/v1",
				"kind":       "InferencePool",
				"metadata":   map[string]interface{}{"name": "test", "namespace": "test"},
				"spec": map[string]interface{}{
					"selector":    map[string]interface{}{"matchLabels": map[string]interface{}{"app": "vllm"}},
					"targetPorts": []interface{}{map[string]interface{}{"number": int64(8000)}},
				},
			}}
			_, err := client.Resource(validator.gvr).Namespace("test").Create(ctx, pool, metav1.CreateOptions{})
			Expect(err).ToNot(HaveOccurred())
			for i, ip := range []string{"10.244.1.1", "10.244.1.2", "10.244.1.3"} {
				pod := &unstructured.Unstructured{Object: map[string]interface{}{
					"apiVersion": "v1",
					"kind":       "Pod",
					"metadata": map[string]interface{}{
						"name": fmt.Sprintf("pod-%d", i), "namespace": "test",
						"labels": map[string]interface{}{"app": "vllm"},
					},
					"status": map[string]interface{}{"podIP": ip},
				}}
				_, err := client.Resource(podGVR).Namespace("test").Create(ctx, pod, metav1.CreateOptions{})
				Expect(err).ToNot(HaveOccurred())
			}
			Expect(validator.Start(newTestContext())).To(Succeed())
			Eventually(func() bool {
				return validator.IsAllowed("10.244.1.1:8000") && validator.IsAllowed("10.244.1.2:8000") &&
					validator.IsAllowed("10.244.1.3:8000")
			}, 3*time.Second, 10*time.Millisecond).Should(BeTrue())
		})

		It("should keep the pod informer when a resync redelivers the unchanged pool", func() {
			listsBefore := podLists()
			validator.podInformersMu.RLock()
			informerBefore := validator.podInformers["test"]
			validator.podInformersMu.RUnlock()

			// A resync calls the update handler with the cached pool as both old and new.
			cached, exists, err := validator.poolInformer.GetStore().GetByKey("test/test")
			Expect(err).ToNot(HaveOccurred())
			Expect(exists).To(BeTrue())
			validator.onInferencePoolUpdate(cached, cached)

			validator.podInformersMu.RLock()
			informerAfter := validator.podInformers["test"]
			validator.podInformersMu.RUnlock()
			Expect(informerAfter).To(BeIdenticalTo(informerBefore))
			Consistently(podLists, 200*time.Millisecond, 10*time.Millisecond).Should(Equal(listsBefore))
			Expect(validator.IsAllowed("10.244.1.2:8000")).To(BeTrue())
		})

		It("should keep the pod informer when only the pool status changes", func() {
			listsBefore := podLists()
			validator.podInformersMu.RLock()
			informerBefore := validator.podInformers["test"]
			validator.podInformersMu.RUnlock()

			updated := pool.DeepCopy()
			updated.SetResourceVersion("2")
			Expect(unstructured.SetNestedSlice(updated.Object,
				[]interface{}{map[string]interface{}{"parentRef": map[string]interface{}{"name": "gateway"}}},
				"status", "parents")).To(Succeed())
			validator.onInferencePoolUpdate(pool, updated)

			validator.podInformersMu.RLock()
			informerAfter := validator.podInformers["test"]
			validator.podInformersMu.RUnlock()
			Expect(informerAfter).To(BeIdenticalTo(informerBefore))
			Consistently(podLists, 200*time.Millisecond, 10*time.Millisecond).Should(Equal(listsBefore))
			Expect(validator.IsAllowed("10.244.1.2:8000")).To(BeTrue())
		})

		It("should restart the pod informer when the pool spec changes", func() {
			listsBefore := podLists()
			updated := pool.DeepCopy()
			Expect(unstructured.SetNestedSlice(updated.Object,
				[]interface{}{map[string]interface{}{"number": int64(9000)}}, "spec", "targetPorts")).To(Succeed())
			validator.onInferencePoolUpdate(pool, updated)

			Eventually(podLists, 3*time.Second, 10*time.Millisecond).Should(BeNumerically(">", listsBefore))
			Eventually(func() bool { return validator.IsAllowed("10.244.1.2:9000") },
				3*time.Second, 10*time.Millisecond).Should(BeTrue())
			Expect(validator.IsAllowed("10.244.1.2:8000")).To(BeFalse())
		})

		It("should drop the old pods when the new pool selector matches no pods", func() {
			updated := pool.DeepCopy()
			Expect(unstructured.SetNestedStringMap(updated.Object,
				map[string]string{"app": "other"}, "spec", "selector", "matchLabels")).To(Succeed())
			validator.onInferencePoolUpdate(pool, updated)

			Eventually(func() bool {
				return validator.IsAllowed("10.244.1.2:8000") || validator.IsAllowedHost("10.244.1.2")
			}, 3*time.Second, 10*time.Millisecond).Should(BeFalse())
		})

		It("should follow a pod IP change", func() {
			pod, err := client.Resource(podGVR).Namespace("test").Get(context.Background(), "pod-1", metav1.GetOptions{})
			Expect(err).ToNot(HaveOccurred())
			Expect(unstructured.SetNestedField(pod.Object, "10.244.1.9", "status", "podIP")).To(Succeed())
			_, err = client.Resource(podGVR).Namespace("test").Update(context.Background(), pod, metav1.UpdateOptions{})
			Expect(err).ToNot(HaveOccurred())

			Eventually(func() bool { return validator.IsAllowed("10.244.1.9:8000") },
				3*time.Second, 10*time.Millisecond).Should(BeTrue())
			Expect(validator.IsAllowed("10.244.1.2:8000")).To(BeFalse())
		})
	})

	Context("onPodUpdate", func() {
		It("should rebuild the allowlist only when the pod IP changes", func() {
			validator := newTestAllowlistValidator()
			var rebuilds atomic.Int32
			validator.logger = funcr.New(func(_, args string) {
				if strings.Contains(args, `"rebuilt allowlist"`) {
					rebuilds.Add(1)
				}
			}, funcr.Options{Verbosity: logging.TRACE})
			pod := &unstructured.Unstructured{Object: map[string]interface{}{
				"metadata": map[string]interface{}{"name": "pod-0", "namespace": "test"},
				"status":   map[string]interface{}{"podIP": "10.244.1.1"},
			}}

			// A resync redelivers the cached pod as both old and new.
			validator.onPodUpdate(pod, pod)
			Expect(rebuilds.Load()).To(BeZero())

			moved := pod.DeepCopy()
			Expect(unstructured.SetNestedField(moved.Object, "10.244.1.9", "status", "podIP")).To(Succeed())
			validator.onPodUpdate(pod, moved)
			Expect(rebuilds.Load()).To(Equal(int32(1)))
		})
	})

	Context("when a pod reaches a terminal phase", func() {
		var validator *AllowlistValidator

		BeforeEach(func() {
			validator = newTestAllowlistValidator()
			validator.poolPorts["test"] = []string{"8000"}
		})

		rebuild := func(pods ...*unstructured.Unstructured) {
			validator.podInformers["test"] = newTestPodInformer(pods...)
			validator.rebuildAllowlist()
		}

		DescribeTable("should not admit the pod",
			func(phase string) {
				rebuild(newTestPhasePod("pod-0", "10.244.1.1", phase))
				Expect(validator.IsAllowed("10.244.1.1:8000")).To(BeFalse())
				Expect(validator.IsAllowedHost("10.244.1.1")).To(BeFalse())
				Expect(validator.IsAllowedHost("pod-0")).To(BeFalse())
			},
			Entry("Failed", "Failed"),
			Entry("Succeeded", "Succeeded"),
		)

		It("should still admit a Running pod", func() {
			rebuild(newTestPhasePod("pod-0", "10.244.1.1", "Running"))
			Expect(validator.IsAllowed("10.244.1.1:8000")).To(BeTrue())
			Expect(validator.IsAllowedHost("10.244.1.1")).To(BeTrue())
			Expect(validator.IsAllowedHost("pod-0")).To(BeTrue())
		})

		It("should remove the pod when it turns Failed without changing its IP", func() {
			running := newTestPhasePod("pod-0", "10.244.1.1", "Running")
			informer := newTestPodInformer(running)
			validator.podInformers["test"] = informer
			validator.rebuildAllowlist()
			Expect(validator.IsAllowed("10.244.1.1:8000")).To(BeTrue())

			failed := running.DeepCopy()
			Expect(unstructured.SetNestedField(failed.Object, "Failed", "status", "phase")).To(Succeed())
			// The informer updates its store before it fans out the update.
			Expect(informer.GetStore().Update(failed)).To(Succeed())
			validator.onPodUpdate(running, failed)

			Expect(validator.IsAllowed("10.244.1.1:8000")).To(BeFalse())
			Expect(validator.IsAllowedHost("10.244.1.1")).To(BeFalse())
		})
	})

	Context("when SSRF protection is disabled", func() {
		var validator *AllowlistValidator

		BeforeEach(func() {
			var err error
			validator, err = NewAllowlistValidator(false, routing.InferencePoolAPIGroup, "test-namespace", "test-pool")
			Expect(err).ToNot(HaveOccurred())
		})

		It("should allow all targets", func() {
			Expect(validator.IsAllowed("malicious.example.com:8080")).To(BeTrue())
			Expect(validator.IsAllowed("10.0.0.1:8000")).To(BeTrue())
			Expect(validator.IsAllowed("http://evil.host/ssrf")).To(BeTrue())
			Expect(validator.IsAllowedHost("malicious.example.com")).To(BeTrue())
		})
	})

	Context("poolSelector", func() {
		It("should extract selector from GA InferencePool (matchLabels)", func() {
			av := &AllowlistValidator{
				gvr: schema.GroupVersionResource{
					Group:    routing.InferencePoolAPIGroup,
					Version:  "v1",
					Resource: "inferencepools",
				},
			}
			pool := &unstructured.Unstructured{
				Object: map[string]interface{}{
					"apiVersion": "inference.networking.k8s.io/v1",
					"kind":       "InferencePool",
					"metadata":   map[string]interface{}{"name": "test-pool"},
					"spec": map[string]interface{}{
						"selector": map[string]interface{}{
							"matchLabels": map[string]interface{}{
								"app.kubernetes.io/name": "my-model",
								"component":              "serving",
							},
						},
					},
				},
			}

			selector, err := av.poolSelector(pool)
			Expect(err).ToNot(HaveOccurred())
			Expect(selector.String()).To(SatisfyAll(
				ContainSubstring("app.kubernetes.io/name=my-model"),
				ContainSubstring("component=serving"),
			))
		})

		It("should fail for GA pool with flat selector (no matchLabels)", func() {
			av := &AllowlistValidator{
				gvr: schema.GroupVersionResource{
					Group:    routing.InferencePoolAPIGroup,
					Version:  "v1",
					Resource: "inferencepools",
				},
			}
			pool := &unstructured.Unstructured{
				Object: map[string]interface{}{
					"apiVersion": "inference.networking.k8s.io/v1",
					"kind":       "InferencePool",
					"metadata":   map[string]interface{}{"name": "test-pool"},
					"spec": map[string]interface{}{
						"selector": map[string]interface{}{
							"app": "my-model",
						},
					},
				},
			}

			_, err := av.poolSelector(pool)
			Expect(err).To(HaveOccurred())
			Expect(err.Error()).To(ContainSubstring("matchLabels"))
		})

		It("should fail when spec is missing", func() {
			av := &AllowlistValidator{
				gvr: schema.GroupVersionResource{
					Group:    routing.InferencePoolAPIGroup,
					Version:  "v1",
					Resource: "inferencepools",
				},
			}
			pool := &unstructured.Unstructured{
				Object: map[string]interface{}{
					"apiVersion": "inference.networking.k8s.io/v1",
					"kind":       "InferencePool",
					"metadata":   map[string]interface{}{"name": "test-pool"},
				},
			}

			_, err := av.poolSelector(pool)
			Expect(err).To(HaveOccurred())
			Expect(err.Error()).To(ContainSubstring("spec"))
		})

		It("should fail when selector is missing", func() {
			av := &AllowlistValidator{
				gvr: schema.GroupVersionResource{
					Group:    routing.InferencePoolAPIGroup,
					Version:  "v1",
					Resource: "inferencepools",
				},
			}
			pool := &unstructured.Unstructured{
				Object: map[string]interface{}{
					"apiVersion": "inference.networking.k8s.io/v1",
					"kind":       "InferencePool",
					"metadata":   map[string]interface{}{"name": "test-pool"},
					"spec":       map[string]interface{}{},
				},
			}

			_, err := av.poolSelector(pool)
			Expect(err).To(HaveOccurred())
			Expect(err.Error()).To(ContainSubstring("selector"))
		})
	})

	Context("poolTargetPorts", func() {
		gaValidator := &AllowlistValidator{
			gvr: schema.GroupVersionResource{
				Group:    routing.InferencePoolAPIGroup,
				Version:  "v1",
				Resource: "inferencepools",
			},
		}

		It("should extract every target port from GA InferencePool", func() {
			pool := &unstructured.Unstructured{
				Object: map[string]interface{}{
					"spec": map[string]interface{}{
						"targetPorts": []interface{}{
							map[string]interface{}{"number": int64(8000)},
							map[string]interface{}{"number": int64(8001)},
						},
					},
				},
			}

			ports, err := gaValidator.poolTargetPorts(pool)
			Expect(err).ToNot(HaveOccurred())
			Expect(ports).To(Equal([]string{"8000", "8001"}))
		})

		It("should extract targetPortNumber from deprecated alpha InferencePool", func() {
			av := &AllowlistValidator{
				gvr: schema.GroupVersionResource{
					Group:    "inference.networking.x-k8s.io",
					Version:  "v1alpha2",
					Resource: "inferencepools",
				},
			}
			pool := &unstructured.Unstructured{
				Object: map[string]interface{}{
					"spec": map[string]interface{}{"targetPortNumber": int64(8000)},
				},
			}

			ports, err := av.poolTargetPorts(pool)
			Expect(err).ToNot(HaveOccurred())
			Expect(ports).To(Equal([]string{"8000"}))
		})

		It("should fail when GA InferencePool has no target ports", func() {
			pool := &unstructured.Unstructured{
				Object: map[string]interface{}{
					"spec": map[string]interface{}{"targetPorts": []interface{}{}},
				},
			}

			_, err := gaValidator.poolTargetPorts(pool)
			Expect(err).To(HaveOccurred())
			Expect(err.Error()).To(ContainSubstring("targetPorts"))
		})
	})

	Context("when SSRF protection is enabled", func() {
		var validator *AllowlistValidator

		BeforeEach(func() {
			validator = &AllowlistValidator{
				enabled:        true,
				namespace:      "test-namespace",
				allowedTargets: set.New[string](),
				allowedHosts:   set.New[string](),
			}
			pod := &unstructured.Unstructured{
				Object: map[string]interface{}{
					"metadata": map[string]interface{}{"name": "valid-pod"},
					"status":   map[string]interface{}{"podIP": "10.244.1.100"},
				},
			}
			validator.addPodToAllowlist(pod, "test-pool", []string{"8000", "8001"})
		})

		It("should reject the inference.networking.x-k8s.io pool group", func() {
			_, err := NewAllowlistValidator(true, "inference.networking.x-k8s.io", "test-namespace", "test-pool")
			Expect(err).To(MatchError(ContainSubstring("pool-group must be")))
		})

		It("should allow pod addresses on each target port", func() {
			Expect(validator.IsAllowed("10.244.1.100:8000")).To(BeTrue())
			Expect(validator.IsAllowed("10.244.1.100:8001")).To(BeTrue())
			Expect(validator.IsAllowed("valid-pod:8000")).To(BeTrue())
			Expect(validator.IsAllowed("http://10.244.1.100:8000")).To(BeTrue())
		})

		It("should block allowlisted hosts on ports outside the pool target ports", func() {
			Expect(validator.IsAllowed("10.244.1.100:9090")).To(BeFalse())
			Expect(validator.IsAllowed("valid-pod:9999")).To(BeFalse())
		})

		It("should allow pod hosts on any port when checked by host", func() {
			Expect(validator.IsAllowedHost("10.244.1.100")).To(BeTrue())
			Expect(validator.IsAllowedHost("valid-pod")).To(BeTrue())
			Expect(validator.IsAllowedHost("10.0.0.1")).To(BeFalse())
			Expect(validator.IsAllowedHost("evil-pod")).To(BeFalse())
			Expect(validator.IsAllowedHost("")).To(BeFalse())
		})

		It("should block targets without a port", func() {
			Expect(validator.IsAllowed("10.244.1.100")).To(BeFalse())
			Expect(validator.IsAllowed("valid-pod")).To(BeFalse())
		})

		It("should block targets not in the allowlist", func() {
			Expect(validator.IsAllowed("malicious.example.com:8080")).To(BeFalse())
			Expect(validator.IsAllowed("10.0.0.1:8000")).To(BeFalse())
			Expect(validator.IsAllowed("evil-pod:8000")).To(BeFalse())
		})

		It("should bracket IPv6 pod addresses", func() {
			pod := &unstructured.Unstructured{
				Object: map[string]interface{}{
					"metadata": map[string]interface{}{"name": "v6-pod"},
					"status":   map[string]interface{}{"podIP": "fd00::1"},
				},
			}
			validator.addPodToAllowlist(pod, "test-pool", []string{"8000"})
			Expect(validator.IsAllowed("[fd00::1]:8000")).To(BeTrue())
			Expect(validator.IsAllowed("[fd00::1]:9090")).To(BeFalse())
		})

		It("should parse host:port correctly", func() {
			// Test host:port format parsing
			Expect(routing.ExtractHost("10.244.1.100:8000")).To(Equal("10.244.1.100"))
			Expect(routing.ExtractHost("valid-pod:8000")).To(Equal("valid-pod"))
			// Just hostname (no port)
			Expect(routing.ExtractHost("valid-pod")).To(Equal("valid-pod"))
			// IPv6 addresses (net.SplitHostPort handles these correctly
			Expect(routing.ExtractHost("[::1]:8000")).To(Equal(testLoopbackIPv6))
			// IPv6 without port
			Expect(routing.ExtractHost(testLoopbackIPv6)).To(Equal(testLoopbackIPv6))
		})
	})
})
