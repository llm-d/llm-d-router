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

package e2e

import (
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"regexp"
	"strings"
	"time"

	"github.com/onsi/ginkgo/v2"
	"github.com/onsi/gomega"
	"github.com/openai/openai-go"
	"github.com/openai/openai-go/option"
	"github.com/openai/openai-go/packages/param"

	infextv1a2 "github.com/llm-d/llm-d-router/apix/v1alpha2"
	reqcommon "github.com/llm-d/llm-d-router/pkg/common/request"
	"github.com/llm-d/llm-d-router/pkg/epp/metadata"
	"github.com/llm-d/llm-d-router/test/e2e/utils/k8s"
	"github.com/llm-d/llm-d-router/test/e2e/utils/metrics"
	"github.com/llm-d/llm-d-router/test/e2e/utils/response"
	"github.com/llm-d/llm-d-router/test/e2e/utils/standalone"
	testutils "github.com/llm-d/llm-d-router/test/utils"
)

func newOpenAIClient() *openai.Client {
	c := openai.NewClient(option.WithBaseURL(fmt.Sprintf("http://localhost:%d/v1", getPort())))
	return &c
}

// servedDataParallelRankHeader carries the data-parallel rank that served a
// response from a simulator started with --data-parallel-single-port.
const servedDataParallelRankHeader = "x-inference-dp-rank"

// rankEndpoint is one data-parallel rank of a model server pod.
type rankEndpoint struct {
	pod, rank string
}

// servedRank returns the rank endpoint a response came from.
func servedRank(resp *http.Response) rankEndpoint {
	rank := resp.Header.Get(servedDataParallelRankHeader)
	gomega.Expect(rank).Should(gomega.BeElementOf("0", "1"))
	return rankEndpoint{pod: resp.Header.Get("x-inference-pod"), rank: rank}
}

// runCompletionServedRank runs a completion and returns the rank endpoint that
// served it.
func runCompletionServedRank(prompt string) rankEndpoint {
	return servedRank(doCompletion(prompt, simModelName)) //nolint:bodyclose // the client reads and closes the body
}

// runSGLangGenerateServedRank runs a request on SGLang's /generate and returns
// the rank endpoint that served it.
func runSGLangGenerateServedRank(prompt string) rankEndpoint {
	body := mustMarshal(map[string]any{
		"text":            prompt,
		"sampling_params": map[string]any{"max_new_tokens": echoOutputTokens},
	})
	resp, raw := doRequest(reqcommon.PathSGLangGenerate, body) //nolint:bodyclose // doRequest closes the body
	gomega.Expect(resp.StatusCode).Should(gomega.Equal(http.StatusOK), string(raw))

	var out struct {
		Text string `json:"text"`
	}
	gomega.Expect(json.Unmarshal(raw, &out)).To(gomega.Succeed())
	gomega.Expect(out.Text).Should(gomega.Equal(prompt))
	return servedRank(resp)
}

// eppPickedRanks returns the rank endpoint the EPP picked under profile for
// each request, in the order it handled them. It reads the EPP log, so the
// router must have one EPP pod and use rankLoggingConfig.
func eppPickedRanks(router *standalone.Router, profile string) []rankEndpoint {
	eppPods := k8s.GetPodNames(testConfig, router.Selector, getNamespace())
	gomega.Expect(eppPods).Should(gomega.HaveLen(1))

	pattern := regexp.MustCompile(`"` + profile + `":\s*\["[^"/]*/([^"]*)-rank-\d+ \(dataParallelRank=(\d+)\)"`)
	var picked []rankEndpoint
	for _, line := range logLinesContaining(testutils.PodLogs(testConfig, getNamespace(), eppPods[0]), "Request handled") {
		if match := pattern.FindStringSubmatch(line); match != nil {
			picked = append(picked, rankEndpoint{pod: match[1], rank: match[2]})
		}
	}
	return picked
}

func extractInferenceHeaders(httpResp *http.Response) (string, string, string) {
	return httpResp.Header.Get("x-inference-namespace"),
		httpResp.Header.Get("x-inference-pod"),
		httpResp.Header.Get("x-inference-port")
}

func generateAndCheckLoad(count int) {
	nsName := getNamespace()
	for range count {
		prefillPods, decodePods := k8s.GetModelServerPods(testConfig, podSelector, prefillSelector, decodeSelector, nsName)
		gomega.Expect(prefillPods).Should(gomega.BeEmpty())
		gomega.Expect(decodePods).Should(gomega.HaveLen(1))

		nsHdr, podHdr, _ := runCompletion(simplePrompt, simModelName)
		gomega.Expect(nsHdr).Should(gomega.Equal(nsName))
		gomega.Expect(podHdr).Should(gomega.Equal(decodePods[0]))

		nsHdr, podHdr, _ = runChatCompletion(simplePrompt, simModelName)
		gomega.Expect(nsHdr).Should(gomega.Equal(nsName))
		gomega.Expect(podHdr).Should(gomega.Equal(decodePods[0]))

		nsHdr, podHdr, _ = runEmbeddings(singleEmbedding, simModelName)
		gomega.Expect(nsHdr).Should(gomega.Equal(nsName))
		gomega.Expect(podHdr).Should(gomega.Equal(decodePods[0]))

		nsHdr, podHdr, _ = runEmbeddings(doubleEmbedding, simModelName)
		gomega.Expect(nsHdr).Should(gomega.Equal(nsName))
		gomega.Expect(podHdr).Should(gomega.Equal(decodePods[0]))
	}
}

// doPost sends a POST request with a JSON body to the given path, asserts HTTP 200,
// and returns the x-inference-namespace, x-inference-pod headers and the response body.
func doPost(path, body string, extraHeaders map[string]string) (string, string, []byte) {
	req, err := http.NewRequest(http.MethodPost, fmt.Sprintf("http://localhost:%d%s", getPort(), path), strings.NewReader(body))
	gomega.Expect(err).ShouldNot(gomega.HaveOccurred())
	req.Header.Set("Content-Type", "application/json")
	for k, v := range extraHeaders {
		req.Header.Set(k, v)
	}
	resp, err := http.DefaultClient.Do(req)
	gomega.Expect(err).ShouldNot(gomega.HaveOccurred())
	defer func() {
		gomega.Expect(resp.Body.Close()).ToNot(gomega.HaveOccurred())
	}()
	gomega.Expect(resp.StatusCode).Should(gomega.Equal(http.StatusOK))

	respBody, err := io.ReadAll(resp.Body)
	gomega.Expect(err).ShouldNot(gomega.HaveOccurred())

	return resp.Header.Get("x-inference-namespace"), resp.Header.Get("x-inference-pod"), respBody
}

// tokenCompletionBody builds a completion request whose prompt is count token IDs starting at first, so the EPP and the
// model server hash the same tokens without a tokenizer. The one output token does not fill another cache block.
func tokenCompletionBody(first, count int) string {
	tokenIDs := make([]int, count)
	for i := range tokenIDs {
		tokenIDs[i] = first + i
	}
	return string(mustMarshal(map[string]any{
		"model":      simModelName,
		"prompt":     tokenIDs,
		"max_tokens": 1,
	}))
}

// doPostWithError sends a POST request with a JSON body to the given path
// and returns the status code and the response body.
func doPostWithError(path, body string, extraHeaders map[string]string) (int, []byte) {
	req, err := http.NewRequest(http.MethodPost, fmt.Sprintf("http://localhost:%d%s", getPort(), path), strings.NewReader(body))
	gomega.Expect(err).ShouldNot(gomega.HaveOccurred())
	req.Header.Set("Content-Type", "application/json")
	for k, v := range extraHeaders {
		req.Header.Set(k, v)
	}
	resp, err := http.DefaultClient.Do(req)
	gomega.Expect(err).ShouldNot(gomega.HaveOccurred())
	defer func() {
		gomega.Expect(resp.Body.Close()).ToNot(gomega.HaveOccurred())
	}()

	respBody, err := io.ReadAll(resp.Body)
	gomega.Expect(err).ShouldNot(gomega.HaveOccurred())

	return resp.StatusCode, respBody
}

func runCompletion(prompt string, theModel openai.CompletionNewParamsModel) (string, string, string) {
	return extractInferenceHeaders(doCompletion(prompt, theModel)) //nolint:bodyclose // the client reads and closes the body
}

// doCompletion runs a completion, checks that the reply echoes the prompt, and
// returns the HTTP response.
func doCompletion(prompt string, theModel openai.CompletionNewParamsModel) *http.Response {
	var httpResp *http.Response

	completionParams := openai.CompletionNewParams{
		Prompt: openai.CompletionNewParamsPromptUnion{
			OfString: openai.String(prompt),
		},
		Model: theModel,
	}

	ginkgo.By(fmt.Sprintf("Sending Completion Request: (port %d) %#v", getPort(), completionParams))

	resp, err := newOpenAIClient().Completions.New(testConfig.Context, completionParams, option.WithResponseInto(&httpResp), option.WithRequestTimeout(readyTimeout))

	ginkgo.By(fmt.Sprintf("Verifying Completion Response: %#v", resp))

	gomega.Expect(err).ShouldNot(gomega.HaveOccurred())
	gomega.Expect(resp.Choices).Should(gomega.HaveLen(1))
	gomega.Expect(resp.Choices[0].FinishReason).Should(gomega.Equal(openai.CompletionChoiceFinishReasonStop))
	gomega.Expect(resp.Choices[0].Text).Should(gomega.Equal(prompt))

	return httpResp
}

// runCompletionWithModelRewrite POSTs a raw completion request carrying incomingModel in the
// body. When targetModel is non-empty it is sent as the x-llm-d-model-name-rewrite header,
// forcing EPP to rewrite the body's model field before forwarding. incomingModel is not a
// name the model server recognizes on its own, so a 200 response with the rewritten model
// echoed back proves EPP actually rewrote the body rather than passing it through.
func runCompletionWithModelRewrite(prompt, incomingModel, targetModel string) string {
	body := fmt.Sprintf(`{"model":%q,"prompt":%q,"max_tokens":%d}`, incomingModel, prompt, echoOutputTokens)
	headers := map[string]string{}
	if targetModel != "" {
		headers[metadata.ModelNameRewriteKey] = targetModel
	}
	_, _, respBody := doPost("/v1/completions", body, headers)

	var resp struct {
		Model string `json:"model"`
	}
	gomega.Expect(json.Unmarshal(respBody, &resp)).ShouldNot(gomega.HaveOccurred())

	return resp.Model
}

// tryRequestTimeout caps each individual probe in tryCompletion and tryChatCompletion
// so a stalled request cannot consume an outer Eventually budget without retrying.
const tryRequestTimeout = 10 * time.Second

// tryCompletion is like runCompletion for simModelName but returns an error instead
// of asserting, intended for use inside Eventually blocks where transient failures are acceptable.
func tryCompletion(prompt string) (string, string, string, error) {
	var httpResp *http.Response
	completionParams := openai.CompletionNewParams{
		Prompt: openai.CompletionNewParamsPromptUnion{OfString: openai.String(prompt)},
		Model:  simModelName,
	}
	resp, err := newOpenAIClient().Completions.New(
		testConfig.Context,
		completionParams,
		option.WithResponseInto(&httpResp),
		// Disable client retries so Eventually/MustPassRepeatedly observe every 5xx failure.
		option.WithMaxRetries(0),
		option.WithRequestTimeout(min(tryRequestTimeout, readyTimeout)),
	)
	if err != nil {
		return "", "", "", err
	}
	if httpResp == nil {
		return "", "", "", errors.New("missing http response")
	}
	if len(resp.Choices) != 1 {
		return "", "", "", fmt.Errorf("expected 1 choice, got %d", len(resp.Choices))
	}
	if resp.Choices[0].FinishReason != openai.CompletionChoiceFinishReasonStop {
		return "", "", "", fmt.Errorf("expected finish reason %q, got %q",
			openai.CompletionChoiceFinishReasonStop, resp.Choices[0].FinishReason)
	}
	if resp.Choices[0].Text != prompt {
		return "", "", "", fmt.Errorf("expected echoed prompt, got %q", resp.Choices[0].Text)
	}
	ns, pod, port := extractInferenceHeaders(httpResp)
	return ns, pod, port, nil
}

// By Hoeffding's inequality, in a batch of rolloutBatchSize independent selections at
// fixed weights, a target's share strays more than rolloutTolerance from
// weight/totalWeight with probability at most
// 2*exp(-2*rolloutBatchSize*rolloutTolerance^2), about 3e-8.
const (
	rolloutBatchSize = 400
	rolloutTolerance = 0.15
)

// expectRolloutSplit checks the share of completions that each target's Pods serve.
// podModels maps a Pod name to the model it serves. Batches are retried because the
// EPP observes a rewrite update asynchronously.
func expectRolloutSplit(podModels map[string]string, targets []infextv1a2.TargetModel) {
	var totalWeight int32
	weights := make([]string, len(targets))
	for i, target := range targets {
		totalWeight += *target.Weight
		weights[i] = fmt.Sprintf("%s=%d", target.ModelRewrite, *target.Weight)
	}
	ginkgo.By("Sending completions until the split matches " + strings.Join(weights, ", "))

	gomega.Eventually(func(g gomega.Gomega) {
		served := map[string]int{}
		for range rolloutBatchSize {
			_, pod, _, err := tryCompletion(simplePrompt)
			g.Expect(err).NotTo(gomega.HaveOccurred())
			served[podModels[pod]]++
		}
		g.Expect(served).To(gomega.HaveLen(len(targets)), "served by model: %v", served)
		for _, target := range targets {
			g.Expect(served).To(gomega.HaveKey(target.ModelRewrite), "served by model: %v", served)
			share := float64(served[target.ModelRewrite]) / rolloutBatchSize
			want := float64(*target.Weight) / float64(totalWeight)
			g.Expect(share).To(gomega.BeNumerically("~", want, rolloutTolerance), "served by model: %v", served)
		}
	}, testConfig.ReadyTimeout, testConfig.Interval).Should(gomega.Succeed())
}

func runChatCompletion(prompt, modelName string) (string, string, string) {
	var httpResp *http.Response

	params := openai.ChatCompletionNewParams{
		Messages: []openai.ChatCompletionMessageParamUnion{
			openai.UserMessage(prompt),
		},
		Model: modelName,
	}
	resp, err := newOpenAIClient().Chat.Completions.New(testConfig.Context, params, option.WithResponseInto(&httpResp))
	gomega.Expect(err).ShouldNot(gomega.HaveOccurred())
	gomega.Expect(resp.Choices).Should(gomega.HaveLen(1))
	gomega.Expect(resp.Choices[0].FinishReason).Should(gomega.Equal("stop"))
	gomega.Expect(resp.Choices[0].Message.Content).Should(gomega.Equal(prompt))

	return extractInferenceHeaders(httpResp)
}

// tryChatCompletion is like runChatCompletion for simModelName but returns an error instead
// of asserting, intended for use inside Eventually blocks where transient failures are acceptable.
func tryChatCompletion(prompt string) (string, string, string, error) {
	var httpResp *http.Response
	params := openai.ChatCompletionNewParams{
		Messages: []openai.ChatCompletionMessageParamUnion{
			openai.UserMessage(prompt),
		},
		Model: simModelName,
	}
	resp, err := newOpenAIClient().Chat.Completions.New(
		testConfig.Context,
		params,
		option.WithResponseInto(&httpResp),
		// Disable client retries so Eventually/MustPassRepeatedly observe every 5xx failure.
		option.WithMaxRetries(0),
		option.WithRequestTimeout(min(tryRequestTimeout, readyTimeout)),
	)
	if err != nil {
		return "", "", "", err
	}
	if httpResp == nil {
		return "", "", "", errors.New("missing http response")
	}
	if len(resp.Choices) != 1 {
		return "", "", "", fmt.Errorf("expected 1 choice, got %d", len(resp.Choices))
	}
	if resp.Choices[0].FinishReason != "stop" {
		return "", "", "", fmt.Errorf("expected finish reason %q, got %q",
			"stop", resp.Choices[0].FinishReason)
	}
	if resp.Choices[0].Message.Content != prompt {
		return "", "", "", fmt.Errorf("expected echoed prompt, got %q", resp.Choices[0].Message.Content)
	}
	ns, pod, port := extractInferenceHeaders(httpResp)
	return ns, pod, port, nil
}

func runEmbeddings(embeddings []string, modelName string) (string, string, string) {
	var httpResp *http.Response

	input := openai.EmbeddingNewParamsInputUnion{}
	if len(embeddings) == 1 {
		input.OfString = param.NewOpt(embeddings[0])
	} else {
		input.OfArrayOfStrings = embeddings
	}

	params := openai.EmbeddingNewParams{
		Input: input,
		Model: modelName,
	}
	resp, err := newOpenAIClient().Embeddings.New(testConfig.Context, params, option.WithResponseInto(&httpResp))
	gomega.Expect(err).ShouldNot(gomega.HaveOccurred())
	gomega.Expect(resp.Data).Should(gomega.HaveLen(len(embeddings)))

	return extractInferenceHeaders(httpResp)
}

// runRawChatCompletion POSTs the given JSON body to /v1/chat/completions and returns
// the x-inference-namespace and x-inference-pod response headers.
func runRawChatCompletion(body string) (string, string) {
	ns, pod, _ := doPost("/v1/chat/completions", body, nil)
	return ns, pod
}

// imageItemJSON builds the JSON fragment for one image_url content block.
func imageItemJSON(url string, i int) string {
	return fmt.Sprintf(`{"type":"image_url","image_url":{"url":%q},"uuid":"image-%d"}`, url, i)
}

// videoItemJSON builds the JSON fragment for one video_url content block.
func videoItemJSON(url string) string {
	return fmt.Sprintf(`{"type":"video_url","video_url":{"url":%q}}`, url)
}

// inlineAudioItemJSON builds the JSON fragment for one input_audio content block.
func inlineAudioItemJSON(data string) string {
	return fmt.Sprintf(`{"type":"input_audio","input_audio":{"data":%q,"format":"wav"}}`, data)
}

// imageEmbedsItemJSON builds the JSON fragment for one image_embeds content block.
func imageEmbedsItemJSON(embeds string, i int) string {
	return fmt.Sprintf(`{"type":"image_embeds","image_embeds":%q,"uuid":"embedded-image-%d"}`, embeds, i)
}

// chatCompletionBody assembles a chat-completions request body from pre-built
// content-item JSON fragments plus a trailing text prompt. maxTokens is
// omitted when zero.
func chatCompletionBody(prompt string, maxTokens int, items []string) string {
	prefix := strings.Join(items, ",")
	if len(items) > 0 {
		prefix += ","
	}
	body := fmt.Sprintf(`{"model":%q,"messages":[{"role":"user","content":[%s{"type":"text","text":%q}]}]`,
		simModelName, prefix, prompt)
	if maxTokens > 0 {
		body += fmt.Sprintf(`,"max_tokens":%d`, maxTokens)
	}
	return body + "}"
}

// runChatCompletionWithImages sends a multimodal chat completion request with one or more image_url
// content blocks. When called with no arguments it defaults to testImageURL (single image).
// Each image is assigned a uuid derived from its index.
// Returns the namespace and pod name from the response headers.
func runChatCompletionWithImages(imageURLs ...string) (string, string) {
	if len(imageURLs) == 0 {
		imageURLs = []string{testImageURL}
	}
	ginkgo.By(fmt.Sprintf("Sending Multimodal Chat Completion Request with %d images", len(imageURLs)))
	items := make([]string, len(imageURLs))
	for i, u := range imageURLs {
		items[i] = imageItemJSON(u, i)
	}
	return runRawChatCompletion(chatCompletionBody("Describe what you see.", 150, items))
}

// runChatCompletionWithImageEmbeds sends a chat completion request with an image_embeds content block
// carrying a pre-encoded tensor. image_embeds is not a recognised multimodal type for encode
// disaggregation, so the request routes like a text request (decode-only or prefill-decode).
// Returns the namespace and pod name from the response headers.
func runChatCompletionWithImageEmbeds() (string, string) {
	ginkgo.By("Sending Chat Completion Request with image_embeds")
	return runRawChatCompletion(chatCompletionBody("Describe this embedded image:", 0, []string{imageEmbedsItemJSON(testImageEmbeds, 1)}))
}

// runChatCompletionWithVideos sends a multimodal chat completion request with one or more
// video_url content blocks. When called with no arguments it defaults to testVideoURL.
// Returns the namespace and pod name from the response headers.
func runChatCompletionWithVideos(videoURLs ...string) (string, string) {
	if len(videoURLs) == 0 {
		videoURLs = []string{testVideoURL}
	}
	ginkgo.By(fmt.Sprintf("Sending Multimodal Chat Completion Request with %d videos", len(videoURLs)))
	items := make([]string, len(videoURLs))
	for i, u := range videoURLs {
		items[i] = videoItemJSON(u)
	}
	return runRawChatCompletion(chatCompletionBody("What is happening in these videos?", 0, items))
}

// runChatCompletionWithAudios sends a multimodal chat completion request with one or more
// input_audio content blocks. When called with no arguments it defaults to testAudioData.
// Returns the namespace and pod name from the response headers.
func runChatCompletionWithAudios(audioClips ...string) (string, string) {
	if len(audioClips) == 0 {
		audioClips = []string{testAudioData}
	}
	ginkgo.By(fmt.Sprintf("Sending Multimodal Chat Completion Request with %d audio clips", len(audioClips)))
	items := make([]string, len(audioClips))
	for i, d := range audioClips {
		items[i] = inlineAudioItemJSON(d)
	}
	return runRawChatCompletion(chatCompletionBody("What is being said in these audio clips?", 100, items))
}

// runChatCompletionWithMixedMedia sends a multimodal chat completion request combining
// image_url, input_audio, and video_url content blocks in a single request.
// Returns the namespace and pod name from the response headers.
func runChatCompletionWithMixedMedia(imageURLs, audioClips, videoURLs []string) (string, string) {
	ginkgo.By(fmt.Sprintf("Sending Mixed-Media Chat Completion Request: %d images + %d audio + %d video",
		len(imageURLs), len(audioClips), len(videoURLs)))
	items := make([]string, 0, len(imageURLs)+len(audioClips)+len(videoURLs))
	for i, u := range imageURLs {
		items = append(items, imageItemJSON(u, i))
	}
	for _, d := range audioClips {
		items = append(items, inlineAudioItemJSON(d))
	}
	for _, u := range videoURLs {
		items = append(items, videoItemJSON(u))
	}
	return runRawChatCompletion(chatCompletionBody("Describe everything you see and hear.", 150, items))
}

func runStreamingCompletion(prompt string, theModel openai.CompletionNewParamsModel) (string, string) {
	ginkgo.By(fmt.Sprintf("Sending Streaming Completion Request: (port %d) model=%s", getPort(), theModel))
	body := fmt.Sprintf(`{"model":"%s","prompt":"%s","max_tokens":50,"stream":true}`, theModel, prompt)
	ns, pod, respBody := doPost("/v1/completions", body, nil)
	ginkgo.By(fmt.Sprintf("Streaming Completion received response length: %d bytes", len(respBody)))
	return ns, pod
}

func runStreamingChatCompletion(prompt string) (string, string) {
	ginkgo.By(fmt.Sprintf("Sending Streaming Chat Completion Request: (port %d)", getPort()))
	body := fmt.Sprintf(`{"model":"%s","messages":[{"role":"user","content":"%s"}],"stream":true}`, simModelName, prompt)
	ns, pod, respBody := doPost("/v1/chat/completions", body, nil)
	ginkgo.By(fmt.Sprintf("Streaming Chat Completion received response length: %d bytes", len(respBody)))
	return ns, pod
}

// runCompletionWithCacheThreshold sends a completion request with cache_hit_threshold parameter.
// This triggers the decode-first optimization in the shared-storage connector.
// Returns namespace header, pod header, and the finish reason from the response.
func runCompletionWithCacheThreshold(prompt string, cacheHitThreshold float64, forceCacheThresholdFinishReason bool) (string, string, string) {
	ginkgo.By(fmt.Sprintf("Sending Completion Request with cache_hit_threshold=%v, forceCacheThreshold=%v", cacheHitThreshold, forceCacheThresholdFinishReason))
	body := fmt.Sprintf(`{"model":"%s","prompt":"%s","max_tokens":%d,"cache_hit_threshold":%v}`, simModelName, prompt, echoOutputTokens, cacheHitThreshold)
	extraHeaders := cacheThresholdHeaders(forceCacheThresholdFinishReason)
	ns, pod, respBody := doPost("/v1/completions", body, extraHeaders)
	finishReason := response.ExtractFinishReason(string(respBody))
	ginkgo.By(fmt.Sprintf("Completion Response: ns=%s, pod=%s, finish_reason=%s", ns, pod, finishReason))
	return ns, pod, finishReason
}

// runStreamingCompletionWithCacheThreshold sends a streaming completion request with cache_hit_threshold.
func runStreamingCompletionWithCacheThreshold(prompt string, cacheHitThreshold float64, forceCacheThresholdFinishReason bool) (string, string, string) {
	ginkgo.By(fmt.Sprintf("Sending Streaming Completion Request with cache_hit_threshold=%v, forceCacheThreshold=%v", cacheHitThreshold, forceCacheThresholdFinishReason))
	body := fmt.Sprintf(`{"model":"%s","prompt":"%s","max_tokens":%d,"stream":true,"cache_hit_threshold":%v}`, simModelName, prompt, echoOutputTokens, cacheHitThreshold)
	extraHeaders := cacheThresholdHeaders(forceCacheThresholdFinishReason)
	ns, pod, respBody := doPost("/v1/completions", body, extraHeaders)
	finishReason := response.ExtractFinishReasonFromStreaming(string(respBody))
	ginkgo.By(fmt.Sprintf("Streaming Completion Response: ns=%s, pod=%s, finish_reason=%s", ns, pod, finishReason))
	return ns, pod, finishReason
}

func cacheThresholdHeaders(force bool) map[string]string {
	if force {
		// Forces the simulator to return cache_threshold as the finish_reason.
		return map[string]string{"X-Cache-Threshold-Finish-Reason": "true"}
	}
	return nil
}

func verifyMetrics(infPoolName string, numTargetPorts int) {

	generateAndCheckLoad(10)

	// Send a few errors
	for range 10 {
		doPostWithError("/v1/chat/completions", "an invalid body", nil)
	}

	metricsURL := fmt.Sprintf("http://localhost:%d/metrics", getMetricsPort())

	_, decodePods := k8s.GetModelServerPods(testConfig, podSelector, prefillSelector, decodeSelector, getNamespace())

	// Define the metrics we expect to see
	preset := []string{
		// llm_d metrics
		"llm_d_epp_request_total",
		"llm_d_epp_request_error_total",
		"llm_d_epp_request_duration_seconds",
		"llm_d_epp_request_ntpot_seconds",
		"llm_d_epp_request_size_bytes",
		"llm_d_epp_response_size_bytes",
		"llm_d_epp_request_input_tokens",
		"llm_d_epp_request_output_tokens",
		"llm_d_epp_average_kv_cache_utilization",
		"llm_d_epp_average_queue_size",
		"llm_d_epp_per_endpoint_queue_size",
		"llm_d_epp_request_running",
		"llm_d_epp_ready_endpoints",
		"llm_d_epp_info",
		"llm_d_epp_request_processing_duration_seconds",
		"llm_d_epp_response_processing_duration_seconds",
	}
	expectedMetrics := make([]string, 0, len(preset)+len(decodePods)*numTargetPorts*2)
	expectedMetrics = append(expectedMetrics, preset...)

	for _, modelServerPodName := range decodePods {
		for rank := range numTargetPorts {
			metricQueueSizeNew := fmt.Sprintf(
				"llm_d_epp_per_endpoint_queue_size{model_server_endpoint=\"%s-rank-%d\",name=\"%s\"}",
				modelServerPodName,
				rank,
				infPoolName,
			)
			expectedMetrics = append(expectedMetrics, metricQueueSizeNew)
		}
	}

	gomega.Eventually(func(g gomega.Gomega) {
		theMetrics := metrics.GetMetrics(metricsURL)
		g.Expect(theMetrics).ShouldNot(gomega.BeEmpty())
		metricsAsString := strings.Join(theMetrics, "\n")
		for _, metric := range expectedMetrics {
			g.Expect(metricsAsString).Should(gomega.ContainSubstring(metric))
		}
	}, testConfig.ReadyTimeout, testConfig.Interval).Should(gomega.Succeed())
}
