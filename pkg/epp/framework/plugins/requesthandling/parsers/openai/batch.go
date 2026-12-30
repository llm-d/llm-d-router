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

package openai

import (
	"bytes"
	"encoding/json"
	"strconv"

	reqcommon "github.com/llm-d/llm-d-router/pkg/common/request"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/common/request"
)

// completionProgress tracks the first output for each prompt on one stream.
// Only the handler touches the bitmap. No request or response bytes are retained.
type completionProgress struct {
	prompts, n, remaining int
	first                 uint64
	extra                 []uint64
}

func batchObserver(req *request.CompletionsRequest, payload request.PayloadMap) func([]byte) bool {
	// vLLM prepends embedding inputs to the text prompts. Their count is
	// opaque here, so text choice indices alone cannot settle the batch.
	if payload[reqcommon.FieldPromptEmbeds] != nil {
		return waitForStreamEnd
	}
	prompt := &req.Prompt
	count := max(len(prompt.Strings), len(prompt.TokenIDs))
	if count < 2 {
		return nil
	}
	n := 1
	if v, ok := reqcommon.FieldValue(payload, reqcommon.FieldN); ok {
		var err error
		n, err = reqcommon.NonNegativeInt(v)
		if err != nil || n < 1 {
			return waitForStreamEnd
		}
	}
	// Echoed prompt text can precede generated output.
	if !req.EchoDisabled() {
		return waitForStreamEnd
	}
	p := &completionProgress{prompts: count, n: n, remaining: count}
	if count > 64 {
		p.extra = make([]uint64, (count-1)/64)
	}
	return p.observe
}

func waitForStreamEnd([]byte) bool { return false }

func (p *completionProgress) observe(chunk []byte) bool {
	for line := range bytes.SplitSeq(chunk, []byte{'\n'}) {
		data, ok := reqcommon.SSEDataPayload(bytes.TrimSuffix(line, []byte{'\r'}))
		if !ok || reqcommon.SSEIsDone(data) {
			continue
		}
		var choices json.RawMessage
		valid, _ := reqcommon.VisitJSONObjectBytes(data, func(key []byte, raw json.RawMessage) error {
			if string(key) == reqcommon.FieldChoices {
				choices = raw
			}
			return nil
		})
		if !valid || len(choices) == 0 {
			continue
		}
		_, _ = reqcommon.VisitJSONArrayElements(choices, p.observeChoice)
		if p.remaining == 0 {
			return true
		}
	}
	return false
}

func (p *completionProgress) observeChoice(choice json.RawMessage) error {
	var index json.RawMessage
	var text, finished bool
	_, _ = reqcommon.VisitJSONObjectBytes(choice, func(key []byte, raw json.RawMessage) error {
		switch string(key) {
		case reqcommon.FieldIndex:
			index = raw
		case reqcommon.FieldText:
			text = len(raw) > 2 && raw[0] == '"'
		case reqcommon.FieldFinishReason:
			finished = len(raw) > 2 && raw[0] == '"'
		}
		return nil
	})
	if (!text && !finished) || len(index) == 0 || index[0] < '0' || index[0] > '9' {
		return nil
	}
	i, err := strconv.Atoi(string(index))
	if err != nil {
		return nil
	}
	// vLLM flattens the choices for each prompt into n consecutive indices.
	prompt := i / p.n
	if prompt >= p.prompts {
		return nil
	}
	word := &p.first
	if prompt >= 64 {
		word = &p.extra[prompt/64-1]
	}
	bit := uint64(1) << (prompt % 64)
	if *word&bit == 0 {
		*word |= bit
		p.remaining--
	}
	return nil
}
