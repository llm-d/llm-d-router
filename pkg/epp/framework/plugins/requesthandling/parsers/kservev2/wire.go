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

package kservev2

import (
	"encoding/binary"
	"errors"
	"fmt"
	"math"

	"google.golang.org/protobuf/encoding/protowire"

	"github.com/llm-d/llm-d-router/pkg/common/grpc/protoscan"
)

const (
	fieldModelInferReqModelName        protowire.Number = 1
	fieldModelInferReqInputs           protowire.Number = 5
	fieldModelInferReqRawInputContents protowire.Number = 7
	fieldInputTensorName               protowire.Number = 1
	fieldInputTensorDatatype           protowire.Number = 2
	fieldInputTensorShape              protowire.Number = 3
	fieldInputTensorContents           protowire.Number = 5
	fieldContentsBool                  protowire.Number = 1
	fieldContentsInt                   protowire.Number = 2
	fieldContentsInt64                 protowire.Number = 3
	fieldContentsUint                  protowire.Number = 4
	fieldContentsUint64                protowire.Number = 5
	fieldContentsBytes                 protowire.Number = 8
	fieldStreamRespErrorMessage        protowire.Number = 1
	fieldStreamRespInferResponse       protowire.Number = 2

	maxInputTensors   = 1024
	maxTensorRank     = 16
	maxTokenIDs       = 2_097_152
	maxTextInputBytes = 16 << 20
	maxInitialIDCap   = 4096
)

var errInvalidRequest = errors.New("invalid kserve v2 request")

type tensorRole uint8

const (
	roleInputIDs tensorRole = iota
	roleTextInput
	roleInputLengths
	roleRequestOutputLen
	numTensorRoles
)

type tensorNames [numTensorRoles]string

func (n tensorNames) lookup(name []byte) (tensorRole, bool) {
	for i := range numTensorRoles {
		if string(name) == n[i] {
			return i, true
		}
	}
	return 0, false
}

type dataTypeInfo struct {
	contentField      protowire.Number
	byteWidth         int
	maxVarint         uint64
	isSigned, isBytes bool
}

var dataTypes = map[string]dataTypeInfo{
	"INT8":   {fieldContentsInt, 1, math.MaxInt8, true, false},
	"INT16":  {fieldContentsInt, 2, math.MaxInt16, true, false},
	"INT32":  {fieldContentsInt, 4, math.MaxInt32, true, false},
	"INT64":  {fieldContentsInt64, 8, math.MaxInt64, true, false},
	"UINT8":  {fieldContentsUint, 1, math.MaxUint8, false, false},
	"UINT16": {fieldContentsUint, 2, math.MaxUint16, false, false},
	"UINT32": {fieldContentsUint, 4, math.MaxUint32, false, false},
	"UINT64": {fieldContentsUint64, 8, math.MaxUint64, false, false},
	"BYTES":  {fieldContentsBytes, 0, 0, false, true},
}

type matchedTensor struct {
	present, hasContents bool
	index                int
	datatype, rawTensor  []byte
	shape                [2]int
	shapeLen             uint8
}

type parsedModelInferRequest struct {
	modelName, textInput                                          string
	batched, hasInputIDs, hasTextInput, hasInputLength, hasMaxOut bool
	inputIDs                                                      []uint32
	inputLength                                                   uint64
	maxOutputTokens                                               int64
}

func scanModelInferRequest(payload []byte, names tensorNames) (parsedModelInferRequest, error) {
	var modelName []byte
	var numInputs int
	var anyContents bool
	var matched [numTensorRoles]matchedTensor
	var rawContents [][]byte
	err := protoscan.ForEachField(payload, func(num protowire.Number, wt protowire.Type, value, _ []byte) error {
		switch num {
		case fieldModelInferReqModelName:
			if wt != protowire.BytesType {
				return fmt.Errorf("%w: model_name must be string", errInvalidRequest)
			}
			modelName = value
		case fieldModelInferReqInputs:
			if wt != protowire.BytesType {
				return fmt.Errorf("%w: inputs entry must be message", errInvalidRequest)
			}
			if numInputs >= maxInputTensors {
				return fmt.Errorf("%w: input tensor count exceeds limit %d", errInvalidRequest, maxInputTensors)
			}
			role, found, t, err := scanInputTensor(value, numInputs, names)
			numInputs++
			if err != nil {
				return err
			}
			anyContents = anyContents || t.hasContents
			if !found {
				return nil
			}
			if matched[role].present {
				return fmt.Errorf("%w: duplicate input tensor %q", errInvalidRequest, names[role])
			}
			matched[role] = t
		case fieldModelInferReqRawInputContents:
			if wt != protowire.BytesType {
				return fmt.Errorf("%w: raw_input_contents entry must be bytes", errInvalidRequest)
			}
			if len(rawContents) >= maxInputTensors {
				return fmt.Errorf("%w: raw_input_contents count exceeds limit %d", errInvalidRequest, maxInputTensors)
			}
			rawContents = append(rawContents, value)
		}
		return nil
	})
	if err != nil {
		return parsedModelInferRequest{}, err
	}
	useRaw := len(rawContents) > 0
	if useRaw && len(rawContents) != numInputs {
		return parsedModelInferRequest{}, fmt.Errorf("%w: raw_input_contents count %d does not match inputs count %d", errInvalidRequest, len(rawContents), numInputs)
	}
	if useRaw && anyContents {
		return parsedModelInferRequest{}, fmt.Errorf("%w: request mixes contents and raw_input_contents", errInvalidRequest)
	}
	result, batched := parsedModelInferRequest{modelName: string(modelName)}, false
	for role := range numTensorRoles {
		t := &matched[role]
		if !t.present {
			continue
		}
		var raw []byte
		if useRaw {
			raw = rawContents[t.index]
		}
		isBatched, err := decodeMatchedTensor(role, t, raw, useRaw, &result)
		if err != nil {
			return parsedModelInferRequest{}, fmt.Errorf("%w: tensor %q: %w", errInvalidRequest, names[role], err)
		}
		batched = batched || isBatched
	}
	if batched {
		return parsedModelInferRequest{modelName: result.modelName, batched: true}, nil
	}
	return result, nil
}

func scanInputTensor(body []byte, idx int, names tensorNames) (tensorRole, bool, matchedTensor, error) {
	var name []byte
	var scanErr error
	rank := 0
	t := matchedTensor{present: true, index: idx, rawTensor: body}
	err := protoscan.ForEachField(body, func(num protowire.Number, wt protowire.Type, value, _ []byte) error {
		switch num {
		case fieldInputTensorName:
			if wt != protowire.BytesType {
				return fmt.Errorf("%w: input tensor name must be string", errInvalidRequest)
			}
			name = value
		case fieldInputTensorContents:
			if wt != protowire.BytesType {
				return fmt.Errorf("%w: contents must be message", errInvalidRequest)
			}
			t.hasContents = true
		case fieldInputTensorDatatype:
			if wt != protowire.BytesType && scanErr == nil {
				scanErr = errors.New("datatype must be string")
			} else if wt == protowire.BytesType {
				t.datatype = value
			}
		case fieldInputTensorShape:
			if scanErr != nil {
				return nil
			}
			if err := forEachVarint(wt, value, func(v uint64) error {
				if rank >= maxTensorRank {
					return fmt.Errorf("tensor rank exceeds limit %d", maxTensorRank)
				}
				if v > math.MaxInt {
					return errors.New("shape dimension must be non-negative and fit in int")
				}
				if rank < len(t.shape) {
					t.shape[rank] = int(v) //#nosec G115 -- guarded by v <= math.MaxInt above
				}
				rank++
				return nil
			}); err != nil {
				scanErr = err
			}
		}
		return nil
	})
	if err != nil {
		return 0, false, t, err
	}
	role, ok := names.lookup(name)
	if !ok {
		return 0, false, t, nil
	}
	if scanErr != nil {
		return role, true, t, fmt.Errorf("%w: tensor %q: %w", errInvalidRequest, names[role], scanErr)
	}
	if rank > len(t.shape) {
		return role, true, t, fmt.Errorf("%w: tensor %q: unsupported tensor rank %d (maximum %d)", errInvalidRequest, names[role], rank, len(t.shape))
	}
	t.shapeLen = uint8(rank) //#nosec G115 -- guarded by rank <= 2 above
	return role, true, t, nil
}

func forEachVarint(wt protowire.Type, value []byte, fn func(uint64) error) error {
	if wt == protowire.VarintType {
		v, n := protowire.ConsumeVarint(value)
		if n < 0 || n != len(value) {
			return protoscan.ErrMalformed
		}
		return fn(v)
	}
	if wt != protowire.BytesType {
		return protoscan.ErrMalformed
	}
	for len(value) > 0 {
		v, n := protowire.ConsumeVarint(value)
		if n < 0 {
			return protoscan.ErrMalformed
		}
		if err := fn(v); err != nil {
			return err
		}
		value = value[n:]
	}
	return nil
}

func forEachContentsField(rawTensor []byte, expected protowire.Number, onField func(protowire.Type, []byte) error) error {
	return protoscan.ForEachField(rawTensor, func(num protowire.Number, _ protowire.Type, body, _ []byte) error {
		if num != fieldInputTensorContents {
			return nil
		}
		return protoscan.ForEachField(body, func(cnum protowire.Number, cwt protowire.Type, val, _ []byte) error {
			if cnum < fieldContentsBool || cnum > fieldContentsBytes {
				return nil
			}
			if cnum == expected {
				if (expected == fieldContentsBytes && cwt != protowire.BytesType) || (expected != fieldContentsBytes && cwt != protowire.BytesType && cwt != protowire.VarintType) {
					return protoscan.ErrMalformed
				}
				return onField(cwt, val)
			}
			if cnum != fieldContentsBytes && cwt == protowire.BytesType && len(val) == 0 {
				return nil
			}
			return fmt.Errorf("unexpected contents field %d for expected field %d", cnum, expected)
		})
	})
}

func decodeMatchedTensor(role tensorRole, t *matchedTensor, raw []byte, useRaw bool, out *parsedModelInferRequest) (bool, error) {
	if len(t.datatype) == 0 {
		return false, errors.New("missing datatype")
	}
	dt, ok := dataTypes[string(t.datatype)]
	if !ok {
		return false, fmt.Errorf("unsupported datatype %q", t.datatype)
	}
	if (role == roleTextInput) != dt.isBytes {
		if role == roleTextInput {
			return false, fmt.Errorf("expected datatype BYTES, got %q", t.datatype)
		}
		return false, errors.New("unexpected datatype BYTES")
	}
	hasShape, expected := t.shapeLen > 0, 0
	switch t.shapeLen {
	case 1:
		expected = t.shape[0]
	case 2:
		if t.shape[0] > 0 && t.shape[1] > math.MaxInt/t.shape[0] {
			return false, errors.New("shape element count overflows int")
		}
		expected = t.shape[0] * t.shape[1]
	}
	batched := (t.shapeLen == 2 && t.shape[0] > 1) || (role != roleInputIDs && hasShape && expected > 1)
	if role == roleTextInput {
		text, count, err := decodeTextTensor(dt, t, raw, useRaw, hasShape, expected)
		if err != nil {
			return false, err
		}
		batched = batched || (!hasShape && count > 1)
		if !batched && count == 1 {
			out.hasTextInput, out.textInput = true, text
		}
		return batched, nil
	}
	ids, firstVal, count, err := decodeUintTensor(role, dt, t, raw, useRaw, hasShape, expected, batched)
	if err != nil {
		return false, err
	}
	batched = batched || (role != roleInputIDs && !hasShape && count > 1)
	if role == roleInputIDs || batched {
		if role == roleInputIDs && !batched {
			out.hasInputIDs, out.inputIDs = true, ids
		}
		return batched, nil
	}
	if count == 0 {
		return false, nil
	}
	if role == roleInputLengths {
		out.hasInputLength, out.inputLength = true, firstVal
	} else {
		out.hasMaxOut, out.maxOutputTokens = true, int64(firstVal) //#nosec G115 -- guarded by roleMax == math.MaxInt64
	}
	return false, nil
}

func decodeUintTensor(role tensorRole, dt dataTypeInfo, t *matchedTensor, raw []byte, useRaw, hasShape bool, expected int, batched bool) ([]uint32, uint64, int, error) {
	roleMax := uint64(math.MaxInt64)
	if role == roleInputIDs {
		roleMax = math.MaxUint32
	}
	limit := min(dt.maxVarint, roleMax)
	if hasShape && expected > maxTokenIDs {
		return nil, 0, 0, fmt.Errorf("element count %d exceeds limit %d", expected, maxTokenIDs)
	}
	collectIDs := role == roleInputIDs && !batched
	var ids []uint32
	var firstVal uint64
	if useRaw {
		if len(raw)%dt.byteWidth != 0 {
			return nil, 0, 0, fmt.Errorf("raw_input_contents byte length %d is not divisible by %d", len(raw), dt.byteWidth)
		}
		actual := len(raw) / dt.byteWidth
		if actual > maxTokenIDs {
			return nil, 0, 0, fmt.Errorf("element count %d exceeds limit %d", actual, maxTokenIDs)
		}
		if hasShape && actual != expected {
			return nil, 0, 0, fmt.Errorf("element count %d does not match shape count %d", actual, expected)
		}
		if collectIDs && actual > 0 {
			ids = make([]uint32, 0, actual)
		}
		for off := 0; off < len(raw); off += dt.byteWidth {
			v, err := readRawUint(dt, raw[off:off+dt.byteWidth])
			if err != nil || v > limit {
				if err == nil {
					err = fmt.Errorf("value %d out of range [0, %d]", v, limit)
				}
				return nil, 0, 0, err
			}
			if collectIDs {
				ids = append(ids, uint32(v)) //#nosec G115 -- guarded by roleMax == math.MaxUint32
			} else if off == 0 {
				firstVal = v
			}
		}
		return ids, firstVal, actual, nil
	}
	if !t.hasContents {
		if hasShape && expected != 0 {
			return nil, 0, 0, fmt.Errorf("element count 0 does not match shape count %d", expected)
		}
		return nil, 0, 0, nil
	}
	if collectIDs {
		upper := 0
		if err := forEachContentsField(t.rawTensor, dt.contentField, func(wt protowire.Type, val []byte) error {
			n := 1
			if wt == protowire.BytesType {
				n = len(val)
			}
			upper = min(maxTokenIDs, upper+min(n, maxTokenIDs-upper))
			return nil
		}); err != nil {
			return nil, 0, 0, err
		}
		if hasShape && expected > upper {
			return nil, 0, 0, fmt.Errorf("typed payload (%d bytes) too short for shape count %d", upper, expected)
		}
		if hasShape && expected > 0 {
			ids = make([]uint32, 0, expected)
		} else if !hasShape && upper > 0 {
			ids = make([]uint32, 0, min(upper, maxInitialIDCap))
		}
	}
	count := 0
	if err := forEachContentsField(t.rawTensor, dt.contentField, func(wt protowire.Type, val []byte) error {
		return forEachVarint(wt, val, func(v uint64) error {
			if count >= maxTokenIDs {
				return fmt.Errorf("element count exceeds limit %d", maxTokenIDs)
			}
			if v > limit {
				return fmt.Errorf("value %d out of range [0, %d]", v, limit)
			}
			if collectIDs {
				ids = append(ids, uint32(v)) //#nosec G115 -- guarded by roleMax == math.MaxUint32
			} else if count == 0 {
				firstVal = v
			}
			count++
			return nil
		})
	}); err != nil {
		return nil, 0, 0, err
	}
	if hasShape && count != expected {
		return nil, 0, 0, fmt.Errorf("element count %d does not match shape count %d", count, expected)
	}
	return ids, firstVal, count, nil
}

func readRawUint(dt dataTypeInfo, elem []byte) (uint64, error) {
	var u uint64
	var sv int64
	switch dt.byteWidth {
	case 1:
		u, sv = uint64(elem[0]), int64(int8(elem[0])) //#nosec G115 -- fixed 1-byte INT8 wire representation
	case 2:
		u16 := binary.LittleEndian.Uint16(elem)
		u, sv = uint64(u16), int64(int16(u16)) //#nosec G115 -- fixed 2-byte INT16 wire representation
	case 4:
		u32 := binary.LittleEndian.Uint32(elem)
		u, sv = uint64(u32), int64(int32(u32)) //#nosec G115 -- fixed 4-byte INT32 wire representation
	default:
		u = binary.LittleEndian.Uint64(elem)
		sv = int64(u) //#nosec G115 -- fixed 8-byte INT64 wire representation
	}
	if dt.isSigned && sv < 0 {
		return 0, fmt.Errorf("negative value %d is not allowed", sv)
	}
	return u, nil
}

func decodeTextTensor(dt dataTypeInfo, t *matchedTensor, raw []byte, useRaw, hasShape bool, expected int) (string, int, error) {
	var first []byte
	var count, total int
	visit := func(elem []byte) error {
		if len(elem) > maxTextInputBytes-total {
			return fmt.Errorf("text input bytes exceed limit %d", maxTextInputBytes)
		}
		total += len(elem)
		if count == 0 {
			first = elem
		}
		count++
		return nil
	}
	var err error
	if useRaw {
		for rem := raw; len(rem) > 0; {
			if len(rem) < 4 {
				return "", 0, errors.New("truncated BYTES length prefix in raw_input_contents")
			}
			n := uint64(binary.LittleEndian.Uint32(rem[:4]))
			rem = rem[4:]
			if n > maxTextInputBytes || n > uint64(len(rem)) {
				return "", 0, fmt.Errorf("BYTES element length %d exceeds limit %d or remaining %d bytes", n, maxTextInputBytes, len(rem))
			}
			if err = visit(rem[:n]); err != nil {
				break
			}
			rem = rem[n:]
		}
	} else if t.hasContents {
		err = forEachContentsField(t.rawTensor, dt.contentField, func(_ protowire.Type, val []byte) error { return visit(val) })
	}
	if err != nil {
		return "", 0, err
	}
	if hasShape && count != expected {
		return "", 0, fmt.Errorf("element count %d does not match shape count %d", count, expected)
	}
	if count != 1 {
		return "", count, nil
	}
	return string(first), count, nil
}

func scanModelStreamInferResponse(payload []byte) (hasInferResponse, hasError bool, err error) {
	err = protoscan.ForEachField(payload, func(num protowire.Number, wt protowire.Type, value, _ []byte) error {
		switch num {
		case fieldStreamRespErrorMessage:
			if wt != protowire.BytesType {
				return protoscan.ErrMalformed
			}
			hasError = len(value) > 0
		case fieldStreamRespInferResponse:
			if wt != protowire.BytesType {
				return protoscan.ErrMalformed
			}
			if err := protoscan.Validate(value); err != nil {
				return err
			}
			hasInferResponse = true
		}
		return nil
	})
	return hasInferResponse, hasError, err
}
