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

package request

// JSONShape lists the kinds of JSON value that a Go type decodes without a type
// error. null fits every shape, as encoding/json accepts it for every type. The
// zero JSONShape fits only null. A shape must not contain itself.
type JSONShape struct {
	// String fits a string.
	String bool
	// Bool fits true and false.
	Bool bool
	// Elem, if set, fits an array whose elements all fit Elem.
	Elem *JSONShape
	// Fields, if set, fits an object. The value of a key in Fields must fit that
	// shape. Keys match with exact case, and any other key holds any value, as
	// both an unknown key and a json.RawMessage field do.
	Fields map[string]*JSONShape
}

// Scan checks the value at data[i], which is a member of a top-level object, and
// returns the index after it. It returns false if the value does not fit s or is
// not valid JSON. It checks syntax as ScanJSONValue does, and builds no Go values.
func (s *JSONShape) Scan(data []byte, i int) (end int, ok bool) {
	return s.scan(data, i, 1)
}

// scan checks the value at data[i], which is inside depth open containers.
func (s *JSONShape) scan(data []byte, i, depth int) (int, bool) {
	if i >= len(data) {
		return 0, false
	}
	switch c := data[i]; {
	case c == 'n', c == '"' && s.String, (c == 't' || c == 'f') && s.Bool:
		end, _, ok := scanJSONValue(data, i, depth, nil)
		return end, ok
	case c == '[' && s.Elem != nil:
		return s.scanArray(data, i, depth+1)
	case c == '{' && s.Fields != nil:
		return s.scanObject(data, i, depth+1)
	default:
		return 0, false
	}
}

func (s *JSONShape) scanArray(data []byte, i, depth int) (int, bool) {
	i = skipJSONSpace(data, i+1)
	if i < len(data) && data[i] == ']' {
		return i + 1, true
	}
	for {
		var ok bool
		if i, ok = s.Elem.scan(data, i, depth); !ok {
			return 0, false
		}
		i = skipJSONSpace(data, i)
		if i >= len(data) {
			return 0, false
		}
		if data[i] == ']' {
			return i + 1, true
		}
		if data[i] != ',' {
			return 0, false
		}
		i = skipJSONSpace(data, i+1)
	}
}

func (s *JSONShape) scanObject(data []byte, i, depth int) (int, bool) {
	i = skipJSONSpace(data, i+1)
	if i < len(data) && data[i] == '}' {
		return i + 1, true
	}
	for {
		keyEnd, plain, ok := scanJSONString(data, i)
		if !ok {
			return 0, false
		}
		field := s.field(data[i:keyEnd], plain)
		i = skipJSONSpace(data, keyEnd)
		if i >= len(data) || data[i] != ':' {
			return 0, false
		}
		i = skipJSONSpace(data, i+1)
		if field != nil {
			i, ok = field.scan(data, i, depth)
		} else {
			i, _, ok = scanJSONValue(data, i, depth, nil)
		}
		if !ok {
			return 0, false
		}
		i = skipJSONSpace(data, i)
		if i >= len(data) {
			return 0, false
		}
		if data[i] == '}' {
			return i + 1, true
		}
		if data[i] != ',' {
			return 0, false
		}
		i = skipJSONSpace(data, i+1)
	}
}

// field returns the shape for the value of a quoted object key, or nil if the
// key holds any value.
func (s *JSONShape) field(quoted []byte, plain bool) *JSONShape {
	if plain {
		return s.Fields[string(quoted[1:len(quoted)-1])]
	}
	return s.Fields[DecodeValidJSONString(quoted, false)]
}
