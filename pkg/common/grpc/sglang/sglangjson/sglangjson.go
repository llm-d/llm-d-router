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

// Package sglangjson marshals and unmarshals sglang.api.v1 protobuf messages
// using the sglang.json.v1 descriptor options attached to the schema.
//
// Protobuf canonical JSON (protojson) does not match the SGLang HTTP /generate
// wire contract: SGLang uses bare arrays, positional tuples, transparent
// nullable wrappers, untagged and internally tagged unions, raw JSON fields,
// explicit null emission, and per-message unknown-field policies declared via
// sglang.json.v1 extensions. Reading those extensions directly from the
// compiled descriptors keeps the codec aligned with schema updates.
package sglangjson

import (
	"bytes"
	"encoding/json"
	"errors"
	"fmt"
	"math"
	"reflect"
	"slices"
	"sort"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
	"unicode/utf8"

	"google.golang.org/protobuf/proto"
	"google.golang.org/protobuf/reflect/protoreflect"

	"github.com/llm-d/llm-d-router/pkg/common/grpc/sglang/gen/jsonv1"
)

const maxNestingDepth = 64

// UnmarshalOptions configures JSON deserialization into an sglang.api.v1 message.
type UnmarshalOptions struct {
	// StripTopLevelFields lists top-level JSON keys to discard on the root
	// message before field lookup or unknown-field checks.
	StripTopLevelFields map[string]struct{}
	// OnStrippedField, when non-nil, is called once for each distinct key from
	// StripTopLevelFields found on the root object.
	OnStrippedField func(name string)
}

// Unmarshal decodes JSON bytes into dst following sglang.json.v1 options.
func Unmarshal(data []byte, dst proto.Message) error {
	return UnmarshalOptions{}.Unmarshal(data, dst)
}

// Unmarshal decodes JSON bytes into dst following sglang.json.v1 options and o.
func (o UnmarshalOptions) Unmarshal(data []byte, dst proto.Message) error {
	if dst == nil {
		return errors.New("sglangjson: nil destination message")
	}
	if !json.Valid(data) {
		return errors.New("invalid JSON")
	}
	s := jsonScanner{data: data}
	s.skipWS()
	if err := o.unmarshalMessage(&s, dst.ProtoReflect(), "", true, 0); err != nil {
		return err
	}
	s.skipWS()
	if s.pos != len(s.data) {
		return errors.New("unexpected trailing JSON data")
	}
	return nil
}

// Marshal encodes msg into SGLang HTTP JSON following sglang.json.v1 options.
func Marshal(msg proto.Message) ([]byte, error) {
	return AppendMarshal(nil, msg)
}

// AppendMarshal appends the SGLang HTTP JSON encoding of msg to dst.
func AppendMarshal(dst []byte, msg proto.Message) ([]byte, error) {
	if msg == nil {
		return append(dst, "null"...), nil
	}
	return appendMessage(dst, msg.ProtoReflect(), 0)
}

type int64SliceBinding struct {
	structType reflect.Type
	fieldIdx   int // -1 when the concrete Go struct has no matching []int64 field
}

var int64SliceType = reflect.TypeFor[[]int64]()

type fieldMeta struct {
	fd                 protoreflect.FieldDescriptor
	name               string
	nullPolicy         jsonv1.NullPolicy
	defaultF64         *float64
	defaultI64         *int64
	defaultBool        *bool
	defaultStr         *string
	emitNullWhenAbsent bool
	rawJSON            bool
	intKeyMap          bool
	int64Slice         atomic.Pointer[int64SliceBinding]
}

type oneofMeta struct {
	od                        protoreflect.OneofDescriptor
	shape                     jsonv1.OneofShape
	tag                       string
	unknownVariantPassthrough bool
	// For ONEOF_SHAPE_ONE_OR_MANY:
	oneField   *fieldMeta
	manyField  *fieldMeta
	oneIsArray bool
	// For ONEOF_SHAPE_TAGGED:
	variantsByName map[string]*fieldMeta
	catchAll       *fieldMeta
	// For ONEOF_SHAPE_UNTAGGED:
	variants []*fieldMeta
}

type messageMeta struct {
	shape          jsonv1.MessageShape
	denyUnknown    bool
	fieldsByNumber []*fieldMeta
	fieldsByName   map[string]*fieldMeta
	soleField      *fieldMeta
	realOneof      *oneofMeta
}

var metaCache sync.Map // map[protoreflect.MessageDescriptor]*messageMeta

func getMessageMeta(md protoreflect.MessageDescriptor) *messageMeta {
	if cached, ok := metaCache.Load(md); ok {
		return cached.(*messageMeta)
	}
	meta := buildMessageMeta(md)
	actual, _ := metaCache.LoadOrStore(md, meta)
	return actual.(*messageMeta)
}

func buildMessageMeta(md protoreflect.MessageDescriptor) *messageMeta {
	meta := &messageMeta{
		fieldsByName: make(map[string]*fieldMeta, md.Fields().Len()),
	}
	if opts := md.Options(); opts != nil && proto.HasExtension(opts, jsonv1.E_MessageJson) {
		if mj, ok := proto.GetExtension(opts, jsonv1.E_MessageJson).(*jsonv1.MessageJson); ok && mj != nil {
			meta.shape = mj.GetShape()
			meta.denyUnknown = mj.GetUnknownFields() == jsonv1.UnknownFields_UNKNOWN_FIELDS_DENY
		}
	}

	fds := md.Fields()
	meta.fieldsByNumber = make([]*fieldMeta, 0, fds.Len())
	for i := range fds.Len() {
		fd := fds.Get(i)
		fm := buildFieldMeta(fd)
		meta.fieldsByNumber = append(meta.fieldsByNumber, fm)
		meta.fieldsByName[fm.name] = fm
	}
	slices.SortFunc(meta.fieldsByNumber, func(a, b *fieldMeta) int {
		if a.fd.Number() < b.fd.Number() {
			return -1
		}
		if a.fd.Number() > b.fd.Number() {
			return 1
		}
		return 0
	})
	if len(meta.fieldsByNumber) == 1 {
		meta.soleField = meta.fieldsByNumber[0]
	}

	ods := md.Oneofs()
	for i := range ods.Len() {
		od := ods.Get(i)
		if od.IsSynthetic() {
			continue
		}
		if opts := od.Options(); opts != nil && proto.HasExtension(opts, jsonv1.E_OneofJson) {
			if oj, ok := proto.GetExtension(opts, jsonv1.E_OneofJson).(*jsonv1.OneofJson); ok && oj != nil &&
				oj.GetShape() != jsonv1.OneofShape_ONEOF_SHAPE_UNSPECIFIED {
				meta.realOneof = buildOneofMeta(od, oj, meta.fieldsByName)
				break
			}
		}
	}

	return meta
}

func buildFieldMeta(fd protoreflect.FieldDescriptor) *fieldMeta {
	fm := &fieldMeta{
		fd:   fd,
		name: string(fd.Name()),
	}
	if opts := fd.Options(); opts != nil && proto.HasExtension(opts, jsonv1.E_FieldJson) {
		if fj, ok := proto.GetExtension(opts, jsonv1.E_FieldJson).(*jsonv1.FieldJson); ok && fj != nil {
			fm.nullPolicy = fj.GetNullPolicy()
			fm.defaultF64 = fj.DefaultF64
			fm.defaultI64 = fj.DefaultI64
			fm.defaultBool = fj.DefaultBool
			fm.defaultStr = fj.DefaultString
			fm.emitNullWhenAbsent = fj.GetEmitNullWhenAbsent()
			fm.rawJSON = fj.GetRawJson()
			fm.intKeyMap = fj.GetIntKeyMap()
		}
	}
	return fm
}

func buildOneofMeta(od protoreflect.OneofDescriptor, oj *jsonv1.OneofJson, fieldsByName map[string]*fieldMeta) *oneofMeta {
	om := &oneofMeta{
		od:                        od,
		shape:                     oj.GetShape(),
		tag:                       oj.GetTag(),
		unknownVariantPassthrough: oj.GetUnknownVariantPassthrough(),
	}
	fds := od.Fields()
	om.variants = make([]*fieldMeta, 0, fds.Len())
	if om.shape == jsonv1.OneofShape_ONEOF_SHAPE_TAGGED {
		om.variantsByName = make(map[string]*fieldMeta, fds.Len())
	}
	for i := range fds.Len() {
		fm := fieldsByName[string(fds.Get(i).Name())]
		om.variants = append(om.variants, fm)
		switch om.shape {
		case jsonv1.OneofShape_ONEOF_SHAPE_ONE_OR_MANY:
			switch fm.name {
			case "one":
				om.oneField = fm
				om.oneIsArray = fieldExpectsBareList(fm.fd)
			case "many":
				om.manyField = fm
			}
		case jsonv1.OneofShape_ONEOF_SHAPE_TAGGED:
			if fm.rawJSON {
				om.catchAll = fm
			} else {
				om.variantsByName[fm.name] = fm
			}
		}
	}
	return om
}

func fieldExpectsBareList(fd protoreflect.FieldDescriptor) bool {
	if fd.Kind() != protoreflect.MessageKind {
		return false
	}
	opts := fd.Message().Options()
	if opts == nil || !proto.HasExtension(opts, jsonv1.E_MessageJson) {
		return false
	}
	mj, _ := proto.GetExtension(opts, jsonv1.E_MessageJson).(*jsonv1.MessageJson)
	return mj != nil && mj.GetShape() == jsonv1.MessageShape_MESSAGE_SHAPE_BARE_LIST
}

// --- Deserialization ---

func (o UnmarshalOptions) unmarshalMessage(s *jsonScanner, msg protoreflect.Message, path string, isRoot bool, depth int) error {
	if depth > maxNestingDepth {
		return fieldErr(path, "maximum JSON nesting depth exceeded")
	}
	meta := getMessageMeta(msg.Descriptor())

	if meta.realOneof != nil {
		return o.unmarshalShapedOneof(s, msg, meta.realOneof, path, depth)
	}

	switch meta.shape {
	case jsonv1.MessageShape_MESSAGE_SHAPE_BARE_LIST:
		return o.unmarshalBareList(s, msg, meta.soleField, path, depth)
	case jsonv1.MessageShape_MESSAGE_SHAPE_TUPLE:
		return o.unmarshalTuple(s, msg, meta, path, depth)
	case jsonv1.MessageShape_MESSAGE_SHAPE_TRANSPARENT:
		return o.unmarshalTransparent(s, msg, meta.soleField, path, depth)
	default:
		return o.unmarshalObject(s, msg, meta, path, isRoot, depth, "")
	}
}

func (o UnmarshalOptions) unmarshalObject(
	s *jsonScanner,
	msg protoreflect.Message,
	meta *messageMeta,
	path string,
	isRoot bool,
	depth int,
	skipTagKey string,
) error {
	s.skipWS()
	if !s.consumeByte('{') {
		return fieldErr(path, "expected JSON object")
	}
	var strippedSeen map[string]struct{}
	s.skipWS()
	if s.consumeByte('}') {
		return nil
	}
	for {
		key, err := s.readString()
		if err != nil {
			return fieldErr(path, "expected object key")
		}
		s.skipWS()
		if !s.consumeByte(':') {
			return fieldErr(path, "expected ':'")
		}
		s.skipWS()

		if skipTagKey != "" && key == skipTagKey {
			if err := s.skipValue(depth + 1); err != nil {
				return fieldErr(path, err.Error())
			}
		} else if isRoot && len(o.StripTopLevelFields) > 0 && hasKey(o.StripTopLevelFields, key) {
			if err := s.skipValue(depth + 1); err != nil {
				return fieldErr(path, err.Error())
			}
			if o.OnStrippedField != nil {
				if strippedSeen == nil {
					strippedSeen = make(map[string]struct{})
				}
				if _, seen := strippedSeen[key]; !seen {
					strippedSeen[key] = struct{}{}
					o.OnStrippedField(key)
				}
			}
		} else if fm, known := meta.fieldsByName[key]; known {
			childPath := joinPath(path, key)
			if err := o.unmarshalField(s, msg, fm, childPath, depth+1); err != nil {
				return err
			}
		} else if meta.denyUnknown {
			return fieldErr(path, fmt.Sprintf("unknown field %q", key))
		} else {
			if err := s.skipValue(depth + 1); err != nil {
				return fieldErr(path, err.Error())
			}
		}

		s.skipWS()
		if s.consumeByte('}') {
			return nil
		}
		if !s.consumeByte(',') {
			return fieldErr(path, "expected ',' or '}'")
		}
		s.skipWS()
	}
}

func (o UnmarshalOptions) unmarshalField(s *jsonScanner, msg protoreflect.Message, fm *fieldMeta, path string, depth int) error {
	s.skipWS()
	if s.consumeNull() {
		return applyFieldNull(msg, fm, path)
	}
	fd := fm.fd
	if fd.IsList() {
		return o.unmarshalList(s, msg, fm, path, depth)
	}
	if fd.IsMap() {
		return o.unmarshalMap(s, msg, fm, path, depth)
	}
	val, err := o.unmarshalSingularValue(s, msg, fm, path, depth)
	if err != nil {
		return err
	}
	msg.Set(fd, val)
	return nil
}

func applyFieldNull(msg protoreflect.Message, fm *fieldMeta, path string) error {
	fd := fm.fd
	switch fm.nullPolicy {
	case jsonv1.NullPolicy_NULL_POLICY_RESETS_DEFAULT:
		val, ok := defaultProtoValue(fm)
		if !ok {
			msg.Clear(fd)
			return nil
		}
		msg.Set(fd, val)
		return nil
	case jsonv1.NullPolicy_NULL_POLICY_IS_NONE:
		msg.Clear(fd)
		return nil
	default:
		if fd.HasPresence() || fd.IsList() || fd.IsMap() {
			msg.Clear(fd)
			return nil
		}
		return fieldErr(path, "null is not allowed")
	}
}

func defaultProtoValue(fm *fieldMeta) (protoreflect.Value, bool) {
	switch fm.fd.Kind() {
	case protoreflect.BoolKind:
		if fm.defaultBool != nil {
			return protoreflect.ValueOfBool(*fm.defaultBool), true
		}
	case protoreflect.Int64Kind:
		if fm.defaultI64 != nil {
			return protoreflect.ValueOfInt64(*fm.defaultI64), true
		}
	case protoreflect.Int32Kind:
		if fm.defaultI64 != nil && *fm.defaultI64 >= math.MinInt32 && *fm.defaultI64 <= math.MaxInt32 {
			return protoreflect.ValueOfInt32(int32(*fm.defaultI64)), true //#nosec G115 -- guarded by bounds check above
		}
	case protoreflect.Uint64Kind:
		if fm.defaultI64 != nil && *fm.defaultI64 >= 0 {
			return protoreflect.ValueOfUint64(uint64(*fm.defaultI64)), true //#nosec G115 -- guarded by >= 0 check above
		}
	case protoreflect.Uint32Kind:
		if fm.defaultI64 != nil && *fm.defaultI64 >= 0 && *fm.defaultI64 <= math.MaxUint32 {
			return protoreflect.ValueOfUint32(uint32(*fm.defaultI64)), true //#nosec G115 -- guarded by bounds check above
		}
	case protoreflect.DoubleKind:
		if fm.defaultF64 != nil {
			return protoreflect.ValueOfFloat64(*fm.defaultF64), true
		}
	case protoreflect.FloatKind:
		if fm.defaultF64 != nil {
			return protoreflect.ValueOfFloat32(float32(*fm.defaultF64)), true
		}
	case protoreflect.StringKind:
		if fm.defaultStr != nil {
			return protoreflect.ValueOfString(*fm.defaultStr), true
		}
	}
	return protoreflect.Value{}, false
}

func (o UnmarshalOptions) unmarshalBareList(s *jsonScanner, msg protoreflect.Message, sole *fieldMeta, path string, depth int) error {
	if sole == nil || !sole.fd.IsList() {
		return fieldErr(path, "invalid bare list schema")
	}
	return o.unmarshalList(s, msg, sole, path, depth)
}

func (o UnmarshalOptions) unmarshalList(s *jsonScanner, msg protoreflect.Message, fm *fieldMeta, path string, depth int) error {
	s.skipWS()
	if !s.consumeByte('[') {
		return fieldErr(path, "expected JSON array")
	}
	fd := fm.fd
	if isInt64Kind(fd.Kind()) {
		if dst := int64SlicePtr(msg, fm); dst != nil {
			return unmarshalInt64Slice(s, dst, path)
		}
	}
	msg.Clear(fd)
	list := msg.Mutable(fd).List()
	s.skipWS()
	if s.consumeByte(']') {
		return nil
	}
	for i := 0; ; i++ {
		elemVal, err := o.unmarshalListElement(s, list, fm, depth+1)
		if err != nil {
			return wrapIndexErr(path, i, err)
		}
		list.Append(elemVal)
		s.skipWS()
		if s.consumeByte(']') {
			return nil
		}
		if !s.consumeByte(',') {
			return fieldErr(path, "expected ',' or ']'")
		}
		s.skipWS()
	}
}

func (o UnmarshalOptions) unmarshalListElement(s *jsonScanner, list protoreflect.List, fm *fieldMeta, depth int) (protoreflect.Value, error) {
	if fm.fd.Kind() == protoreflect.MessageKind {
		elem := list.NewElement()
		if err := o.unmarshalMessage(s, elem.Message(), "", false, depth); err != nil {
			return protoreflect.Value{}, err
		}
		return elem, nil
	}
	return unmarshalScalarValue(s, fm.fd.Kind(), fm.rawJSON, "", depth)
}

func isInt64Kind(k protoreflect.Kind) bool {
	return k == protoreflect.Int64Kind || k == protoreflect.Sint64Kind || k == protoreflect.Sfixed64Kind
}

// int64SlicePtr resolves the concrete []int64 field on a generated protobuf
// struct once per fieldMeta so hot token lists (such as input_ids) bypass
// protoreflect.List.Append's per-element reflect.Append allocations without
// coupling this package to concrete apiv1 types.
func int64SlicePtr(msg protoreflect.Message, fm *fieldMeta) *[]int64 {
	rv := reflect.ValueOf(msg.Interface())
	if rv.Kind() != reflect.Pointer || rv.IsNil() || rv.Elem().Kind() != reflect.Struct {
		return nil
	}
	elem := rv.Elem()
	structType := elem.Type()
	b := fm.int64Slice.Load()
	if b == nil {
		idx := findInt64SliceField(structType, fm.fd.Number())
		b = &int64SliceBinding{structType: structType, fieldIdx: idx}
		fm.int64Slice.CompareAndSwap(nil, b)
	}
	if b.structType != structType || b.fieldIdx < 0 {
		return nil
	}
	ptr, _ := elem.Field(b.fieldIdx).Addr().Interface().(*[]int64)
	return ptr
}

func findInt64SliceField(t reflect.Type, num protoreflect.FieldNumber) int {
	wantNum := strconv.FormatInt(int64(num), 10)
	for i := range t.NumField() {
		sf := t.Field(i)
		if !sf.IsExported() || sf.Type != int64SliceType {
			continue
		}
		tag := sf.Tag.Get("protobuf")
		if tag == "" {
			continue
		}
		_, rest, ok := strings.Cut(tag, ",")
		if !ok {
			continue
		}
		numPart, _, _ := strings.Cut(rest, ",")
		if numPart == wantNum {
			return i
		}
	}
	return -1
}

func unmarshalInt64Slice(s *jsonScanner, dst *[]int64, path string) error {
	*dst = nil
	s.skipWS()
	if s.consumeByte(']') {
		return nil
	}
	var ids []int64
	for i := 0; ; i++ {
		raw, err := s.readNumberToken()
		if err != nil {
			return wrapIndexErr(path, i, errors.New("expected integer"))
		}
		v, ok := parseInt64Bytes(raw)
		if !ok {
			return wrapIndexErr(path, i, errors.New("expected 64-bit integer"))
		}
		ids = append(ids, v)
		s.skipWS()
		if s.consumeByte(']') {
			*dst = ids
			return nil
		}
		if !s.consumeByte(',') {
			return fieldErr(path, "expected ',' or ']'")
		}
		s.skipWS()
	}
}

func (o UnmarshalOptions) unmarshalMap(s *jsonScanner, msg protoreflect.Message, fm *fieldMeta, path string, depth int) error {
	s.skipWS()
	if !s.consumeByte('{') {
		return fieldErr(path, "expected JSON object")
	}
	fd := fm.fd
	msg.Clear(fd)
	m := msg.Mutable(fd).Map()
	valFD := fd.MapValue()
	s.skipWS()
	if s.consumeByte('}') {
		return nil
	}
	for {
		key, err := s.readString()
		if err != nil {
			return fieldErr(path, "expected object key")
		}
		if fm.intKeyMap {
			if _, err := strconv.ParseInt(key, 10, 64); err != nil {
				return fieldErr(joinPath(path, key), "expected integer string key")
			}
		}
		s.skipWS()
		if !s.consumeByte(':') {
			return fieldErr(path, "expected ':'")
		}
		s.skipWS()

		entryPath := joinPath(path, key)
		var val protoreflect.Value
		if valFD.Kind() == protoreflect.MessageKind {
			val = m.NewValue()
			if err := o.unmarshalMessage(s, val.Message(), entryPath, false, depth+1); err != nil {
				return err
			}
		} else {
			val, err = unmarshalScalarValue(s, valFD.Kind(), false, entryPath, depth+1)
			if err != nil {
				return err
			}
		}
		m.Set(protoreflect.ValueOfString(key).MapKey(), val)

		s.skipWS()
		if s.consumeByte('}') {
			return nil
		}
		if !s.consumeByte(',') {
			return fieldErr(path, "expected ',' or '}'")
		}
		s.skipWS()
	}
}

func (o UnmarshalOptions) unmarshalTransparent(s *jsonScanner, msg protoreflect.Message, sole *fieldMeta, path string, depth int) error {
	if sole == nil {
		return fieldErr(path, "invalid transparent message schema")
	}
	s.skipWS()
	if s.consumeNull() {
		msg.Clear(sole.fd)
		return nil
	}
	return o.unmarshalField(s, msg, sole, path, depth)
}

func (o UnmarshalOptions) unmarshalTuple(s *jsonScanner, msg protoreflect.Message, meta *messageMeta, path string, depth int) error {
	s.skipWS()
	if !s.consumeByte('[') {
		return fieldErr(path, "expected JSON array")
	}
	for i, fm := range meta.fieldsByNumber {
		s.skipWS()
		if i > 0 {
			if !s.consumeByte(',') {
				return fieldErr(path, fmt.Sprintf("expected %d tuple elements", len(meta.fieldsByNumber)))
			}
			s.skipWS()
		}
		if err := o.unmarshalField(s, msg, fm, "", depth+1); err != nil {
			return wrapIndexErr(path, i, err)
		}
	}
	s.skipWS()
	if !s.consumeByte(']') {
		return fieldErr(path, fmt.Sprintf("expected %d tuple elements", len(meta.fieldsByNumber)))
	}
	return nil
}

func (o UnmarshalOptions) unmarshalShapedOneof(s *jsonScanner, msg protoreflect.Message, om *oneofMeta, path string, depth int) error {
	s.skipWS()
	switch om.shape {
	case jsonv1.OneofShape_ONEOF_SHAPE_ONE_OR_MANY:
		return o.unmarshalOneOrMany(s, msg, om, path, depth)
	case jsonv1.OneofShape_ONEOF_SHAPE_UNTAGGED:
		return o.unmarshalUntaggedOneof(s, msg, om, path, depth)
	case jsonv1.OneofShape_ONEOF_SHAPE_TAGGED:
		return o.unmarshalTaggedOneof(s, msg, om, path, depth)
	default:
		return fieldErr(path, "unsupported oneof shape")
	}
}

func (o UnmarshalOptions) unmarshalOneOrMany(s *jsonScanner, msg protoreflect.Message, om *oneofMeta, path string, depth int) error {
	if om.oneField == nil || om.manyField == nil {
		return fieldErr(path, "invalid one_or_many schema")
	}
	b, ok := s.peekByte()
	if !ok {
		return fieldErr(path, "unexpected end of JSON")
	}
	useMany := false
	if om.oneIsArray {
		if b != '[' {
			return fieldErr(path, "expected JSON array")
		}
		firstElem, nonEmpty := s.peekArrayFirstByte()
		useMany = nonEmpty && firstElem == '['
	} else {
		useMany = b == '['
	}
	target := om.oneField
	if useMany {
		target = om.manyField
	}
	val, err := o.unmarshalSingularValue(s, msg, target, path, depth+1)
	if err != nil {
		return err
	}
	msg.Set(target.fd, val)
	return nil
}

func (o UnmarshalOptions) unmarshalUntaggedOneof(s *jsonScanner, msg protoreflect.Message, om *oneofMeta, path string, depth int) error {
	b, ok := s.peekByte()
	if !ok {
		return fieldErr(path, "unexpected end of JSON")
	}
	target, err := pickUntaggedVariant(s, om, b, depth)
	if err != nil {
		return fieldErr(path, err.Error())
	}
	val, err := o.unmarshalSingularValue(s, msg, target, path, depth+1)
	if err != nil {
		return err
	}
	msg.Set(target.fd, val)
	return nil
}

func pickUntaggedVariant(s *jsonScanner, om *oneofMeta, b byte, depth int) (*fieldMeta, error) {
	switch b {
	case '"':
		for _, fm := range om.variants {
			if fieldAcceptsToken(fm.fd, '"') {
				return fm, nil
			}
		}
		return nil, errors.New("unexpected string")
	case '{':
		for _, fm := range om.variants {
			if fieldAcceptsToken(fm.fd, '{') {
				return fm, nil
			}
		}
		return nil, errors.New("unexpected object")
	case 't', 'f':
		for _, fm := range om.variants {
			if fieldAcceptsToken(fm.fd, 't') {
				return fm, nil
			}
		}
		return nil, errors.New("unexpected boolean")
	case '[':
		var flatCandidate, nestedCandidate *fieldMeta
		for _, fm := range om.variants {
			if !fieldAcceptsToken(fm.fd, '[') {
				continue
			}
			if isNestedBareList(fm.fd) {
				nestedCandidate = fm
			} else {
				flatCandidate = fm
			}
		}
		if nestedCandidate != nil && flatCandidate != nil {
			if s.arrayHasNestedArray(depth) {
				return nestedCandidate, nil
			}
			return flatCandidate, nil
		}
		if flatCandidate != nil {
			return flatCandidate, nil
		}
		if nestedCandidate != nil {
			return nestedCandidate, nil
		}
		return nil, errors.New("unexpected array")
	default:
		if b == '-' || (b >= '0' && b <= '9') {
			for _, fm := range om.variants {
				if fieldAcceptsToken(fm.fd, '0') {
					return fm, nil
				}
			}
			return nil, errors.New("unexpected number")
		}
		return nil, errors.New("unexpected value")
	}
}

func fieldAcceptsToken(fd protoreflect.FieldDescriptor, tok byte) bool {
	switch fd.Kind() {
	case protoreflect.StringKind:
		return tok == '"'
	case protoreflect.BoolKind:
		return tok == 't'
	case protoreflect.Int32Kind, protoreflect.Int64Kind, protoreflect.Uint32Kind, protoreflect.Uint64Kind,
		protoreflect.Sint32Kind, protoreflect.Sint64Kind, protoreflect.Fixed32Kind, protoreflect.Fixed64Kind,
		protoreflect.Sfixed32Kind, protoreflect.Sfixed64Kind, protoreflect.FloatKind, protoreflect.DoubleKind:
		return tok == '0'
	case protoreflect.MessageKind:
		meta := getMessageMeta(fd.Message())
		if meta.realOneof != nil {
			switch meta.realOneof.shape {
			case jsonv1.OneofShape_ONEOF_SHAPE_UNTAGGED:
				for _, v := range meta.realOneof.variants {
					if fieldAcceptsToken(v.fd, tok) {
						return true
					}
				}
				return false
			case jsonv1.OneofShape_ONEOF_SHAPE_TAGGED:
				return tok == '{'
			case jsonv1.OneofShape_ONEOF_SHAPE_ONE_OR_MANY:
				if tok == '[' {
					return true
				}
				return meta.realOneof.oneField != nil && fieldAcceptsToken(meta.realOneof.oneField.fd, tok)
			}
		}
		switch meta.shape {
		case jsonv1.MessageShape_MESSAGE_SHAPE_BARE_LIST, jsonv1.MessageShape_MESSAGE_SHAPE_TUPLE:
			return tok == '['
		case jsonv1.MessageShape_MESSAGE_SHAPE_TRANSPARENT:
			return meta.soleField != nil && fieldAcceptsToken(meta.soleField.fd, tok)
		default:
			return tok == '{'
		}
	default:
		return false
	}
}

// isNestedBareList reports whether fd is a BARE_LIST message whose elements are
// themselves BARE_LIST (directly or wrapped in a TRANSPARENT message).
func isNestedBareList(fd protoreflect.FieldDescriptor) bool {
	if fd.Kind() != protoreflect.MessageKind {
		return false
	}
	meta := getMessageMeta(fd.Message())
	if meta.shape != jsonv1.MessageShape_MESSAGE_SHAPE_BARE_LIST || meta.soleField == nil {
		return false
	}
	elemFD := meta.soleField.fd
	if elemFD.Kind() != protoreflect.MessageKind {
		return false
	}
	elemMeta := getMessageMeta(elemFD.Message())
	if elemMeta.shape == jsonv1.MessageShape_MESSAGE_SHAPE_BARE_LIST {
		return true
	}
	if elemMeta.shape == jsonv1.MessageShape_MESSAGE_SHAPE_TRANSPARENT && elemMeta.soleField != nil {
		return fieldExpectsBareList(elemMeta.soleField.fd)
	}
	return false
}

func (o UnmarshalOptions) unmarshalTaggedOneof(s *jsonScanner, msg protoreflect.Message, om *oneofMeta, path string, depth int) error {
	start := s.pos
	tagVal, err := s.peekObjectStringField(om.tag, depth)
	if err != nil {
		return fieldErr(path, err.Error())
	}
	if fm, ok := om.variantsByName[tagVal]; ok {
		val := msg.NewField(fm.fd)
		if err := o.unmarshalObject(s, val.Message(), getMessageMeta(fm.fd.Message()), path, false, depth+1, om.tag); err != nil {
			return err
		}
		msg.Set(fm.fd, val)
		return nil
	}
	if om.unknownVariantPassthrough && om.catchAll != nil {
		if err := s.skipValue(depth + 1); err != nil {
			return fieldErr(path, err.Error())
		}
		raw := string(bytes.TrimSpace(s.data[start:s.pos]))
		msg.Set(om.catchAll.fd, protoreflect.ValueOfString(raw))
		return nil
	}
	return fieldErr(path, fmt.Sprintf("unknown %s %q", om.tag, tagVal))
}

func (o UnmarshalOptions) unmarshalSingularValue(s *jsonScanner, msg protoreflect.Message, fm *fieldMeta, path string, depth int) (protoreflect.Value, error) {
	if fm.fd.Kind() == protoreflect.MessageKind {
		val := msg.NewField(fm.fd)
		if err := o.unmarshalMessage(s, val.Message(), path, false, depth); err != nil {
			return protoreflect.Value{}, err
		}
		return val, nil
	}
	return unmarshalScalarValue(s, fm.fd.Kind(), fm.rawJSON, path, depth)
}

func unmarshalScalarValue(s *jsonScanner, kind protoreflect.Kind, rawJSON bool, path string, depth int) (protoreflect.Value, error) {
	s.skipWS()
	if rawJSON && kind == protoreflect.StringKind {
		start := s.pos
		if err := s.skipValue(depth + 1); err != nil {
			return protoreflect.Value{}, fieldErr(path, err.Error())
		}
		return protoreflect.ValueOfString(string(bytes.TrimSpace(s.data[start:s.pos]))), nil
	}

	switch kind {
	case protoreflect.BoolKind:
		v, err := s.readBool()
		if err != nil {
			return protoreflect.Value{}, fieldErr(path, "expected boolean")
		}
		return protoreflect.ValueOfBool(v), nil
	case protoreflect.StringKind:
		v, err := s.readString()
		if err != nil {
			return protoreflect.Value{}, fieldErr(path, "expected string")
		}
		return protoreflect.ValueOfString(v), nil
	case protoreflect.Int64Kind, protoreflect.Sint64Kind, protoreflect.Sfixed64Kind:
		raw, err := s.readNumberToken()
		if err != nil {
			return protoreflect.Value{}, fieldErr(path, "expected integer")
		}
		v, ok := parseInt64Bytes(raw)
		if !ok {
			return protoreflect.Value{}, fieldErr(path, "expected 64-bit integer")
		}
		return protoreflect.ValueOfInt64(v), nil
	case protoreflect.Int32Kind, protoreflect.Sint32Kind, protoreflect.Sfixed32Kind:
		raw, err := s.readNumberToken()
		if err != nil {
			return protoreflect.Value{}, fieldErr(path, "expected integer")
		}
		v, err := strconv.ParseInt(string(raw), 10, 32)
		if err != nil {
			return protoreflect.Value{}, fieldErr(path, "expected 32-bit integer")
		}
		return protoreflect.ValueOfInt32(int32(v)), nil
	case protoreflect.Uint64Kind, protoreflect.Fixed64Kind:
		raw, err := s.readNumberToken()
		if err != nil {
			return protoreflect.Value{}, fieldErr(path, "expected non-negative integer")
		}
		v, err := strconv.ParseUint(string(raw), 10, 64)
		if err != nil {
			return protoreflect.Value{}, fieldErr(path, "expected 64-bit unsigned integer")
		}
		return protoreflect.ValueOfUint64(v), nil
	case protoreflect.Uint32Kind, protoreflect.Fixed32Kind:
		raw, err := s.readNumberToken()
		if err != nil {
			return protoreflect.Value{}, fieldErr(path, "expected non-negative integer")
		}
		v, err := strconv.ParseUint(string(raw), 10, 32)
		if err != nil {
			return protoreflect.Value{}, fieldErr(path, "expected 32-bit unsigned integer")
		}
		return protoreflect.ValueOfUint32(uint32(v)), nil
	case protoreflect.DoubleKind:
		raw, err := s.readNumberToken()
		if err != nil {
			return protoreflect.Value{}, fieldErr(path, "expected number")
		}
		v, err := strconv.ParseFloat(string(raw), 64)
		if err != nil || math.IsNaN(v) || math.IsInf(v, 0) {
			return protoreflect.Value{}, fieldErr(path, "expected finite number")
		}
		return protoreflect.ValueOfFloat64(v), nil
	case protoreflect.FloatKind:
		raw, err := s.readNumberToken()
		if err != nil {
			return protoreflect.Value{}, fieldErr(path, "expected number")
		}
		v, err := strconv.ParseFloat(string(raw), 32)
		if err != nil || math.IsNaN(v) || math.IsInf(v, 0) {
			return protoreflect.Value{}, fieldErr(path, "expected finite number")
		}
		return protoreflect.ValueOfFloat32(float32(v)), nil
	default:
		return protoreflect.Value{}, fieldErr(path, fmt.Sprintf("unsupported field kind %v", kind))
	}
}

// --- Serialization ---

func appendMessage(dst []byte, msg protoreflect.Message, depth int) ([]byte, error) {
	if depth > maxNestingDepth {
		return nil, errors.New("sglangjson: maximum nesting depth exceeded")
	}
	if !msg.IsValid() {
		return append(dst, "null"...), nil
	}
	meta := getMessageMeta(msg.Descriptor())

	if meta.realOneof != nil {
		return appendShapedOneof(dst, msg, meta.realOneof, depth)
	}

	switch meta.shape {
	case jsonv1.MessageShape_MESSAGE_SHAPE_BARE_LIST:
		if meta.soleField == nil || !meta.soleField.fd.IsList() {
			return nil, errors.New("sglangjson: invalid bare list schema")
		}
		return appendList(dst, msg.Get(meta.soleField.fd).List(), meta.soleField, depth)
	case jsonv1.MessageShape_MESSAGE_SHAPE_TUPLE:
		return appendTuple(dst, msg, meta, depth)
	case jsonv1.MessageShape_MESSAGE_SHAPE_TRANSPARENT:
		if meta.soleField == nil {
			return nil, errors.New("sglangjson: invalid transparent message schema")
		}
		if !msg.Has(meta.soleField.fd) {
			return append(dst, "null"...), nil
		}
		return appendSingularValue(dst, msg.Get(meta.soleField.fd), meta.soleField, false, depth)
	default:
		dst = append(dst, '{')
		var err error
		dst, err = appendObjectFields(dst, msg, meta, false, depth)
		if err != nil {
			return nil, err
		}
		return append(dst, '}'), nil
	}
}

func appendObjectFields(dst []byte, msg protoreflect.Message, meta *messageMeta, written bool, depth int) ([]byte, error) {
	for _, fm := range meta.fieldsByNumber {
		fd := fm.fd
		if od := fd.ContainingOneof(); od != nil && !od.IsSynthetic() {
			if msg.WhichOneof(od) != fd {
				continue
			}
			if written {
				dst = append(dst, ',')
			}
			dst = appendJSONString(dst, fm.name)
			dst = append(dst, ':')
			var err error
			dst, err = appendSingularValue(dst, msg.Get(fd), fm, false, depth+1)
			if err != nil {
				return nil, err
			}
			written = true
			continue
		}

		if fd.IsList() {
			list := msg.Get(fd).List()
			if list.Len() == 0 {
				if fm.emitNullWhenAbsent {
					if written {
						dst = append(dst, ',')
					}
					dst = appendJSONString(dst, fm.name)
					dst = append(dst, ":null"...)
					written = true
				}
				continue
			}
			if written {
				dst = append(dst, ',')
			}
			dst = appendJSONString(dst, fm.name)
			dst = append(dst, ':')
			var err error
			dst, err = appendList(dst, list, fm, depth+1)
			if err != nil {
				return nil, err
			}
			written = true
			continue
		}

		if fd.IsMap() {
			m := msg.Get(fd).Map()
			if m.Len() == 0 {
				if fm.emitNullWhenAbsent {
					if written {
						dst = append(dst, ',')
					}
					dst = appendJSONString(dst, fm.name)
					dst = append(dst, ":null"...)
					written = true
				}
				continue
			}
			if written {
				dst = append(dst, ',')
			}
			dst = appendJSONString(dst, fm.name)
			dst = append(dst, ':')
			var err error
			dst, err = appendMap(dst, m, fd.MapValue(), depth+1)
			if err != nil {
				return nil, err
			}
			written = true
			continue
		}

		if fd.HasPresence() {
			if !msg.Has(fd) {
				if !fm.emitNullWhenAbsent {
					continue
				}
				if written {
					dst = append(dst, ',')
				}
				dst = appendJSONString(dst, fm.name)
				dst = append(dst, ":null"...)
				written = true
				continue
			}
		}

		if written {
			dst = append(dst, ',')
		}
		dst = appendJSONString(dst, fm.name)
		dst = append(dst, ':')
		var err error
		dst, err = appendSingularValue(dst, msg.Get(fd), fm, false, depth+1)
		if err != nil {
			return nil, err
		}
		written = true
	}
	return dst, nil
}

func appendShapedOneof(dst []byte, msg protoreflect.Message, om *oneofMeta, depth int) ([]byte, error) {
	active := msg.WhichOneof(om.od)
	if active == nil {
		return append(dst, "null"...), nil
	}
	meta := getMessageMeta(msg.Descriptor())
	fm := meta.fieldsByName[string(active.Name())]
	switch om.shape {
	case jsonv1.OneofShape_ONEOF_SHAPE_ONE_OR_MANY, jsonv1.OneofShape_ONEOF_SHAPE_UNTAGGED:
		return appendSingularValue(dst, msg.Get(active), fm, false, depth+1)
	case jsonv1.OneofShape_ONEOF_SHAPE_TAGGED:
		if fm.rawJSON {
			raw := strings.TrimSpace(msg.Get(active).String())
			if !json.Valid([]byte(raw)) {
				return nil, fmt.Errorf("sglangjson: invalid raw JSON in %s", fm.name)
			}
			return append(dst, raw...), nil
		}
		dst = append(dst, '{')
		dst = appendJSONString(dst, om.tag)
		dst = append(dst, ':')
		dst = appendJSONString(dst, fm.name)
		if active.Kind() == protoreflect.MessageKind {
			var err error
			sub := msg.Get(active).Message()
			dst, err = appendObjectFields(dst, sub, getMessageMeta(active.Message()), true, depth+1)
			if err != nil {
				return nil, err
			}
		}
		return append(dst, '}'), nil
	default:
		return nil, errors.New("sglangjson: unsupported oneof shape")
	}
}

func appendTuple(dst []byte, msg protoreflect.Message, meta *messageMeta, depth int) ([]byte, error) {
	dst = append(dst, '[')
	for i, fm := range meta.fieldsByNumber {
		if i > 0 {
			dst = append(dst, ',')
		}
		if fm.fd.HasPresence() && !msg.Has(fm.fd) {
			dst = append(dst, "null"...)
			continue
		}
		var err error
		dst, err = appendSingularValue(dst, msg.Get(fm.fd), fm, true, depth+1)
		if err != nil {
			return nil, err
		}
	}
	return append(dst, ']'), nil
}

func appendList(dst []byte, list protoreflect.List, fm *fieldMeta, depth int) ([]byte, error) {
	dst = append(dst, '[')
	for i := range list.Len() {
		if i > 0 {
			dst = append(dst, ',')
		}
		var err error
		dst, err = appendSingularValue(dst, list.Get(i), fm, false, depth+1)
		if err != nil {
			return nil, err
		}
	}
	return append(dst, ']'), nil
}

func appendMap(dst []byte, m protoreflect.Map, valFD protoreflect.FieldDescriptor, depth int) ([]byte, error) {
	keys := make([]string, 0, m.Len())
	m.Range(func(k protoreflect.MapKey, _ protoreflect.Value) bool {
		keys = append(keys, k.String())
		return true
	})
	sort.Strings(keys)

	valMeta := &fieldMeta{fd: valFD}
	dst = append(dst, '{')
	for i, k := range keys {
		if i > 0 {
			dst = append(dst, ',')
		}
		dst = appendJSONString(dst, k)
		dst = append(dst, ':')
		var err error
		dst, err = appendSingularValue(dst, m.Get(protoreflect.ValueOfString(k).MapKey()), valMeta, false, depth+1)
		if err != nil {
			return nil, err
		}
	}
	return append(dst, '}'), nil
}

func appendSingularValue(dst []byte, val protoreflect.Value, fm *fieldMeta, nonFiniteAsNull bool, depth int) ([]byte, error) {
	if fm.fd.Kind() == protoreflect.MessageKind {
		return appendMessage(dst, val.Message(), depth)
	}
	if fm.rawJSON && fm.fd.Kind() == protoreflect.StringKind {
		raw := strings.TrimSpace(val.String())
		if !json.Valid([]byte(raw)) {
			return nil, fmt.Errorf("sglangjson: invalid raw JSON in %s", fm.name)
		}
		return append(dst, raw...), nil
	}
	switch fm.fd.Kind() {
	case protoreflect.BoolKind:
		return strconv.AppendBool(dst, val.Bool()), nil
	case protoreflect.StringKind:
		return appendJSONString(dst, val.String()), nil
	case protoreflect.Int32Kind, protoreflect.Int64Kind, protoreflect.Sint32Kind, protoreflect.Sint64Kind, protoreflect.Sfixed32Kind, protoreflect.Sfixed64Kind:
		return strconv.AppendInt(dst, val.Int(), 10), nil
	case protoreflect.Uint32Kind, protoreflect.Uint64Kind, protoreflect.Fixed32Kind, protoreflect.Fixed64Kind:
		return strconv.AppendUint(dst, val.Uint(), 10), nil
	case protoreflect.DoubleKind:
		return appendJSONFloat(dst, val.Float(), 64, nonFiniteAsNull)
	case protoreflect.FloatKind:
		return appendJSONFloat(dst, val.Float(), 32, nonFiniteAsNull)
	default:
		return nil, fmt.Errorf("sglangjson: unsupported field kind %v", fm.fd.Kind())
	}
}

func appendJSONFloat(dst []byte, v float64, bitSize int, nonFiniteAsNull bool) ([]byte, error) {
	if math.IsNaN(v) || math.IsInf(v, 0) {
		if nonFiniteAsNull {
			return append(dst, "null"...), nil
		}
		return nil, errors.New("sglangjson: non-finite float cannot be encoded in JSON")
	}
	// Match encoding/json float formatting: 'f' for [1e-6, 1e21), 'e' otherwise.
	abs := math.Abs(v)
	fmtByte := byte('f')
	if abs != 0 && (abs < 1e-6 || abs >= 1e21) {
		fmtByte = 'e'
	}
	out := strconv.AppendFloat(dst, v, fmtByte, -1, bitSize)
	if fmtByte == 'e' {
		// Trim leading zero in 2-digit exponent when encoding/json would emit e-07 -> e-7.
		if n := len(out); n >= 4 && out[n-4] == 'e' && (out[n-3] == '-' || out[n-3] == '+') && out[n-2] == '0' {
			out[n-2] = out[n-1]
			out = out[:n-1]
		}
	}
	return out, nil
}

func appendJSONString(dst []byte, s string) []byte {
	const hexDigits = "0123456789abcdef"
	dst = append(dst, '"')
	start := 0
	for i := 0; i < len(s); {
		if b := s[i]; b < utf8.RuneSelf {
			if b >= 0x20 && b != '"' && b != '\\' {
				i++
				continue
			}
			dst = append(dst, s[start:i]...)
			switch b {
			case '"':
				dst = append(dst, '\\', '"')
			case '\\':
				dst = append(dst, '\\', '\\')
			case '\b':
				dst = append(dst, '\\', 'b')
			case '\f':
				dst = append(dst, '\\', 'f')
			case '\n':
				dst = append(dst, '\\', 'n')
			case '\r':
				dst = append(dst, '\\', 'r')
			case '\t':
				dst = append(dst, '\\', 't')
			default:
				dst = append(dst, '\\', 'u', '0', '0', hexDigits[b>>4], hexDigits[b&0x0F])
			}
			i++
			start = i
			continue
		}
		r, size := utf8.DecodeRuneInString(s[i:])
		if r == utf8.RuneError && size == 1 {
			dst = append(dst, s[start:i]...)
			dst = append(dst, `\ufffd`...)
			i++
			start = i
			continue
		}
		if r == '\u2028' || r == '\u2029' {
			dst = append(dst, s[start:i]...)
			dst = append(dst, `\u202`...)
			dst = append(dst, hexDigits[r&0xF])
			i += size
			start = i
			continue
		}
		i += size
	}
	dst = append(dst, s[start:]...)
	return append(dst, '"')
}

// --- JSON Scanner ---
// jsonScanner walks JSON already verified by json.Valid.

type jsonScanner struct {
	data []byte
	pos  int
}

func (s *jsonScanner) skipWS() {
	for s.pos < len(s.data) {
		switch s.data[s.pos] {
		case ' ', '\t', '\r', '\n':
			s.pos++
		default:
			return
		}
	}
}

func (s *jsonScanner) peekByte() (byte, bool) {
	s.skipWS()
	if s.pos >= len(s.data) {
		return 0, false
	}
	return s.data[s.pos], true
}

func (s *jsonScanner) consumeByte(b byte) bool {
	if s.pos < len(s.data) && s.data[s.pos] == b {
		s.pos++
		return true
	}
	return false
}

func (s *jsonScanner) consumeNull() bool {
	if len(s.data)-s.pos >= 4 && string(s.data[s.pos:s.pos+4]) == "null" {
		s.pos += 4
		return true
	}
	return false
}

func (s *jsonScanner) readBool() (bool, error) {
	if len(s.data)-s.pos >= 4 && string(s.data[s.pos:s.pos+4]) == "true" {
		s.pos += 4
		return true, nil
	}
	if len(s.data)-s.pos >= 5 && string(s.data[s.pos:s.pos+5]) == "false" {
		s.pos += 5
		return false, nil
	}
	return false, errors.New("expected boolean")
}

func (s *jsonScanner) readString() (string, error) {
	s.skipWS()
	if s.pos >= len(s.data) || s.data[s.pos] != '"' {
		return "", errors.New("expected string")
	}
	start := s.pos
	s.pos++
	hasEscape := false
	for s.pos < len(s.data) {
		c := s.data[s.pos]
		if c == '"' {
			s.pos++
			if !hasEscape {
				return string(s.data[start+1 : s.pos-1]), nil
			}
			var decoded string
			if err := json.Unmarshal(s.data[start:s.pos], &decoded); err != nil {
				return "", err
			}
			return decoded, nil
		}
		if c == '\\' {
			hasEscape = true
			s.pos += 2
			continue
		}
		s.pos++
	}
	return "", errors.New("unterminated string")
}

func (s *jsonScanner) readNumberToken() ([]byte, error) {
	s.skipWS()
	if s.pos >= len(s.data) {
		return nil, errors.New("expected number")
	}
	c := s.data[s.pos]
	if c != '-' && (c < '0' || c > '9') {
		return nil, errors.New("expected number")
	}
	start := s.pos
	for s.pos < len(s.data) {
		switch s.data[s.pos] {
		case ' ', '\t', '\r', '\n', ',', '}', ']':
			return s.data[start:s.pos], nil
		default:
			s.pos++
		}
	}
	return s.data[start:s.pos], nil
}

// parseInt64Bytes parses a base-10 signed 64-bit integer from raw JSON bytes
// without allocating a string. Floats, exponents, and overflows return false.
func parseInt64Bytes(b []byte) (int64, bool) {
	if len(b) == 0 {
		return 0, false
	}
	neg := false
	i := 0
	if b[0] == '-' {
		neg = true
		i = 1
		if len(b) == 1 {
			return 0, false
		}
	}
	var acc uint64
	for ; i < len(b); i++ {
		c := b[i]
		if c < '0' || c > '9' {
			return 0, false
		}
		d := uint64(c - '0')
		if acc > (math.MaxUint64-d)/10 {
			return 0, false
		}
		acc = acc*10 + d
	}
	if neg {
		const minInt64Abs = uint64(1) << 63
		if acc > minInt64Abs {
			return 0, false
		}
		if acc == minInt64Abs {
			return math.MinInt64, true
		}
		return -int64(acc), true //#nosec G115 -- guarded by acc < 1<<63 above
	}
	if acc > math.MaxInt64 {
		return 0, false
	}
	return int64(acc), true //#nosec G115 -- guarded by acc <= math.MaxInt64 above
}

func (s *jsonScanner) skipValue(depth int) error {
	if depth > maxNestingDepth {
		return errors.New("maximum JSON nesting depth exceeded")
	}
	s.skipWS()
	if s.pos >= len(s.data) {
		return errors.New("unexpected end of JSON")
	}
	switch s.data[s.pos] {
	case '"':
		s.pos++
		for s.pos < len(s.data) {
			c := s.data[s.pos]
			if c == '"' {
				s.pos++
				return nil
			}
			if c == '\\' {
				s.pos += 2
				continue
			}
			s.pos++
		}
		return errors.New("unterminated string")
	case '{':
		s.pos++
		s.skipWS()
		if s.consumeByte('}') {
			return nil
		}
		for {
			if err := s.skipValue(depth + 1); err != nil {
				return err
			}
			s.skipWS()
			if !s.consumeByte(':') {
				return errors.New("expected ':'")
			}
			if err := s.skipValue(depth + 1); err != nil {
				return err
			}
			s.skipWS()
			if s.consumeByte('}') {
				return nil
			}
			if !s.consumeByte(',') {
				return errors.New("expected ',' or '}'")
			}
			s.skipWS()
		}
	case '[':
		s.pos++
		s.skipWS()
		if s.consumeByte(']') {
			return nil
		}
		for {
			if err := s.skipValue(depth + 1); err != nil {
				return err
			}
			s.skipWS()
			if s.consumeByte(']') {
				return nil
			}
			if !s.consumeByte(',') {
				return errors.New("expected ',' or ']'")
			}
			s.skipWS()
		}
	default:
		for s.pos < len(s.data) {
			switch s.data[s.pos] {
			case ' ', '\t', '\r', '\n', ',', '}', ']':
				return nil
			default:
				s.pos++
			}
		}
		return nil
	}
}

func (s *jsonScanner) peekArrayFirstByte() (byte, bool) {
	peek := *s
	peek.skipWS()
	if !peek.consumeByte('[') {
		return 0, false
	}
	peek.skipWS()
	if peek.pos >= len(peek.data) || peek.data[peek.pos] == ']' {
		return 0, false
	}
	return peek.data[peek.pos], true
}

// arrayHasNestedArray reports whether any top-level element of the array at s
// starts with '['. Used to distinguish flat vs batched MediaInput when leading
// batch elements are null (for example [null, ["img.png"]]).
func (s *jsonScanner) arrayHasNestedArray(depth int) bool {
	peek := *s
	peek.skipWS()
	if !peek.consumeByte('[') {
		return false
	}
	peek.skipWS()
	if peek.consumeByte(']') {
		return false
	}
	for {
		b, ok := peek.peekByte()
		if !ok {
			return false
		}
		if b == '[' {
			return true
		}
		if err := peek.skipValue(depth + 1); err != nil {
			return false
		}
		peek.skipWS()
		if peek.consumeByte(']') {
			return false
		}
		if !peek.consumeByte(',') {
			return false
		}
	}
}

// peekObjectStringField inspects a JSON object at s without advancing s and
// returns the string value of key.
func (s *jsonScanner) peekObjectStringField(key string, depth int) (string, error) {
	peek := *s
	peek.skipWS()
	if !peek.consumeByte('{') {
		return "", errors.New("expected JSON object")
	}
	peek.skipWS()
	if peek.consumeByte('}') {
		return "", fmt.Errorf("missing required %q field", key)
	}
	for {
		k, err := peek.readString()
		if err != nil {
			return "", errors.New("expected object key")
		}
		peek.skipWS()
		if !peek.consumeByte(':') {
			return "", errors.New("expected ':'")
		}
		peek.skipWS()
		if k == key {
			val, err := peek.readString()
			if err != nil {
				return "", fmt.Errorf("field %q must be a string", key)
			}
			return val, nil
		}
		if err := peek.skipValue(depth + 1); err != nil {
			return "", err
		}
		peek.skipWS()
		if peek.consumeByte('}') {
			return "", fmt.Errorf("missing required %q field", key)
		}
		if !peek.consumeByte(',') {
			return "", errors.New("expected ',' or '}'")
		}
		peek.skipWS()
	}
}

func hasKey(m map[string]struct{}, k string) bool {
	_, ok := m[k]
	return ok
}

func joinPath(parent, child string) string {
	if parent == "" {
		return child
	}
	return parent + "." + child
}

type fieldError struct {
	path string
	msg  string
}

func (e *fieldError) Error() string {
	if e.path == "" {
		return e.msg
	}
	return e.path + ": " + e.msg
}

func fieldErr(path, msg string) error {
	return &fieldError{path: path, msg: msg}
}

func wrapIndexErr(parent string, i int, err error) error {
	idx := fmt.Sprintf("%s[%d]", parent, i)
	var fe *fieldError
	if errors.As(err, &fe) {
		switch {
		case fe.path == "":
			return &fieldError{path: idx, msg: fe.msg}
		case fe.path[0] == '[':
			return &fieldError{path: idx + fe.path, msg: fe.msg}
		default:
			return &fieldError{path: idx + "." + fe.path, msg: fe.msg}
		}
	}
	return &fieldError{path: idx, msg: err.Error()}
}
