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

import (
	"testing"

	"github.com/stretchr/testify/require"
)

func TestMMHashes(t *testing.T) {
	hashes := []MMHash{{Modality: ModalityImage, Hash: "9f2c"}, {Modality: ModalityAudio, Hash: "uuid:a:b"}, {Modality: ModalityImage, Hash: "9f2c"}}
	const want = "image:9f2c,audio:uuid:a:b,image:9f2c"
	value, err := FormatMMHashes(hashes, len(want))
	require.NoError(t, err)
	require.Equal(t, want, value)
	got, err := ParseMMHashes(value)
	require.NoError(t, err)
	require.Equal(t, hashes, got)

	_, err = FormatMMHashes(hashes, len(want)-1)
	require.EqualError(t, err, "3 hashes need more than 35 bytes")
	for _, hash := range []MMHash{{Modality: ModalityImage}, {Hash: "h"}, {Modality: "a:b", Hash: "h"}, {Modality: ModalityImage, Hash: "a,b"}, {Modality: ModalityImage, Hash: "a "}, {Modality: ModalityImage, Hash: "a\nb"}} {
		_, err := FormatMMHashes([]MMHash{hash}, 100)
		require.Error(t, err, "%q", hash)
	}
	for _, value := range []string{"", "image", "image:", ":h", "image:h,", "image:h,,audio:h"} {
		_, err := ParseMMHashes(value)
		require.Error(t, err, "%q", value)
	}
}
