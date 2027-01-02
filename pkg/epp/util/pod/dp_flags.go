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

package pod

import (
	"errors"
	"fmt"
	"slices"
	"strconv"
	"strings"

	corev1 "k8s.io/api/core/v1"
)

// ErrConflictingDataParallelStartRank is returned when multiple non-init
// containers in a pod specify different explicit start-rank flag values.
var ErrConflictingDataParallelStartRank = errors.New("multiple containers specify different --data-parallel-start-rank values")

const (
	// LWSNameLabel identifies the LeaderWorkerSet a pod or slice belongs to.
	LWSNameLabel = "leaderworkerset.sigs.k8s.io/name"
	// LWSGroupIndexLabel identifies the replica group within a LeaderWorkerSet.
	LWSGroupIndexLabel = "leaderworkerset.sigs.k8s.io/group-index"
	// LWSWorkerIndexLabel identifies a worker's index within its LeaderWorkerSet group.
	LWSWorkerIndexLabel = "leaderworkerset.sigs.k8s.io/worker-index"
)

// DataParallelStartRankFlags lists the long and short vLLM flags that configure
// a pod's starting global data-parallel rank.
var DataParallelStartRankFlags = []string{"--data-parallel-start-rank", "-dpr"}

// ContainerDataParallelStartRank scans all non-init pod container commands and
// arguments for DataParallelStartRankFlags. It returns the last valid
// non-negative integer value per container, accepts identical values across
// containers, and returns ErrConflictingDataParallelStartRank when containers
// disagree.
func ContainerDataParallelStartRank(pod *corev1.Pod) (int, bool, error) {
	if pod == nil {
		return 0, false, nil
	}
	var (
		found          bool
		foundRank      int
		foundContainer string
	)
	for _, c := range pod.Spec.Containers {
		tokens := containerFlagTokens(c.Command, c.Args)
		rank, ok := lastNonNegativeFlagInt(tokens, DataParallelStartRankFlags...)
		if !ok {
			continue
		}
		if !found {
			found = true
			foundRank = rank
			foundContainer = c.Name
			continue
		}
		if rank != foundRank {
			return 0, false, fmt.Errorf("%w: container %q has %d, container %q has %d",
				ErrConflictingDataParallelStartRank, foundContainer, foundRank, c.Name, rank)
		}
	}
	return foundRank, found, nil
}

// DataParallelGroupKey returns the data-parallel replica-group key derived from
// LeaderWorkerSet labels, so distinct LWS replicas in one pool do not collide
// during global rank overlap checks. Returns "" when no LWS group labels are
// set; callers skip same-group global rank overlap checks when it returns "".
func DataParallelGroupKey(labels map[string]string) string {
	lwsName := labels[LWSNameLabel]
	groupIdx := labels[LWSGroupIndexLabel]
	if lwsName == "" && groupIdx == "" {
		return ""
	}
	return lwsName + "/" + groupIdx
}

func containerFlagTokens(command, args []string) []string {
	tokens := make([]string, 0, len(command)+len(args))
	for _, list := range [][]string{command, args} {
		for _, entry := range list {
			for _, tok := range strings.Fields(entry) {
				tokens = append(tokens, normalizeLongFlag(tok))
			}
		}
	}
	return tokens
}

func normalizeLongFlag(token string) string {
	if !strings.HasPrefix(token, "--") {
		return token
	}
	name, value, hasValue := strings.Cut(token, "=")
	name = strings.ReplaceAll(name, "_", "-")
	if !hasValue {
		return name
	}
	return name + "=" + value
}

func lastNonNegativeFlagInt(tokens []string, names ...string) (int, bool) {
	var (
		found bool
		last  int
	)
	for i, token := range tokens {
		flag, value, hasInline := strings.Cut(token, "=")
		if !slices.Contains(names, flag) {
			continue
		}
		if !hasInline {
			if i+1 >= len(tokens) || strings.HasPrefix(tokens[i+1], "-") {
				found = false
				last = 0
				continue
			}
			value = tokens[i+1]
		}
		n, err := strconv.Atoi(value)
		if err != nil || n < 0 {
			found = false
			last = 0
			continue
		}
		last = n
		found = true
	}
	return last, found
}
