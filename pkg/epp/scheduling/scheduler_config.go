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

package scheduling

import (
	"fmt"

	fwksched "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
)

// ShadowProfile binds a candidate SchedulerProfile to a primary target profile
// for read-only side-by-side evaluation.
type ShadowProfile struct {
	Name          string
	TargetProfile string
	SampleRate    float64
	HeaderTrigger string
	Profile       *SchedulerProfile
}

func (sp ShadowProfile) String() string {
	profile := "<nil>"
	if sp.Profile != nil {
		profile = sp.Profile.String()
	}
	return fmt.Sprintf(
		"{Name: %s, TargetProfile: %s, SampleRate: %g, HeaderTrigger: %s, Profile: %s}",
		sp.Name,
		sp.TargetProfile,
		sp.SampleRate,
		sp.HeaderTrigger,
		profile,
	)
}

// NewSchedulerConfig creates a new SchedulerConfig object and returns its pointer.
func NewSchedulerConfig(profileHandler fwksched.ProfileHandler, profiles map[string]fwksched.SchedulerProfile) *SchedulerConfig {
	return &SchedulerConfig{
		profileHandler: profileHandler,
		profiles:       profiles,
	}
}

// SchedulerConfig provides a configuration for the scheduler which influence routing decisions.
type SchedulerConfig struct {
	profileHandler fwksched.ProfileHandler
	profiles       map[string]fwksched.SchedulerProfile
	shadowProfiles []ShadowProfile
}

// WithShadowProfiles configures shadow profiles evaluated alongside primary
// profiles on sampled or header-triggered requests.
func (c *SchedulerConfig) WithShadowProfiles(shadowProfiles ...ShadowProfile) *SchedulerConfig {
	c.shadowProfiles = shadowProfiles
	return c
}

func (c *SchedulerConfig) String() string {
	if len(c.shadowProfiles) > 0 {
		return fmt.Sprintf(
			"{ProfileHandler: %s, Profiles: %v, ShadowProfiles: %v}",
			c.profileHandler.TypedName(),
			c.profiles,
			c.shadowProfiles,
		)
	}
	return fmt.Sprintf(
		"{ProfileHandler: %s, Profiles: %v}",
		c.profileHandler.TypedName(),
		c.profiles,
	)
}
