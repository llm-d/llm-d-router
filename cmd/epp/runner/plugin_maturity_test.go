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

package runner

import (
	"bufio"
	"bytes"
	"fmt"
	"go/ast"
	"go/parser"
	"go/token"
	"maps"
	"os"
	"path/filepath"
	"slices"
	"sort"
	"strings"
	"testing"

	"github.com/stretchr/testify/require"
	"sigs.k8s.io/yaml"

	fwkplugin "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
)

const (
	repoRootFromRunner       = "../../.."
	betaGrandfatherRelPath   = "test/testdata/plugins/beta_grandfather.txt"
	stableGrandfatherRelPath = "test/testdata/plugins/stable_grandfather.txt"
	betaMaturityRelPath      = "test/testdata/plugins/beta_maturity.yaml"
	stableConfigsRelGlob     = "test/testdata/plugins/stable/v*/*.yaml"
)

type betaMaturityManifest struct {
	Plugins []betaMaturityEntry `json:"plugins"`
}

type betaMaturityEntry struct {
	Type           string `json:"type"`
	Benchmark      string `json:"benchmark"`
	BehavioralTest string `json:"behavioral_test"`
	UserGuide      string `json:"user_guide"`
	ConfigExample  string `json:"config_example"`
}

// TestPluginMaturity enforces the plugin graduation contract across all in-tree
// plugins registered by Runner.registerInTreePlugins:
//   - New plugins must start at StabilityAlpha unless promoted with all four
//     artifacts in test/testdata/plugins/beta_maturity.yaml.
//   - Existing StabilityBeta and StabilityStable plugins are grandfathered in
//     beta_grandfather.txt and stable_grandfather.txt so unrelated fixes stay
//     unblocked while stale grandfather entries fail immediately.
//   - Every StabilityStable plugin must also have a frozen config fixture under
//     test/testdata/plugins/stable/v*/<plugin-type>.yaml.
func TestPluginMaturity(t *testing.T) {
	metadata := snapshotInTreeRegistryMetadata(t)

	betaGrandfather, err := loadPluginList(filepath.Join(repoRootFromRunner, betaGrandfatherRelPath))
	require.NoError(t, err, "load %s", betaGrandfatherRelPath)

	stableGrandfather, err := loadPluginList(filepath.Join(repoRootFromRunner, stableGrandfatherRelPath))
	require.NoError(t, err, "load %s", stableGrandfatherRelPath)

	manifest, err := loadBetaMaturityManifest(filepath.Join(repoRootFromRunner, betaMaturityRelPath))
	require.NoError(t, err, "load %s", betaMaturityRelPath)

	errs := validatePluginMaturity(repoRootFromRunner, metadata, betaGrandfather, stableGrandfather, manifest)
	require.Empty(t, errs, "plugin maturity checks failed:\n%s", strings.Join(errs, "\n"))
}

func TestValidatePluginMaturity(t *testing.T) {
	writeValidArtifacts := func(t *testing.T, root string) betaMaturityEntry {
		t.Helper()
		entry := betaMaturityEntry{
			Type:           "demo-plugin",
			Benchmark:      "pkg/demo/demo_bench_test.go",
			BehavioralTest: "pkg/demo/demo_test.go",
			UserGuide:      "docs/demo.md",
			ConfigExample:  "config/demo.yaml",
		}
		mustWriteRepoFile(t, root, entry.Benchmark, "package demo\nimport \"testing\"\nfunc BenchmarkDemo(b *testing.B) {}\n")
		mustWriteRepoFile(t, root, entry.BehavioralTest, "package demo\nimport \"testing\"\nfunc TestDemoBehavior(t *testing.T) {}\n")
		mustWriteRepoFile(t, root, entry.UserGuide, "# Demo Plugin\n\nUsage guide.\n")
		mustWriteRepoFile(t, root, entry.ConfigExample, "apiVersion: llm-d.ai/v1\nkind: EndpointPickerConfig\n")
		return entry
	}

	t.Run("promoted_beta_with_valid_artifacts", func(t *testing.T) {
		root := t.TempDir()
		entry := writeValidArtifacts(t, root)
		meta := map[string]fwkplugin.PluginMetadata{
			entry.Type: {Type: entry.Type, Stability: fwkplugin.StabilityBeta},
		}
		errs := validatePluginMaturity(root, meta, nil, nil, &betaMaturityManifest{Plugins: []betaMaturityEntry{entry}})
		require.Empty(t, errs)
	})

	t.Run("promoted_stable_with_frozen_config_and_artifacts", func(t *testing.T) {
		root := t.TempDir()
		entry := writeValidArtifacts(t, root)
		mustWriteRepoFile(t, root, "test/testdata/plugins/stable/v1/demo-plugin.yaml", "apiVersion: llm-d.ai/v1\n")
		meta := map[string]fwkplugin.PluginMetadata{
			entry.Type: {Type: entry.Type, Stability: fwkplugin.StabilityStable},
		}
		errs := validatePluginMaturity(root, meta, nil, nil, &betaMaturityManifest{Plugins: []betaMaturityEntry{entry}})
		require.Empty(t, errs)
	})

	t.Run("unlisted_beta_plugin_fails", func(t *testing.T) {
		root := t.TempDir()
		meta := map[string]fwkplugin.PluginMetadata{
			"brand-new-beta": {Type: "brand-new-beta", Stability: fwkplugin.StabilityBeta},
		}
		errs := validatePluginMaturity(root, meta, nil, nil, &betaMaturityManifest{})
		require.NotEmpty(t, errs)
		require.Contains(t, errs[0], "brand-new-beta")
	})

	t.Run("unlisted_stable_plugin_fails", func(t *testing.T) {
		root := t.TempDir()
		meta := map[string]fwkplugin.PluginMetadata{
			"brand-new-stable": {Type: "brand-new-stable", Stability: fwkplugin.StabilityStable},
		}
		errs := validatePluginMaturity(root, meta, nil, nil, &betaMaturityManifest{})
		require.Len(t, errs, 2)
	})

	t.Run("stale_beta_grandfather_entries_fail", func(t *testing.T) {
		root := t.TempDir()
		meta := map[string]fwkplugin.PluginMetadata{
			"demoted-plugin":  {Type: "demoted-plugin", Stability: fwkplugin.StabilityAlpha},
			"promoted-plugin": {Type: "promoted-plugin", Stability: fwkplugin.StabilityStable},
		}
		mustWriteRepoFile(t, root, "test/testdata/plugins/stable/v1/promoted-plugin.yaml", "apiVersion: llm-d.ai/v1\n")
		errs := validatePluginMaturity(
			root,
			meta,
			[]string{"deleted-plugin", "demoted-plugin", "promoted-plugin"},
			[]string{"promoted-plugin"},
			&betaMaturityManifest{},
		)
		require.Len(t, errs, 3)
	})

	t.Run("missing_benchmark_func_fails", func(t *testing.T) {
		root := t.TempDir()
		entry := writeValidArtifacts(t, root)
		mustWriteRepoFile(t, root, entry.Benchmark, "package demo\n// func BenchmarkFake(b *testing.B) {}\n")
		meta := map[string]fwkplugin.PluginMetadata{
			entry.Type: {Type: entry.Type, Stability: fwkplugin.StabilityBeta},
		}
		errs := validatePluginMaturity(root, meta, nil, nil, &betaMaturityManifest{Plugins: []betaMaturityEntry{entry}})
		require.Len(t, errs, 1)
		require.Contains(t, errs[0], "func Benchmark")
	})

	t.Run("missing_behavioral_test_func_fails", func(t *testing.T) {
		root := t.TempDir()
		entry := writeValidArtifacts(t, root)
		mustWriteRepoFile(t, root, entry.BehavioralTest, "package demo\nimport \"testing\"\nfunc TestMain(m *testing.M) {}\n")
		meta := map[string]fwkplugin.PluginMetadata{
			entry.Type: {Type: entry.Type, Stability: fwkplugin.StabilityBeta},
		}
		errs := validatePluginMaturity(root, meta, nil, nil, &betaMaturityManifest{Plugins: []betaMaturityEntry{entry}})
		require.Len(t, errs, 1)
		require.Contains(t, errs[0], "func Test")
	})

	t.Run("path_traversal_fails", func(t *testing.T) {
		root := t.TempDir()
		entry := writeValidArtifacts(t, root)
		entry.UserGuide = "../outside.md"
		meta := map[string]fwkplugin.PluginMetadata{
			entry.Type: {Type: entry.Type, Stability: fwkplugin.StabilityBeta},
		}
		errs := validatePluginMaturity(root, meta, nil, nil, &betaMaturityManifest{Plugins: []betaMaturityEntry{entry}})
		require.Len(t, errs, 1)
		require.Contains(t, errs[0], "repo-relative")
	})

	t.Run("overlap_with_grandfather_fails", func(t *testing.T) {
		root := t.TempDir()
		entry := writeValidArtifacts(t, root)
		meta := map[string]fwkplugin.PluginMetadata{
			entry.Type: {Type: entry.Type, Stability: fwkplugin.StabilityBeta},
		}
		errs := validatePluginMaturity(root, meta, []string{entry.Type}, nil, &betaMaturityManifest{Plugins: []betaMaturityEntry{entry}})
		require.Len(t, errs, 1)
		require.Contains(t, errs[0], "both")
	})
}

func snapshotInTreeRegistryMetadata(t *testing.T) map[string]fwkplugin.PluginMetadata {
	t.Helper()

	origReg := fwkplugin.Registry
	origMeta := fwkplugin.RegistryMetadata
	origDefault := fwkplugin.DefaultProducerRegistry
	origDeps := fwkplugin.PluginsWithPluginDependencies
	t.Cleanup(func() {
		fwkplugin.Registry = origReg
		fwkplugin.RegistryMetadata = origMeta
		fwkplugin.DefaultProducerRegistry = origDefault
		fwkplugin.PluginsWithPluginDependencies = origDeps
	})

	fwkplugin.Registry = map[string]fwkplugin.FactoryFunc{}
	fwkplugin.RegistryMetadata = map[string]fwkplugin.PluginMetadata{}
	fwkplugin.DefaultProducerRegistry = map[string]string{}
	fwkplugin.PluginsWithPluginDependencies = map[string]fwkplugin.ConfigParserFunc{}

	NewRunner().registerInTreePlugins()
	return maps.Clone(fwkplugin.RegistryMetadata)
}

func loadPluginList(path string) ([]string, error) {
	data, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	var entries []string
	scanner := bufio.NewScanner(bytes.NewReader(data))
	for scanner.Scan() {
		line := strings.TrimSpace(scanner.Text())
		if line == "" || strings.HasPrefix(line, "#") {
			continue
		}
		entries = append(entries, line)
	}
	if err := scanner.Err(); err != nil {
		return nil, err
	}
	return entries, nil
}

func loadBetaMaturityManifest(path string) (*betaMaturityManifest, error) {
	data, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	var manifest betaMaturityManifest
	if err := yaml.UnmarshalStrict(data, &manifest); err != nil {
		return nil, err
	}
	return &manifest, nil
}

func validatePluginMaturity(
	repoRoot string,
	metadata map[string]fwkplugin.PluginMetadata,
	betaGrandfather []string,
	stableGrandfather []string,
	manifest *betaMaturityManifest,
) []string {
	var errs []string

	betaGFSet, dupErrs := indexUniqueNames(betaGrandfather, betaGrandfatherRelPath)
	errs = append(errs, dupErrs...)

	stableGFSet, dupErrs := indexUniqueNames(stableGrandfather, stableGrandfatherRelPath)
	errs = append(errs, dupErrs...)

	manifestSet := make(map[string]betaMaturityEntry, len(manifest.Plugins))
	for i, entry := range manifest.Plugins {
		pluginType := strings.TrimSpace(entry.Type)
		if pluginType == "" {
			errs = append(errs, fmt.Sprintf("%s: plugins[%d].type must not be empty", betaMaturityRelPath, i))
			continue
		}
		if _, dup := manifestSet[pluginType]; dup {
			errs = append(errs, fmt.Sprintf("%s: duplicate plugin type %q", betaMaturityRelPath, pluginType))
			continue
		}
		manifestSet[pluginType] = entry
		if _, inGF := betaGFSet[pluginType]; inGF {
			errs = append(errs, fmt.Sprintf("%s: plugin %q cannot appear in both %s and %s", betaMaturityRelPath, pluginType, betaGrandfatherRelPath, betaMaturityRelPath))
		}
		if _, inStableGF := stableGFSet[pluginType]; inStableGF {
			errs = append(errs, fmt.Sprintf("%s: plugin %q cannot appear in both %s and %s", betaMaturityRelPath, pluginType, stableGrandfatherRelPath, betaMaturityRelPath))
		}
		errs = append(errs, validateMaturityEntry(repoRoot, entry)...)
	}

	// Verify no stale grandfather or manifest entries.
	for _, pluginType := range sortedKeys(betaGFSet) {
		meta, ok := metadata[pluginType]
		if !ok {
			errs = append(errs, fmt.Sprintf("%s: stale entry %q is no longer registered (remove it)", betaGrandfatherRelPath, pluginType))
			continue
		}
		if meta.Stability != fwkplugin.StabilityBeta {
			errs = append(errs, fmt.Sprintf("%s: stale entry %q has stability %s, expected Beta (remove it)", betaGrandfatherRelPath, pluginType, meta.Stability))
		}
	}
	for _, pluginType := range sortedKeys(stableGFSet) {
		meta, ok := metadata[pluginType]
		if !ok {
			errs = append(errs, fmt.Sprintf("%s: stale entry %q is no longer registered (remove it)", stableGrandfatherRelPath, pluginType))
			continue
		}
		if meta.Stability != fwkplugin.StabilityStable {
			errs = append(errs, fmt.Sprintf("%s: stale entry %q has stability %s, expected Stable (remove it)", stableGrandfatherRelPath, pluginType, meta.Stability))
		}
	}
	for _, pluginType := range sortedKeys(manifestSet) {
		meta, ok := metadata[pluginType]
		if !ok {
			errs = append(errs, fmt.Sprintf("%s: entry %q is no longer registered", betaMaturityRelPath, pluginType))
			continue
		}
		if meta.Stability == fwkplugin.StabilityAlpha {
			errs = append(errs, fmt.Sprintf("%s: entry %q is registered at Alpha (remove manifest entry or promote plugin)", betaMaturityRelPath, pluginType))
		}
	}

	frozenStableConfigs, globErr := discoverFrozenStablePlugins(repoRoot)
	if globErr != nil {
		errs = append(errs, fmt.Sprintf("discover frozen stable plugin configs: %v", globErr))
	}

	// Verify every registered Beta and Stable plugin satisfies its tier requirements.
	for _, pluginType := range sortedKeys(metadata) {
		meta := metadata[pluginType]
		switch meta.Stability {
		case fwkplugin.StabilityAlpha:
			// Alpha plugins require no promotion artifacts.
		case fwkplugin.StabilityBeta:
			_, inGF := betaGFSet[pluginType]
			_, inManifest := manifestSet[pluginType]
			if !inGF && !inManifest {
				errs = append(errs, fmt.Sprintf("plugin %q is registered as Beta without an entry in %s (new plugins must start as Alpha)", pluginType, betaMaturityRelPath))
			}
		case fwkplugin.StabilityStable:
			if !frozenStableConfigs[pluginType] {
				errs = append(errs, fmt.Sprintf("plugin %q is registered as Stable without a frozen config at test/testdata/plugins/stable/v*/%s.yaml", pluginType, pluginType))
			}
			_, inStableGF := stableGFSet[pluginType]
			_, inManifest := manifestSet[pluginType]
			if !inStableGF && !inManifest {
				errs = append(errs, fmt.Sprintf("plugin %q is registered as Stable without Alpha-to-Beta artifacts in %s", pluginType, betaMaturityRelPath))
			}
		default:
			errs = append(errs, fmt.Sprintf("plugin %q has unknown stability level %q", pluginType, meta.Stability))
		}
	}

	return errs
}

func validateMaturityEntry(repoRoot string, entry betaMaturityEntry) []string {
	var errs []string

	if err := validateRepoGoTestFunc(repoRoot, entry.Benchmark, "Benchmark"); err != nil {
		errs = append(errs, fmt.Sprintf("%s (%s.benchmark): %v", betaMaturityRelPath, entry.Type, err))
	}
	if err := validateRepoGoTestFunc(repoRoot, entry.BehavioralTest, "Test"); err != nil {
		errs = append(errs, fmt.Sprintf("%s (%s.behavioral_test): %v", betaMaturityRelPath, entry.Type, err))
	}
	if err := validateNonEmptyRepoFile(repoRoot, entry.UserGuide); err != nil {
		errs = append(errs, fmt.Sprintf("%s (%s.user_guide): %v", betaMaturityRelPath, entry.Type, err))
	}
	if err := validateNonEmptyRepoFile(repoRoot, entry.ConfigExample); err != nil {
		errs = append(errs, fmt.Sprintf("%s (%s.config_example): %v", betaMaturityRelPath, entry.Type, err))
	}
	return errs
}

func resolveRepoFile(repoRoot, rel string) (string, error) {
	trimmed := strings.TrimSpace(rel)
	if trimmed == "" {
		return "", fmt.Errorf("path must not be empty")
	}
	if filepath.IsAbs(trimmed) {
		return "", fmt.Errorf("path %q must be repo-relative, not absolute", trimmed)
	}
	cleaned := filepath.Clean(trimmed)
	if cleaned == "." || cleaned == ".." || strings.HasPrefix(cleaned, ".."+string(filepath.Separator)) {
		return "", fmt.Errorf("path %q must be repo-relative without escaping the repo root", trimmed)
	}
	abs := filepath.Join(repoRoot, cleaned)
	info, err := os.Stat(abs)
	if err != nil {
		return "", fmt.Errorf("file %q does not exist: %w", trimmed, err)
	}
	if info.IsDir() {
		return "", fmt.Errorf("path %q must be a file, not a directory", trimmed)
	}
	return abs, nil
}

func validateNonEmptyRepoFile(repoRoot, rel string) error {
	abs, err := resolveRepoFile(repoRoot, rel)
	if err != nil {
		return err
	}
	data, err := os.ReadFile(abs)
	if err != nil {
		return err
	}
	if len(bytes.TrimSpace(data)) == 0 {
		return fmt.Errorf("file %q is empty", rel)
	}
	return nil
}

func validateRepoGoTestFunc(repoRoot, rel, funcPrefix string) error {
	abs, err := resolveRepoFile(repoRoot, rel)
	if err != nil {
		return err
	}
	if !strings.HasSuffix(abs, "_test.go") {
		return fmt.Errorf("file %q must be a *_test.go file", rel)
	}
	fset := token.NewFileSet()
	file, err := parser.ParseFile(fset, abs, nil, 0)
	if err != nil {
		return fmt.Errorf("parse %q: %w", rel, err)
	}
	for _, decl := range file.Decls {
		fn, ok := decl.(*ast.FuncDecl)
		if !ok || fn.Recv != nil {
			continue
		}
		if fn.Name.Name == "TestMain" {
			continue
		}
		if strings.HasPrefix(fn.Name.Name, funcPrefix) && fn.Type.Params != nil && len(fn.Type.Params.List) == 1 {
			return nil
		}
	}
	return fmt.Errorf("file %q must define at least one top-level func %s*", rel, funcPrefix)
}

func discoverFrozenStablePlugins(repoRoot string) (map[string]bool, error) {
	files, err := filepath.Glob(filepath.Join(repoRoot, stableConfigsRelGlob))
	if err != nil {
		return nil, err
	}
	found := make(map[string]bool, len(files))
	for _, f := range files {
		found[strings.TrimSuffix(filepath.Base(f), ".yaml")] = true
	}
	return found, nil
}

func indexUniqueNames(items []string, source string) (map[string]struct{}, []string) {
	set := make(map[string]struct{}, len(items))
	var errs []string
	if !slices.IsSorted(items) {
		errs = append(errs, fmt.Sprintf("%s: entries must be sorted alphabetically", source))
	}
	for _, item := range items {
		if _, dup := set[item]; dup {
			errs = append(errs, fmt.Sprintf("%s: duplicate entry %q", source, item))
			continue
		}
		set[item] = struct{}{}
	}
	return set, errs
}

func sortedKeys[V any](m map[string]V) []string {
	keys := make([]string, 0, len(m))
	for k := range m {
		keys = append(keys, k)
	}
	sort.Strings(keys)
	return keys
}

func mustWriteRepoFile(t *testing.T, root, rel, content string) {
	t.Helper()
	full := filepath.Join(root, filepath.FromSlash(rel))
	require.NoError(t, os.MkdirAll(filepath.Dir(full), 0o755))
	require.NoError(t, os.WriteFile(full, []byte(content), 0o600))
}
