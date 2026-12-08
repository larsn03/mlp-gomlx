package config

import (
	"crypto/sha256"
	"encoding/hex"
	"fmt"
	"maps"
	"path/filepath"
	"slices"
	"sort"
	"strconv"
	"strings"

	"gopkg.in/yaml.v3"
)

// Fingerprints answer the question "is the config I am holding the config these weights were trained
// with?" — a GoMLX checkpoint stores tensors plus their shapes, but neither the activation function nor
// the image preprocessing, so the YAML is load-bearing (§5.3).
type Fingerprints struct {
	// Full covers every setting, training budget and seeds included. Provenance only.
	Full string `yaml:"full"`
	// Graph covers only what the graph and the input tensors depend on: architecture, image pipeline and
	// label order. --classify refuses to run when this one disagrees with the live config.
	Graph string `yaml:"graph"`
}

// Fingerprint computes both hashes. classes is the resolved label order (from classes.txt, derived from
// the folder names); it is part of the graph hash because a reordered label list silently renumbers every
// output neuron.
func Fingerprint(cfg *Config, classes []string) Fingerprints {
	base := canonical(cfg)
	fp := Fingerprints{Full: digestRows(flattenRows(base))}

	graph := maps.Clone(base)
	for _, drop := range []string{"training", "split", "checkpoint", "paths", "inference"} {
		delete(graph, drop)
	}
	graph["classes"] = classes
	fp.Graph = digestRows(flattenRows(graph))
	return fp
}

// GraphFingerprint is Fingerprint(cfg, classes).Graph, for callers that only need the guard value.
func GraphFingerprint(cfg *Config, classes []string) string {
	return Fingerprint(cfg, classes).Graph
}

// WriteFingerprints stores config.sha256 next to the checkpoint in the format §3.1 documents:
//
//	full  <sha256 of every effective setting>
//	graph <sha256 of the keys the graph and the input tensors depend on>
func WriteFingerprints(dir string, cfg *Config, classes []string) (Fingerprints, error) {
	fp := Fingerprint(cfg, classes)
	text := "# mlp config fingerprint — written by --train, do not edit\n" +
		"# --classify recomputes the graph hash from the live config; a mismatch means these weights\n" +
		"# belong to a different graph than the config claims (§5.3).\n" +
		fmt.Sprintf("full %s\ngraph %s\n", fp.Full, fp.Graph)
	p := filepath.Join(dir, "config.sha256")
	if err := writeAtomically(p, []byte(text), 0o644); err != nil {
		return fp, fmt.Errorf("config: write %s: %w", p, err)
	}
	return fp, nil
}

// LoadFingerprints reads config.sha256; a missing file keeps os.ErrNotExist so the caller can tell "no
// model trained yet" from a broken install.
func LoadFingerprints(dir string) (Fingerprints, error) {
	p := filepath.Join(dir, "config.sha256")
	data, err := readOrMissing(p)
	if err != nil {
		return Fingerprints{}, err
	}
	var fp Fingerprints
	for _, line := range strings.Split(string(data), "\n") {
		if strings.HasPrefix(strings.TrimSpace(line), "#") {
			continue
		}
		fields := strings.Fields(line)
		if len(fields) < 2 {
			continue
		}
		switch fields[0] {
		case "full":
			fp.Full = fields[1]
		case "graph":
			fp.Graph = fields[1]
		}
	}
	if fp.Graph == "" {
		return fp, fmt.Errorf("config: %s has no \"graph <sha>\" line — retrain, or pass --force", p)
	}
	return fp, nil
}

// CheckGraph compares this — live — config with the fingerprints stored in the model directory. A mismatch
// is a result, not an error: only I/O problems return one, because --classify --force has to be able to
// ignore the guard (§5.3).
func (c *Config) CheckGraph(modelDir string, classes []string) (stored, live Fingerprints, err error) {
	stored, err = LoadFingerprints(modelDir)
	if err != nil {
		return stored, Fingerprints{}, err
	}
	return stored, Fingerprint(c, classes), nil
}

// GraphDiff names the YAML keys that differ between the config a checkpoint was trained with and the live
// one, e.g. ["architecture.activation"]. §5.3 requires the error message to name them: "the success rate
// collapsed" is not a diagnosis, "architecture.activation: relu → sigmoid" is.
func (c *Config) GraphDiff(trained *Config, trainedClasses, liveClasses []string) []string {
	if trained == nil {
		return nil
	}
	old := graphRowIndex(trained, trainedClasses)
	cur := graphRowIndex(c, liveClasses)
	var out []string
	for _, k := range sortedKeysUnion(old, cur) {
		a, okA := old[k]
		b, okB := cur[k]
		if okA != okB || a != b {
			out = append(out, k)
		}
	}
	slices.Sort(out)
	return out
}

// GraphDiffValues renders GraphDiff's keys as "key: old → new" for the error message.
func GraphDiffValues(trained, live *Config, trainedClasses, liveClasses []string) []string {
	old := graphRowIndex(trained, trainedClasses)
	cur := graphRowIndex(live, liveClasses)
	var out []string
	for _, k := range sortedKeysUnion(old, cur) {
		a, okA := old[k]
		b, okB := cur[k]
		if okA != okB {
			out = append(out, fmt.Sprintf("%s: %s → %s", k, present(okA, a), present(okB, b)))
			continue
		}
		if a != b {
			out = append(out, fmt.Sprintf("%s: %s → %s", k, a, b))
		}
	}
	slices.Sort(out)
	return out
}

func present(ok bool, v string) string {
	if !ok {
		return "(not set)"
	}
	return v
}

// graphRowIndex flattens the guarded part of a config: architecture + image + label order, i.e. exactly
// what the graph fingerprint covers.
func graphRowIndex(cfg *Config, classes []string) map[string]string {
	m := canonical(cfg)
	for _, drop := range []string{"training", "split", "checkpoint", "paths", "inference"} {
		delete(m, drop)
	}
	m["classes"] = classes
	return rowIndex(m)
}

func rowIndex(m map[string]any) map[string]string {
	rows := flattenRows(m)
	out := make(map[string]string, len(rows))
	for _, r := range rows {
		out[r.key] = r.value
	}
	return out
}

// MatchesGraph reports whether the live config still describes the same graph.
func (fp Fingerprints) MatchesGraph(cfg *Config, classes []string) bool {
	return fp.Graph != "" && fp.Graph == GraphFingerprint(cfg, classes)
}

// canonical returns the config as a generic map whose key names come from the yaml tags, so both hashes
// and the mismatch messages speak the exact vocabulary of config/network.yaml (`layer_norm`, not
// `LayerNorm`). YAML round-tripping also erases key order and comments: two files with the same meaning
// must produce the same fingerprint (§5.3), and a reordered file is the same file.
func canonical(cfg *Config) map[string]any {
	data, err := yaml.Marshal(cfg)
	if err != nil {
		panic(fmt.Sprintf("config: marshal for fingerprint: %v", err))
	}
	var v map[string]any
	if err := yaml.Unmarshal(data, &v); err != nil {
		panic(fmt.Sprintf("config: parse for fingerprint: %v", err))
	}
	normalized, ok := normalizeMap(v).(map[string]any)
	if !ok {
		panic("config: canonical form is not a mapping")
	}
	return normalized
}

func normalizeMap(v any) any {
	switch tv := v.(type) {
	case map[string]any:
		out := make(map[string]any, len(tv))
		for k, val := range tv {
			out[strings.ToLower(k)] = normalizeMap(val)
		}
		return out
	case map[any]any:
		out := make(map[string]any, len(tv))
		for k, val := range tv {
			out[strings.ToLower(fmt.Sprint(k))] = normalizeMap(val)
		}
		return out
	case []any:
		out := make([]any, len(tv))
		for i, val := range tv {
			out[i] = normalizeMap(val)
		}
		return out
	default:
		return v
	}
}

// row is one leaf of the canonical config: a dotted YAML path and its printable value.
type row struct {
	key   string
	value string
}

func flattenRows(m map[string]any) []row {
	var rows []row
	flatten("", m, &rows)
	slices.SortFunc(rows, func(a, b row) int { return strings.Compare(a.key, b.key) })
	return rows
}

// flatten walks the map and emits one row per leaf. Nested lists keep their order (hidden_layers: [256,
// 128] must not hash the same as [128, 256]); nested maps are addressed by name, so Go's randomised map
// iteration can never change a digest.
func flatten(prefix string, v any, rows *[]row) {
	switch tv := v.(type) {
	case map[string]any:
		for k, val := range tv {
			p := k
			if prefix != "" {
				p = prefix + "." + k
			}
			flatten(p, val, rows)
		}
	case []any:
		if listIsScalar(tv) {
			// A list of scalars is one leaf: the diff then says "architecture.hidden_layers: [256 128] →
			// [512 256 128]", which is the key the user actually edited, not three indexed lines.
			*rows = append(*rows, row{key: prefix, value: formatList(tv)})
			return
		}
		for i, val := range tv {
			flatten(fmt.Sprintf("%s[%d]", prefix, i), val, rows)
		}
	default:
		*rows = append(*rows, row{key: prefix, value: formatValue(tv)})
	}
}

// formatValue renders a scalar the same way on every platform: floats in shortest round-trip form, so
// 0.001 never becomes 0.0010 or 1.000000e-03 depending on the build.
func formatValue(v any) string {
	switch tv := v.(type) {
	case nil:
		return "null"
	case string:
		// Quoted so that a string can never look like a list value.
		return strconv.Quote(tv)
	case bool:
		return strconv.FormatBool(tv)
	case int:
		return strconv.Itoa(tv)
	case int64:
		return strconv.FormatInt(tv, 10)
	case uint64:
		return strconv.FormatUint(tv, 10)
	case float32:
		return strconv.FormatFloat(float64(tv), 'g', -1, 32)
	case float64:
		return strconv.FormatFloat(tv, 'g', -1, 64)
	default:
		return fmt.Sprintf("%v", tv)
	}
}

// listIsScalar reports whether a decoded YAML sequence holds only scalars. Those are hashed as one value;
// a sequence of mappings (there are none in this schema, but a future one) is addressed per element.
func listIsScalar(v []any) bool {
	for _, e := range v {
		switch e.(type) {
		case map[string]any, map[any]any, []any:
			return false
		}
	}
	return true
}

func formatList(v []any) string {
	parts := make([]string, len(v))
	for i, e := range v {
		parts[i] = formatValue(e)
	}
	return "[" + strings.Join(parts, " ") + "]"
}

func digestRows(rows []row) string {
	h := sha256.New()
	for _, r := range rows {
		h.Write([]byte(r.key))
		h.Write([]byte{0x1d}) // group separator: cannot appear in a YAML scalar here
		h.Write([]byte(r.value))
		h.Write([]byte{'\n'})
	}
	return hex.EncodeToString(h.Sum(nil))
}

func sortedKeysUnion[V any](a, b map[string]V) []string {
	seen := make(map[string]struct{}, len(a)+len(b))
	for k := range a {
		seen[k] = struct{}{}
	}
	for k := range b {
		seen[k] = struct{}{}
	}
	out := make([]string, 0, len(seen))
	for k := range seen {
		out = append(out, k)
	}
	sort.Strings(out)
	return out
}
