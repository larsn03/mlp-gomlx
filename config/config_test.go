package config

import (
	"os"
	"path/filepath"
	"reflect"
	"strings"
	"testing"

	"github.com/gomlx/gomlx/ml/layers/activation"
)

// classes is the label set of assets/images/, sorted byte-wise (SPEC.md §2).
var classes = []string{
	"Fahrtrichtung links",
	"Fahrtrichtung rechts",
	"Stop",
	"Vorfahrt gewähren",
	"Vorfahrt von rechts",
	"Vorfahrtsstraße",
}

// TestShippedConfig pins the baseline of the file the user edits. If this fails, the shipped defaults and
// SPEC.md §5 disagree.
func TestShippedConfig(t *testing.T) {
	cfg, err := Load("network.yaml", classes)
	if err != nil {
		t.Fatalf("load shipped config: %v", err)
	}
	if got, want := cfg.SchemaVersion, SchemaVersion; got != want {
		t.Errorf("schema_version = %d, want %d", got, want)
	}
	if got, want := cfg.Architecture.Activation, "relu"; got != want {
		t.Errorf("activation = %q, want %q (relu is the shipped default)", got, want)
	}
	if got, want := cfg.Architecture.HiddenLayers, []int{256, 128}; !eqInts(got, want) {
		t.Errorf("hidden_layers = %v, want %v", got, want)
	}
	if got, want := cfg.Architecture.OutputNeurons, 6; got != want {
		t.Errorf("output_neurons = %d, want %d", got, want)
	}
	if got, want := cfg.FeatureCount(), 2700; got != want {
		t.Errorf("FeatureCount() = %d, want %d (30*30*3)", got, want)
	}
	// 2700*256 + 256 + 256*128 + 128 + 128*6 + 6 = 691456 + 32896 + 774 — SPEC.md §5.2 quotes this.
	if got, want := cfg.ParameterCount(), 725_126; got != want {
		t.Errorf("ParameterCount() = %d, want %d", got, want)
	}
	// cosine is the shipped default on measured evidence: the same network at a flat 0.001 scored 91.98%
	// held-out, cosine over the same 60 epochs scored 94.36% (README). constant stays supported — the run
	// that produced every §8 training number was a constant one.
	if got, want := cfg.Training.LRSchedule, ScheduleCosine; got != want {
		t.Errorf("lr_schedule = %q, want %q", got, want)
	}
	if got, want := cfg.Training.LearningRate, 0.001; got != want {
		t.Errorf("learning_rate = %v, want %v", got, want)
	}
	if got, want := cfg.Split.TrainFraction, 0.6; got != want {
		t.Errorf("train_fraction = %v, want %v", got, want)
	}
	if got, want := cfg.Split.Strategy, SplitClassStratified; got != want {
		t.Errorf("strategy = %q, want %q", got, want)
	}
	for _, note := range append(cfg.ActivationNotes(), cfg.LRScheduleNotes()...) {
		if strings.Contains(note, "ignored") {
			t.Errorf("shipped config should produce no lr warnings, got: %s", note)
		}
	}
}

// TestActivationTable is the §5.1 requirement: every documented name maps to the exact GoMLX constant.
func TestActivationTable(t *testing.T) {
	want := map[string]activation.Type{
		"none":              activation.TypeNone,
		"relu":              activation.TypeRelu,
		"sigmoid":           activation.TypeSigmoid,
		"hardsigmoid":       activation.TypeHardSigmoid,
		"leakyrelu":         activation.TypeLeakyRelu,
		"selu":              activation.TypeSelu,
		"swish":             activation.TypeSwish,
		"hardswish":         activation.TypeHardSwish,
		"silu":              activation.TypeSilu,
		"tanh":              activation.TypeTanh,
		"gelu":              activation.TypeGelu,
		"geluapprox":        activation.TypeGeluApprox,
		"gelu_pytorch_tanh": activation.TypeGeluApprox, // the one alias GoMLX defines
		"swiglu":            activation.TypeSwiGLU,
		"softplus":          activation.TypeSoftplus,
	}
	if len(want) != len(ActivationNames) {
		t.Fatalf("ActivationNames has %d entries but the table has %d — keep them in sync",
			len(ActivationNames), len(want))
	}
	for _, name := range ActivationNames {
		got, err := ActivationType(name)
		if err != nil {
			t.Errorf("ActivationType(%q) = error %v, want the constant", name, err)
			continue
		}
		if got != want[name] {
			t.Errorf("ActivationType(%q) = %v, want %v", name, got, want[name])
		}
		// GoMLX matches case-insensitively; so must we (SPEC.md §5.1).
		mixed := strings.ToUpper(name[:1]) + name[1:]
		if got2, err := ActivationType(mixed); err != nil || got2 != want[name] {
			t.Errorf("ActivationType(%q) = (%v, %v), want the same as %q", mixed, got2, err, name)
		}
	}
	// relu and sigmoid must both be reachable: nothing may hard-code one of them.
	for _, name := range []string{"relu", "sigmoid"} {
		if _, err := ActivationType(name); err != nil {
			t.Errorf("activation %q must be first-class: %v", name, err)
		}
	}
}

func TestActivationErrors(t *testing.T) {
	for _, tc := range []struct{ name, wantSubstr string }{
		{"", "must not be empty"},
		{"   ", "must not be empty"},
		{"rectifier", "not a GoMLX activation name"},
		{"relu6", "not a GoMLX activation name"},
		{"leaky_relu", "underscores are not accepted"},
		{"hard_sigmoid", "leakyrelu"}, // the suggestion must show the underscore-free spelling
	} {
		got, err := ActivationType(tc.name)
		if err == nil {
			t.Errorf("ActivationType(%q) = %v, want an error", tc.name, got)
			continue
		}
		if !strings.Contains(err.Error(), tc.wantSubstr) {
			t.Errorf("ActivationType(%q) error = %q, want it to mention %q", tc.name, err, tc.wantSubstr)
		}
		if strings.Contains(err.Error(), "panic") {
			t.Errorf("ActivationType(%q) leaked a panic message: %v", tc.name, err)
		}
	}
}

// TestParseAppliesDefaults covers "missing keys fall back to documented defaults" (§5).
func TestParseAppliesDefaults(t *testing.T) {
	cfg, err := Parse([]byte("schema_version: 1\n"), classes)
	if err != nil {
		t.Fatalf("minimal config: %v", err)
	}
	if want := Default(); !reflect.DeepEqual(cfg, want) {
		t.Errorf("minimal config = %+v, want the defaults %+v", cfg, want)
	}
	if _, err := Parse([]byte("schema_version: 2\n"), classes); err == nil {
		t.Error("schema_version 2 should be refused")
	}
}

func TestParseErrorsNameTheKey(t *testing.T) {
	for _, tc := range []struct{ yaml, wantSubstr string }{
		{"schema_version: 1\narchitectur:\n  hidden_layers: [256]\n", "field architectur not found in type config.Config"},
		{"schema_version: 1\narchitecture:\n  activation: relu\n  hidden_layers: [0]\n", "architecture.hidden_layers"},
		{"schema_version: 1\narchitecture:\n  activation: \"grelu\"\n", "architecture.activation"},
		{"schema_version: 1\nimage:\n  channels: 4\n", "image.channels"},
		{"schema_version: 1\nimage:\n  normalize: zscore\n", "image.normalize"},
		{"schema_version: 1\ntraining:\n  epochs: 0\n", "training.epochs"},
		{"schema_version: 1\ntraining:\n  learning_rate: 0\n", "training.learning_rate"},
		{"schema_version: 1\ntraining:\n  learning_rate: 0.01\n  lr_schedule: cosine\n  lr_min: 0.02\n", "training.lr_min"},
		{"schema_version: 1\ntraining:\n  learning_rate: 0.01\n  lr_schedule: cosine\n  lr_cycles: 0\n", "training.lr_cycles"},
		{"schema_version: 1\ntraining:\n  lr_schedule: warmup\nevaluator:\n", "field evaluator not found"},
		{"schema_version: 1\ninference:\n  workers: 0\n", "inference.workers"},
		{"schema_version: 1\nsplit:\n  train_fraction: 0.6667\n", "split.train_fraction"},
		{"schema_version: 1\nsplit:\n  strategy: random\n", "split.strategy"},
		{"schema_version: 1\nsplit:\n  domain_marker: \"3500/x\"\n", "split.domain_marker"},
		{"schema_version: 1\nsplit:\n  domain_marker: \"\"\n", "split.domain_marker"},
		{"schema_version: 1\ntraining:\n  lr_period_steps: -5\n", "training.lr_period_steps"},
		{"schema_version: 1\ncheckpoint:\n  keep: 0\n", "checkpoint.keep"},
		{"schema_version: 1\npaths:\n  model: \"\"\n", "paths.model"},
		{"schema_version: 1\npaths:\n  training_data: same\n  to_be_classified_data: same\n", "paths.training_data"},
		{"schema_version: 1\narchitecture:\n  output_neurons: 5\n", "must equal the number of classes"},
	} {
		_, err := Parse([]byte(tc.yaml), classes)
		if err == nil {
			t.Errorf("config %q: want an error, got none", tc.yaml)
			continue
		}
		if !strings.Contains(err.Error(), tc.wantSubstr) {
			t.Errorf("config %q: error = %q, want it to mention %q", tc.yaml, err, tc.wantSubstr)
		}
	}
}

// TestLRScheduleNotes covers the §5 rule that cosine-only keys warn instead of being silently dropped.
func TestLRScheduleNotes(t *testing.T) {
	cfg := Default()
	cfg.Training.LRCycles = 3
	notes := cfg.LRScheduleNotes()
	if len(notes) == 0 || !strings.Contains(notes[0], "lr_schedule is constant") {
		t.Errorf("want a warning that the cosine keys are ignored, got %v", notes)
	}

	cfg = Default()
	cfg.Training.LRSchedule = ScheduleCosine
	cfg.Training.LearningRate = 0.01
	if notes := cfg.LRScheduleNotes(); len(notes) != 0 {
		t.Errorf("cosine with defaults should be silent, got %v", notes)
	}

	cfg = Default()
	cfg.Training.LRSchedule = ScheduleCosineWarmup
	cfg.Training.LearningRate = 0.01
	cfg.Training.LRWarmUpSteps = 100
	if notes := cfg.LRScheduleNotes(); len(notes) != 0 {
		t.Errorf("cosine_warmup with warmup steps should be silent, got %v", notes)
	}

	cfg = Default()
	cfg.Architecture.Activation = "sigmoid"
	if notes := cfg.ActivationNotes(); len(notes) == 0 || !strings.Contains(notes[0], "learning_rate") {
		t.Errorf("sigmoid should come with an lr hint, got %v", notes)
	}
	cfg.Architecture.Activation = "none"
	if notes := cfg.ActivationNotes(); len(notes) == 0 || !strings.Contains(notes[0], "linear") {
		t.Errorf("activation none should warn about the linear collapse, got %v", notes)
	}
}

// TestGatedActivationWidths records §6 gotcha 9: a gated activation halves what it hands on, so the
// builder has to multiply the widths out — and the linear logits layer is the one layer that must not be.
func TestGatedActivationWidths(t *testing.T) {
	cfg := Default()
	if hidden, out := cfg.LayerWidths(); !eqInts(hidden, []int{256, 128}) || out != 6 {
		t.Errorf("relu LayerWidths() = %v, %d, want [256 128], 6", hidden, out)
	}
	if cfg.HiddenDimMultiplier() != 1 {
		t.Errorf("relu HiddenDimMultiplier() = %d, want 1", cfg.HiddenDimMultiplier())
	}

	cfg.Architecture.Activation = "swiglu"
	if cfg.HiddenDimMultiplier() != 2 {
		t.Fatalf("swiglu HiddenDimMultiplier() = %d, want 2", cfg.HiddenDimMultiplier())
	}
	// The dense layers are doubled, but each one hands only half its columns on, and the final layer is
	// linear, so it stays at output_neurons — six logits, not twelve.
	ls := cfg.Layers()
	if !eqInts(ls.Dimensions(), []int{512, 256, 6}) {
		t.Errorf("swiglu layer dimensions = %v, want [512 256 6]", ls.Dimensions())
	}
	if !eqInts(ls.EffectiveWidths(), []int{256, 128, 6}) {
		t.Errorf("swiglu effective widths = %v, want [256 128 6]", ls.EffectiveWidths())
	}
	if got := ls.Outputs(); got != 6 {
		t.Errorf("swiglu Outputs() = %d, want 6 — the logits layer carries no activation, so it is not gated", got)
	}
	want := 2700*512 + 512 + 256*256 + 256 + 128*6 + 6
	if got := cfg.ParameterCount(); got != want {
		t.Errorf("swiglu ParameterCount() = %d, want %d", got, want)
	}
	if notes := cfg.ActivationNotes(); len(notes) == 0 || !strings.Contains(notes[0], "halves") {
		t.Errorf("swiglu should warn about the gating multiplier, got %v", notes)
	}
}

func TestStringMentionsEverythingGuarded(t *testing.T) {
	cfg := Default()
	cfg.Architecture.Activation = "sigmoid"
	cfg.Training.LRSchedule = ScheduleCosine
	cfg.Training.LearningRate = 0.01
	cfg.Training.LRCycles = 2
	cfg.Training.LRMin = 0.0005
	s := cfg.String()
	for _, want := range []string{"activation=sigmoid", "hidden=[256,128]", "output=6", "30x30x3",
		"approx_bilinear", "zeroToOne", "lr=0.01", "schedule=cosine", "cycles=2", "min=0.0005"} {
		if !strings.Contains(s, want) {
			t.Errorf("config.String() = %q, missing %q", s, want)
		}
	}
}

func TestPathHelpers(t *testing.T) {
	cfg := Default()
	for _, tc := range []struct{ name, got, want string }{
		{"OutputDir", cfg.OutputDir(), "output"},
		{"TrainingDataDir", cfg.TrainingDataDir(), "output/training-data"},
		{"ClassifiedDataDir", cfg.ClassifiedDataDir(), "output/to-be-classified-data"},
		{"ModelDir", cfg.ModelDir(), "output/model"},
		{"ImagesDir", cfg.ImagesDir(), "assets/images"},
	} {
		if tc.got != filepath.ToSlash(tc.want) {
			t.Errorf("%s() = %q, want %q", tc.name, tc.got, tc.want)
		}
	}
}

// TestLoadMissingFile checks the error the CLI prints before the user has any config.
func TestLoadMissingFile(t *testing.T) {
	dir := t.TempDir()
	if _, err := Load(filepath.Join(dir, "nope.yaml"), classes); err == nil ||
		!strings.Contains(err.Error(), "cannot read config") {
		t.Errorf("Load(missing) = %v, want a \"cannot read config\" error", err)
	}
	if _, err := Load("network.yaml", classes); err != nil {
		t.Fatal(err)
	}
	cfgWithSource, err := Load("network.yaml", classes)
	if err != nil {
		t.Fatal(err)
	}
	if cfgWithSource.Source != "network.yaml" {
		t.Errorf("Source = %q, want the path it was loaded from (error messages name it)", cfgWithSource.Source)
	}
	// The load path is metadata: it must not move the fingerprint, or copying the file would break the
	// --classify guard of §5.3.
	bare, err := Parse(mustReadShipped(t), classes)
	if err != nil {
		t.Fatal(err)
	}
	if a, b := cfgWithSource.GraphFingerprint(classes), bare.GraphFingerprint(classes); a != b {
		t.Errorf("Source leaked into the graph fingerprint: %s != %s", a, b)
	}
	if a, b := Fingerprint(cfgWithSource, classes), Fingerprint(bare, classes); a != b {
		t.Errorf("Source leaked into the full fingerprint: %s != %s", a.Full, b.Full)
	}
	// A YAML syntax error must be reported as such, with the file name.
	bad := filepath.Join(dir, "bad.yaml")
	if err := os.WriteFile(bad, []byte("schema_version: 1\narchitecture: [oops\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	if _, err := Load(bad, classes); err == nil || !strings.Contains(err.Error(), "invalid YAML") {
		t.Errorf("Load(broken yaml) = %v, want an \"invalid YAML\" error", err)
	}
}

func mustReadShipped(t *testing.T) []byte {
	t.Helper()
	data, err := os.ReadFile("network.yaml")
	if err != nil {
		t.Fatal(err)
	}
	return data
}

func eqInts(a, b []int) bool {
	if len(a) != len(b) {
		return false
	}
	for i := range a {
		if a[i] != b[i] {
			return false
		}
	}
	return true
}
