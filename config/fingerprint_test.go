package config

import (
	"os"
	"path/filepath"
	"strings"
	"testing"
)

// TestFingerprintsAreOrderAndCommentIndependent is the property the §5.3 guard rests on: the hash is over
// the settings, not over the file's layout.
func TestFingerprintsAreOrderAndCommentIndependent(t *testing.T) {
	a := `
# traffic sign MLP
schema_version: 1
architecture:
  hidden_layers: [256, 128]
  output_neurons: 6
  activation: relu
  bias: true
image:
  width: 30
  height: 30
  channels: 3
  normalize: zeroToOne
  resample: approx_bilinear
training:
  epochs: 60
  learning_rate: 0.001
`
	b := `
schema_version: 1
training:
  learning_rate: 0.001   # same value, different position
  epochs: 60
image:
  resample: approx_bilinear
  normalize: zeroToOne
  channels: 3
  height: 30
  width: 30
architecture:
  activation: RELU       # case-insensitive on purpose (§5.1)
  bias: true
  output_neurons: 6
  hidden_layers: [256, 128]
`
	ca, err := Parse([]byte(a), classes)
	if err != nil {
		t.Fatal(err)
	}
	cb, err := Parse([]byte(b), classes)
	if err != nil {
		t.Fatal(err)
	}
	for _, fp := range []func(*Config, []string) string{func(c *Config, cl []string) string { return Fingerprint(c, cl).Full }, GraphFingerprint} {
		x, y := fp(ca, classes), fp(cb, classes)
		if x != y {
			t.Errorf("fingerprint depends on YAML layout or case:\n  %s\n  %s", x, y)
		}
		if len(x) != 64 {
			t.Errorf("fingerprint %q is not a sha256 hex string", x)
		}
	}
}

// TestGraphFingerprintIgnoresRetrainingKnobs: changing epochs or the learning-rate schedule must never
// make --classify refuse to use an existing checkpoint (§5.3, §5.4).
func TestGraphFingerprintIgnoresRetrainingKnobs(t *testing.T) {
	base := Default()
	baseGraph := mustGraph(t, base)
	baseFull := mustFull(t, base)

	mutations := map[string]func(*Config){
		"training.epochs":              func(c *Config) { c.Training.Epochs = 30 },
		"training.batch_size":          func(c *Config) { c.Training.BatchSize = 128 },
		"training.optimizer":           func(c *Config) { c.Training.Optimizer = OptimizerSGD },
		"training.learning_rate":       func(c *Config) { c.Training.LearningRate = 0.01 },
		"training.lr_schedule":         func(c *Config) { c.Training.LRSchedule = ScheduleCosine },
		"training.lr_cycles":           func(c *Config) { c.Training.LRCycles = 4 },
		"training.lr_min":              func(c *Config) { c.Training.LRMin = 0.0005 },
		"training.lr_warmup_steps":     func(c *Config) { c.Training.LRWarmUpSteps = 500 },
		"training.seed":                func(c *Config) { c.Training.Seed = 7 },
		"training.eval_every_epochs":   func(c *Config) { c.Training.EvalEveryEpochs = 2 },
		"training.validation_fraction": func(c *Config) { c.Training.ValidationFraction = 0.1 },
		"inference.batch_size":         func(c *Config) { c.Inference.BatchSize = 256 },
		"inference.workers":            func(c *Config) { c.Inference.Workers = 12 },
		"split.seed":                   func(c *Config) { c.Split.Seed = 13 },
		"split.train_fraction":         func(c *Config) { c.Split.TrainFraction = 0.7 },
		"split.strategy":               func(c *Config) { c.Split.Strategy = SplitDomainHoldout },
		"checkpoint.every_epochs":      func(c *Config) { c.Checkpoint.EveryEpochs = 5 },
		"checkpoint.keep":              func(c *Config) { c.Checkpoint.Keep = 1 },
		"paths.images":                 func(c *Config) { c.Paths.Images = "elsewhere" },
		"paths.output":                 func(c *Config) { c.Paths.Output = "other-output" },
		"paths.model":                  func(c *Config) { c.Paths.Model = "other-model" },
	}
	for key, fn := range mutations {
		other := Default()
		fn(other)
		if got := mustGraph(t, other); got != baseGraph {
			t.Errorf("GraphFingerprint changed for %s (not a guarded key): %s != %s", key, got, baseGraph)
		}
		if got := mustFull(t, other); got == baseFull {
			t.Errorf("FullFingerprint should change for %s", key)
		}
	}
}

// TestGraphFingerprintTracksGuardedKeys is the other half of §5.3: every key that changes the graph or the
// way inputs are read must flip the hash — that is what makes relu-trained weights fail a sigmoid config.
func TestGraphFingerprintTracksGuardedKeys(t *testing.T) {
	baseGraph := mustGraph(t, Default())
	mutations := map[string]func(*Config){
		"architecture.activation":     func(c *Config) { c.Architecture.Activation = "sigmoid" },
		"architecture.hidden_layers":  func(c *Config) { c.Architecture.HiddenLayers = []int{512, 256, 128} },
		"architecture.output_neurons": func(c *Config) { c.Architecture.OutputNeurons = 7 },
		"architecture.bias":           func(c *Config) { c.Architecture.Bias = false },
		"architecture.layer_norm":     func(c *Config) { c.Architecture.LayerNorm = true },
		"architecture.dropout":        func(c *Config) { c.Architecture.Dropout = 0.1 },
		"image.width":                 func(c *Config) { c.Image.Width = 32 },
		"image.height":                func(c *Config) { c.Image.Height = 28 },
		"image.channels":              func(c *Config) { c.Image.Channels = 1 },
		"image.resample":              func(c *Config) { c.Image.Resample = ResampleCatmullRom },
		"image.normalize":             func(c *Config) { c.Image.Normalize = NormalizeMeanStd },
		"image.pad_square":            func(c *Config) { c.Image.PadSquare = true },
	}
	for key, fn := range mutations {
		other := Default()
		fn(other)
		if got := mustGraph(t, other); got == baseGraph {
			t.Errorf("GraphFingerprint did not change for %s — --classify would silently score the wrong graph", key)
		}
		diff := Default().GraphDiff(other, classes, classes)
		if len(diff) != 1 || diff[0] != key {
			t.Errorf("GraphDiff for %s = %v, want exactly that one key", key, diff)
		}
	}

	// The class list and its order are part of the graph: label index i is output neuron i.
	reordered := Default()
	if got := mustGraph(t, reordered, []string{classes[1], classes[0]}); got == mustGraph(t, reordered, classes) {
		t.Error("GraphFingerprint must change when the class order changes")
	}
	if got := mustGraph(t, reordered, []string{classes[0], classes[1], classes[2], classes[3], classes[4]}); got == mustGraph(t, reordered, classes) {
		t.Error("GraphFingerprint must change when the class list changes")
	}
	// No classes given at all (e.g. --classify before the split exists) must hash differently.
	if noClasses := GraphFingerprint(reordered, nil); noClasses == mustGraph(t, reordered, classes) {
		t.Error("GraphFingerprint must change between an empty and a populated class list")
	}
}

func TestWriteAndLoadFingerprints(t *testing.T) {
	modelDir := filepath.Join(t.TempDir(), "model")
	if err := os.MkdirAll(modelDir, 0o755); err != nil {
		t.Fatal(err)
	}
	cfg := Default()
	pair, err := WriteFingerprints(modelDir, cfg, classes)
	if err != nil {
		t.Fatalf("WriteFingerprints: %v", err)
	}
	if len(pair.Full) != 64 || len(pair.Graph) != 64 {
		t.Errorf("fingerprints = %+v, want sha256 hex strings", pair)
	}
	data, err := os.ReadFile(filepath.Join(modelDir, "config.sha256"))
	if err != nil {
		t.Fatal(err)
	}
	var values []string
	for _, line := range strings.Split(strings.TrimSpace(string(data)), "\n") {
		if !strings.HasPrefix(line, "#") {
			values = append(values, line)
		}
	}
	if len(values) != 2 || !strings.HasPrefix(values[0], "full ") || !strings.HasPrefix(values[1], "graph ") {
		t.Errorf("config.sha256 = %q, want two labelled lines (§3.1)", string(data))
	}
	back, err := LoadFingerprints(modelDir)
	if err != nil {
		t.Fatal(err)
	}
	if back != pair {
		t.Errorf("round trip = %+v, want %+v", back, pair)
	}

	stored, live, err := cfg.CheckGraph(modelDir, classes)
	if err != nil {
		t.Fatal(err)
	}
	if stored != live || stored.Graph != pair.Graph {
		t.Errorf("CheckGraph on an untouched config = (%+v, %+v), want them equal", stored, live)
	}

	// The M6 acceptance test: a relu-trained checkpoint plus sigmoid in the live config. The guard has to
	// name architecture.activation and nothing else, and spell out both values.
	sigmoid := Default()
	sigmoid.Architecture.Activation = "sigmoid"
	stored, liveNow, err := sigmoid.CheckGraph(modelDir, classes)
	if err != nil {
		t.Fatal(err)
	}
	if stored == liveNow {
		t.Error("guard did not fire after flipping architecture.activation")
	}
	if diff := cfg.GraphDiff(sigmoid, classes, classes); len(diff) != 1 || diff[0] != "architecture.activation" {
		t.Errorf("guard diff = %v, want [architecture.activation]", diff)
	}
	if got := GraphDiffValues(cfg, sigmoid, classes, classes); len(got) != 1 ||
		got[0] != `architecture.activation: "relu" → "sigmoid"` {
		// The quotes are deliberate: they come from the same formatter the digest uses, so the message can
		// never show "256" (a string) for 256 (a number).
		t.Errorf("guard diff values = %v, want the old and new activation spelled out", got)
	}

	if _, err := LoadFingerprints(filepath.Join(modelDir, "missing")); err == nil {
		t.Error("LoadFingerprints(missing) should fail")
	}
	noGraph := t.TempDir()
	if err := os.WriteFile(filepath.Join(noGraph, "config.sha256"), []byte("full abc\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	if _, err := LoadFingerprints(noGraph); err == nil || !strings.Contains(err.Error(), "graph") {
		t.Errorf("LoadFingerprints without a graph line = %v, want an error mentioning it", err)
	}
}

func mustGraph(t *testing.T, c *Config, cl ...[]string) string {
	t.Helper()
	list := classes
	if len(cl) > 0 && cl[0] != nil {
		list = cl[0]
	}
	return GraphFingerprint(c, list)
}

func mustFull(t *testing.T, c *Config) string {
	t.Helper()
	return Fingerprint(c, classes).Full
}
