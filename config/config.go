// Package config reads, normalises and validates config/network.yaml — the single source of truth for
// the architecture, the image preprocessing and the learning-rate policy.
//
// Both --train and --classify read the same file through the same code path (SPEC.md §5.3): a GoMLX
// checkpoint stores tensors only, so the activation function and the preprocessing live exclusively here.
package config

import (
	"fmt"
	"math"
	"os"
	"path/filepath"
	"sort"
	"strconv"
	"strings"

	"github.com/gomlx/gomlx/ml/layers/activation"
	"gopkg.in/yaml.v3"
)

// SchemaVersion is the config format version understood by this program.
const SchemaVersion = 1

// DefaultPath is where the config lives; the CLI takes --config to override it. The file is deliberately
// inside the package directory so that a fresh clone works without any setup (SPEC.md §5).
const DefaultPath = "config/network.yaml"

// Accepted values for the enumerated config fields.
const (
	OptimizerAdam = "adam"
	OptimizerSGD  = "sgd"

	ResampleApproxBilinear = "approx_bilinear"
	ResampleCatmullRom     = "catmull_rom"

	NormalizeZeroToOne = "zeroToOne"
	NormalizeMeanStd   = "meanStd"

	SplitClassStratified = "class-stratified"
	SplitDomainHoldout   = "domain-holdout"

	ScheduleConstant     = "constant"
	ScheduleCosine       = "cosine"
	ScheduleCosineWarmup = "cosine_warmup"
)

var (
	// Optimizers is the set accepted by training.optimizer.
	Optimizers = []string{OptimizerAdam, OptimizerSGD}

	// Resamplers is the set accepted by image.resample.
	Resamplers = []string{ResampleApproxBilinear, ResampleCatmullRom}

	// Normalizers is the set accepted by image.normalize.
	Normalizers = []string{NormalizeZeroToOne, NormalizeMeanStd}

	// Strategies is the set accepted by split.strategy.
	Strategies = []string{SplitClassStratified, SplitDomainHoldout}

	// Schedules is the set accepted by training.lr_schedule.
	Schedules = []string{ScheduleConstant, ScheduleCosine, ScheduleCosineWarmup}

	// ActivationNames lists the activation names accepted by architecture.activation. It is exactly the
	// set GoMLX's activation.FromName understands (verified against v0.28.47); names are matched
	// case-insensitively and underscores are NOT accepted ("leakyrelu", not "leaky_relu").
	ActivationNames = []string{
		"none", "relu", "sigmoid", "hardsigmoid", "leakyrelu", "selu", "swish", "hardswish",
		"silu", "tanh", "gelu", "geluapprox", "gelu_pytorch_tanh", "swiglu", "softplus",
	}
)

// Architecture is the MLP shape plus the activation function applied by every hidden layer.
type Architecture struct {
	HiddenLayers  []int   `yaml:"hidden_layers"`
	OutputNeurons int     `yaml:"output_neurons"`
	Activation    string  `yaml:"activation"`
	Bias          bool    `yaml:"bias"`
	LayerNorm     bool    `yaml:"layer_norm"`
	Dropout       float64 `yaml:"dropout"`
}

// Image is the preprocessing contract shared by --train and --classify (SPEC.md §4).
type Image struct {
	Width     int    `yaml:"width"`
	Height    int    `yaml:"height"`
	Channels  int    `yaml:"channels"`
	Resample  string `yaml:"resample"`
	Normalize string `yaml:"normalize"`
	PadSquare bool   `yaml:"pad_square"`
}

// Training holds the optimiser policy. Every learning-rate number lives here (§5.4).
type Training struct {
	Seed               int64   `yaml:"seed"`
	Epochs             int     `yaml:"epochs"`
	BatchSize          int     `yaml:"batch_size"`
	Optimizer          string  `yaml:"optimizer"`
	LearningRate       float64 `yaml:"learning_rate"`
	LRSchedule         string  `yaml:"lr_schedule"`
	LRCycles           int     `yaml:"lr_cycles"`       // GoMLX reads this param as an int (§6 gotcha 8).
	LRPeriodSteps      int     `yaml:"lr_period_steps"` // length of ONE cosine period; 0 = derived (§5.4).
	LRMin              float64 `yaml:"lr_min"`
	LRWarmUpSteps      int     `yaml:"lr_warmup_steps"`
	EvalEveryEpochs    int     `yaml:"eval_every_epochs"`
	ValidationFraction float64 `yaml:"validation_fraction"`
}

// Inference holds --classify's throughput knobs.
type Inference struct {
	BatchSize int `yaml:"batch_size"`
	Workers   int `yaml:"workers"`
}

// Split holds --split-data's knobs.
type Split struct {
	TrainFraction float64 `yaml:"train_fraction"`
	Seed          int64   `yaml:"seed"`
	Strategy      string  `yaml:"strategy"`

	// DomainMarker names the folder that holds real photographs, so --classify can report accuracy per
	// domain (§2). Default matches split.DefaultMarker; the sync is asserted in split's tests.
	DomainMarker string `yaml:"domain_marker"`
}

// Checkpoint holds GoMLX checkpoint knobs.
type Checkpoint struct {
	EveryEpochs int `yaml:"every_epochs"`
	Keep        int `yaml:"keep"`
}

// Paths holds every filesystem location the program uses, so nothing is hard-coded.
type Paths struct {
	Images             string `yaml:"images"`
	Output             string `yaml:"output"`
	TrainingData       string `yaml:"training_data"`
	ToBeClassifiedData string `yaml:"to_be_classified_data"`
	Model              string `yaml:"model"`
}

// Config is the whole YAML document.
type Config struct {
	SchemaVersion int          `yaml:"schema_version"`
	Architecture  Architecture `yaml:"architecture"`
	Image         Image        `yaml:"image"`
	Training      Training     `yaml:"training"`
	Inference     Inference    `yaml:"inference"`
	Split         Split        `yaml:"split"`
	Checkpoint    Checkpoint   `yaml:"checkpoint"`
	Paths         Paths        `yaml:"paths"`

	// Source is the file this config was read from: metadata for error messages only. It has no YAML key
	// and, because of the "-" tag, takes part in neither fingerprint (§5.3).
	Source string `yaml:"-"`
}

// Default returns the configuration shipped in config/network.yaml. Missing YAML keys fall back to these
// values, and the "baseline matches the shipped file" unit test keeps the two in sync.
func Default() *Config {
	return &Config{
		SchemaVersion: SchemaVersion,
		Architecture: Architecture{
			HiddenLayers:  []int{256, 128},
			OutputNeurons: 6,
			Activation:    "relu",
			Bias:          true,
			LayerNorm:     false,
			Dropout:       0.0,
		},
		Image: Image{
			Width: 30, Height: 30, Channels: 3,
			Resample: ResampleApproxBilinear, Normalize: NormalizeZeroToOne, PadSquare: false,
		},
		Training: Training{
			Seed: 42, Epochs: 60, BatchSize: 64, Optimizer: OptimizerAdam,
			LearningRate: 0.001, LRSchedule: ScheduleConstant, LRCycles: 1, LRMin: 0.0,
			LRPeriodSteps: 0, LRWarmUpSteps: 0, EvalEveryEpochs: 1, ValidationFraction: 0.0,
		},
		Inference:  Inference{BatchSize: 128, Workers: 8},
		Split:      Split{TrainFraction: 0.6, Seed: 42, Strategy: SplitClassStratified, DomainMarker: "3500"},
		Checkpoint: Checkpoint{EveryEpochs: 1, Keep: 3},
		Paths: Paths{
			Images: "assets/images", Output: "output",
			TrainingData: "output/training-data", ToBeClassifiedData: "output/to-be-classified-data",
			Model: "output/model",
		},
	}
}

// Load reads path, fills in defaults for keys the user left out, normalises the values and validates
// them. classes (may be nil) is only used for checks that need the label set, e.g. output_neurons.
//
// Errors always name the offending YAML key, the bad value and the accepted alternatives (§5).
func Load(path string, classes []string) (*Config, error) {
	data, err := os.ReadFile(path)
	if err != nil {
		return nil, fmt.Errorf("cannot read config %s: %w", path, err)
	}
	cfg, err := Parse(data, classes)
	if err != nil {
		return nil, fmt.Errorf("config %s: %w", path, err)
	}
	cfg.Source = path
	return cfg, nil
}

// Parse is Load without the file, so it is unit-testable with a snippet.
func Parse(data []byte, classes []string) (*Config, error) {
	cfg := Default()
	dec := yaml.NewDecoder(strings.NewReader(string(data)))
	dec.KnownFields(true) // a typo'd key is an error, not a silent default (§5).
	if err := dec.Decode(cfg); err != nil {
		return nil, fmt.Errorf("invalid YAML: %w", err)
	}
	if cfg.SchemaVersion != SchemaVersion {
		return nil, fmt.Errorf("schema_version: got %d, this build understands %d",
			cfg.SchemaVersion, SchemaVersion)
	}
	// Activation names are case-insensitive and underscore-hostile; normalise once, here, so the
	// fingerprint and GoMLX always see the same spelling (§5.1, §5.3).
	cfg.Architecture.Activation = strings.ToLower(strings.TrimSpace(cfg.Architecture.Activation))
	if err := cfg.Validate(classes); err != nil {
		return nil, err
	}
	return cfg, nil
}

// Validate reports the first batch of problems it finds (all of them, not just the first) in the same
// "key: message" style.
func (c *Config) Validate(classes []string) error {
	var problems []string
	add := func(key, format string, args ...any) {
		problems = append(problems, fmt.Sprintf("%s: %s", key, fmt.Sprintf(format, args...)))
	}

	// architecture
	if n := len(c.Architecture.HiddenLayers); n > 8 {
		add("architecture.hidden_layers", "at most 8 hidden layers, got %d", n)
	}
	for i, units := range c.Architecture.HiddenLayers {
		if units < 1 || units > 4096 {
			add("architecture.hidden_layers", "layer %d must be within 1..4096 neurons, got %d", i, units)
		}
	}
	if units := c.Architecture.OutputNeurons; units < 1 || units > 64 {
		add("architecture.output_neurons", "must be within 1..64, got %d", units)
	}
	if _, err := ActivationType(c.Architecture.Activation); err != nil {
		add("architecture.activation", "%v", err)
	}
	if c.Architecture.Dropout < 0 || c.Architecture.Dropout > 0.9 {
		add("architecture.dropout", "must be within 0..0.9, got %v", c.Architecture.Dropout)
	}

	// image
	if c.Image.Width < 1 || c.Image.Width > 512 {
		add("image.width", "must be within 1..512, got %d", c.Image.Width)
	}
	if c.Image.Height < 1 || c.Image.Height > 512 {
		add("image.height", "must be within 1..512, got %d", c.Image.Height)
	}
	if c.Image.Channels != 1 && c.Image.Channels != 3 {
		add("image.channels", "must be 1 (luma) or 3 (RGB), got %d", c.Image.Channels)
	}
	add = enum(add, "image.resample", c.Image.Resample, Resamplers)
	add = enum(add, "image.normalize", c.Image.Normalize, Normalizers)

	// training
	if c.Training.Epochs < 1 || c.Training.Epochs > 10_000 {
		add("training.epochs", "must be within 1..10000, got %d", c.Training.Epochs)
	}
	if c.Training.BatchSize < 1 || c.Training.BatchSize > 2048 {
		add("training.batch_size", "must be within 1..2048, got %d", c.Training.BatchSize)
	}
	if !(c.Training.LearningRate > 0 && c.Training.LearningRate < 1) {
		add("training.learning_rate", "must be within (0, 1), got %v", c.Training.LearningRate)
	}
	add = enum(add, "training.optimizer", c.Training.Optimizer, Optimizers)
	add = enum(add, "training.lr_schedule", c.Training.LRSchedule, Schedules)
	// Plain ranges are checked whatever the schedule is, so a typo in a knob that only bites 60 epochs
	// later fails at parse time (§5 validation rules).
	if c.Training.LRWarmUpSteps < 0 || c.Training.LRWarmUpSteps > 100_000 {
		add("training.lr_warmup_steps", "must be within 0..100000, got %d", c.Training.LRWarmUpSteps)
	}
	if c.Training.LRPeriodSteps < 0 || c.Training.LRPeriodSteps > 10_000_000 {
		add("training.lr_period_steps", "must be within 0..10000000 (0 = derived from the epoch budget), got %d",
			c.Training.LRPeriodSteps)
	}
	if c.Training.LRSchedule != ScheduleConstant {
		if c.Training.LRCycles < 1 || c.Training.LRCycles > 64 {
			add("training.lr_cycles", "must be within 1..64 when lr_schedule is a cosine schedule, got %d",
				c.Training.LRCycles)
		}
		if !(c.Training.LRMin >= 0) || c.Training.LRMin >= c.Training.LearningRate {
			add("training.lr_min", "must satisfy 0 <= lr_min < learning_rate (%v), got %v",
				c.Training.LearningRate, c.Training.LRMin)
		}
	}
	if c.Training.EvalEveryEpochs < 1 {
		add("training.eval_every_epochs", "must be >= 1, got %d", c.Training.EvalEveryEpochs)
	}
	if c.Training.ValidationFraction < 0 || c.Training.ValidationFraction >= 0.5 {
		add("training.validation_fraction", "must be within 0..0.5, got %v", c.Training.ValidationFraction)
	}

	// inference
	if c.Inference.BatchSize < 1 || c.Inference.BatchSize > 4096 {
		add("inference.batch_size", "must be within 1..4096, got %d", c.Inference.BatchSize)
	}
	if c.Inference.Workers < 1 || c.Inference.Workers > 64 {
		add("inference.workers", "must be within 1..64, got %d (measured: 8 is already past the knee, §8)",
			c.Inference.Workers)
	}

	// split
	if !(c.Split.TrainFraction > 0 && c.Split.TrainFraction < 1) {
		add("split.train_fraction", "must be within (0, 1), e.g. 0.6, got %v", c.Split.TrainFraction)
	}
	if math.Trunc(c.Split.TrainFraction) != c.Split.TrainFraction { // i.e. it is not a whole number
		if frac := c.Split.TrainFraction * 100; math.Abs(frac-math.Trunc(frac)) > 1e-9 {
			add("split.train_fraction", "must be a whole percentage (e.g. 0.6), got %v", c.Split.TrainFraction)
		}
	}
	add = enum(add, "split.strategy", c.Split.Strategy, Strategies)
	if strings.TrimSpace(c.Split.DomainMarker) == "" {
		add("split.domain_marker", "must not be empty (use \"none\" to disable per-domain reporting)")
	} else if strings.ContainsAny(c.Split.DomainMarker, `/[\`) {
		add("split.domain_marker", "must be a single folder name, got %q", c.Split.DomainMarker)
	}

	// checkpoint
	if c.Checkpoint.EveryEpochs < 1 {
		add("checkpoint.every_epochs", "must be >= 1, got %d", c.Checkpoint.EveryEpochs)
	}
	if c.Checkpoint.Keep < 1 || c.Checkpoint.Keep > 20 {
		add("checkpoint.keep", "must be within 1..20, got %d", c.Checkpoint.Keep)
	}

	// paths
	for key, val := range map[string]string{
		"paths.images": c.Paths.Images, "paths.output": c.Paths.Output,
		"paths.training_data": c.Paths.TrainingData, "paths.to_be_classified_data": c.Paths.ToBeClassifiedData,
		"paths.model": c.Paths.Model,
	} {
		if strings.TrimSpace(val) == "" {
			add(key, "must not be empty")
		}
	}
	if c.Paths.TrainingData != "" && c.Paths.TrainingData == c.Paths.ToBeClassifiedData {
		add("paths.training_data", "must differ from paths.to_be_classified_data, both are %q",
			c.Paths.TrainingData)
	}

	// needs the label set
	if len(classes) > 0 && c.Architecture.OutputNeurons != len(classes) {
		add("architecture.output_neurons", "must equal the number of classes (%d: %s), got %d",
			len(classes), strings.Join(classes, ", "), c.Architecture.OutputNeurons)
	}

	if len(problems) == 0 {
		return nil
	}
	sort.Strings(problems)
	if len(problems) == 1 {
		return fmt.Errorf("%s", problems[0])
	}
	return fmt.Errorf("%d config problems:\n  - %s", len(problems), strings.Join(problems, "\n  - "))
}

// enum returns an appender that records a problem unless value is in allowed. It closes over the outer
// add so all problems land in one report.
func enum(add func(key, format string, args ...any), key, value string, allowed []string) func(key, format string, args ...any) {
	if InList(value, allowed) {
		return add
	}
	add(key, "must be one of [%s], got %q", strings.Join(allowed, ", "), value)
	return add
}

// InList reports whether value is in allowed (exact, case-sensitive).
func InList(value string, allowed []string) bool {
	for _, a := range allowed {
		if a == value {
			return true
		}
	}
	return false
}

// ActivationType maps a config activation name to the GoMLX constant. activation.FromName panics on an
// unknown name, so the recover turns it into the error the CLI needs (§6 gotcha 1 territory).
func ActivationType(name string) (activation.Type, error) {
	norm := strings.ToLower(strings.TrimSpace(name))
	if norm == "" {
		return activation.TypeNone, fmt.Errorf("must not be empty, e.g. relu or sigmoid")
	}
	if strings.Contains(norm, "_") && norm != "gelu_pytorch_tanh" {
		return activation.TypeNone, fmt.Errorf("%q is not a GoMLX activation name: underscores are not "+
			"accepted (write %s), e.g. leakyrelu, geluapprox", name, strings.ReplaceAll(norm, "_", ""))
	}
	var act activation.Type
	err := func() (err error) {
		defer func() {
			if r := recover(); r != nil {
				err = fmt.Errorf("%q is not a GoMLX activation name; accepted: %s", name,
					strings.Join(ActivationNames, ", "))
			}
		}()
		act = activation.FromName(norm)
		return nil
	}()
	if err != nil {
		return activation.TypeNone, err
	}
	return act, nil
}

// Activation returns the GoMLX activation type for this config.
func (c *Config) Activation() (activation.Type, error) {
	return ActivationType(c.Architecture.Activation)
}

// ActivationNotes returns human warnings about a legal but unusual activation choice (§5.1).
func (c *Config) ActivationNotes() []string {
	switch c.Architecture.Activation {
	case "none":
		return []string{"activation: none makes every Dense+act layer linear, so the whole MLP collapses " +
			"into one linear map no matter how many hidden layers are listed"}
	case "swiglu":
		return []string{"activation: swiglu is gated and \"halves the last dimension\" (GoMLX doc for " +
			"layers.DenseBuilder.WithActivation): the builder therefore multiplies every layer's width by " +
			"HiddenDimMultiplier (2), so the graph really holds [512,256] for hidden_layers [256,128] and the " +
			"parameters roughly double"}
	case "sigmoid":
		return []string{"activation: sigmoid saturates on [0,1] inputs and is narrow about the learning " +
			"rate: measured on this data it ties relu at 0.001 (91.77% against relu's 91.5-92.0%) and never leaves " +
			"chance level at 0.005 or 0.01. If the loss sits near 1.79 = ln(6) from the first epoch, lower " +
			"training.learning_rate — raising it is what kills it here (§5.1)"}
	}
	return nil
}

// LRScheduleNotes warns about knobs that only take effect in another mode (§5 validation rules).
func (c *Config) LRScheduleNotes() []string {
	if c.Training.LRSchedule == ScheduleConstant {
		if c.Training.LRCycles != 1 || c.Training.LRMin != 0 || c.Training.LRWarmUpSteps != 0 ||
			c.Training.LRPeriodSteps != 0 {
			return []string{"training.lr_cycles / lr_period_steps / lr_min / lr_warmup_steps are set but " +
				"lr_schedule is constant, so they are ignored: training.learning_rate is used from the first " +
				"to the last step"}
		}
		return nil
	}
	if c.Training.LRSchedule == ScheduleCosine && c.Training.LRWarmUpSteps != 0 {
		return []string{"training.lr_schedule is cosine but lr_warmup_steps is set — GoMLX warms up for any " +
			"cosine schedule, so this behaves like lr_schedule: cosine_warmup; say so explicitly to keep the " +
			"config readable"}
	}
	return nil
}

// FeatureCount is the number of input features, i.e. width × height × channels (2 700 by default).
func (c *Config) FeatureCount() int {
	return c.Image.Width * c.Image.Height * c.Image.Channels
}

// HiddenDimMultiplier is 2 for gated activations (swiglu) and 1 for everything else.
//
// GoMLX applies a gated activation by splitting the projection's columns in half, so the *requested*
// width has to be multiplied out by the caller — see the doc comment of layers.DenseBuilder.WithActivation
// and SPEC.md §6 gotcha 9. Non-gated activations are unaffected, which is why this returns 1.
func (c *Config) HiddenDimMultiplier() int {
	act, err := c.Activation()
	if err != nil {
		return 1
	}
	return act.HiddenDimMultiplier()
}

// LayerSpec is one Dense layer of the MLP, gated widths already applied.
//
// GoMLX implements a gated activation (swiglu) by splitting the projection's columns in half, so
// `Dimensions` is what goes to layers.NewDense and `Effective` is what the *next* layer actually sees
// (see the doc of layers.DenseBuilder.WithActivation and SPEC.md §6 gotcha 9). For relu, sigmoid and
// every other non-gated name the two are equal.
type LayerSpec struct {
	Name       string // scope name under "model", e.g. hidden_0 — it becomes part of the checkpoint
	Dimensions int    // pre-activation width handed to layers.NewDense
	Effective  int    // width the following layer sees
	Output     bool   // the final logits layer carries no activation, so it is never gated
}

// Layers lists the hidden layers in order, followed by the output layer.
type Layers []LayerSpec

// Dimensions lists the widths handed to layers.NewDense, output layer included.
func (ls Layers) Dimensions() []int {
	out := make([]int, len(ls))
	for i, l := range ls {
		out[i] = l.Dimensions
	}
	return out
}

// EffectiveWidths lists the widths the *next* layer sees. They differ from Dimensions for a gated
// activation: swiglu projects to 512 and hands 256 on (§6 gotcha 9).
func (ls Layers) EffectiveWidths() []int {
	out := make([]int, len(ls))
	for i, l := range ls {
		out[i] = l.Effective
	}
	return out
}

// Outputs is the number of logits, i.e. the width the classifier ultimately returns.
func (ls Layers) Outputs() int {
	if len(ls) == 0 {
		return 0
	}
	return ls[len(ls)-1].Effective
}

func (c *Config) Layers() Layers {
	mult := c.HiddenDimMultiplier()
	out := make(Layers, 0, len(c.Architecture.HiddenLayers)+1)
	for i, units := range c.Architecture.HiddenLayers {
		out = append(out, LayerSpec{
			Name:       fmt.Sprintf("hidden_%d", i),
			Dimensions: units * mult,
			Effective:  units,
		})
	}
	return append(out, LayerSpec{
		Name:       "output",
		Dimensions: c.Architecture.OutputNeurons,
		Effective:  c.Architecture.OutputNeurons,
		Output:     true,
	})
}

// LayerWidths returns the widths to hand to layers.NewDense, multiplier already applied: one entry per
// hidden layer plus the output width. For relu/sigmoid these are the YAML numbers verbatim.
func (c *Config) LayerWidths() (hidden []int, output int) {
	ls := c.Layers()
	hidden = make([]int, 0, len(ls)-1)
	for _, l := range ls[:len(ls)-1] {
		hidden = append(hidden, l.Dimensions)
	}
	return hidden, ls[len(ls)-1].Dimensions
}

// ParameterCount is the trainable-parameter count for the configured MLP, gating multiplier included.
//
// A gated layer costs its *pre-activation* width (that is the kernel GoMLX allocates) but hands only
// Effective columns to the layer above it, so the chain has to be walked layer by layer — the output
// layer is 6 wide no matter how wide the last hidden layer's gate is.
func (c *Config) ParameterCount() int {
	prev := c.FeatureCount()
	total := 0
	for _, l := range c.Layers() {
		total += c.layerParams(prev, l.Dimensions)
		prev = l.Effective
	}
	return total
}

func (c *Config) layerParams(in, out int) int {
	n := in * out
	if c.Architecture.Bias {
		n += out
	}
	return n
}

// GraphFingerprint is the §5.3 guard value for this config and the given label order. The file the config
// came from (Source) is deliberately not part of it: the same settings in another file are the same graph.
func (c *Config) GraphFingerprint(classes []string) string { return GraphFingerprint(c, classes) }

// String renders the effective settings for stdout, one line (§3.3 step 4).
func (c *Config) String() string {
	hidden := "[]"
	if len(c.Architecture.HiddenLayers) > 0 {
		hidden = "[" + strings.Join(ints(c.Architecture.HiddenLayers), ",") + "]"
	}
	lr := fmt.Sprintf("lr=%s schedule=%s", strconv.FormatFloat(c.Training.LearningRate, 'g', -1, 64),
		c.Training.LRSchedule)
	if c.Training.LRSchedule != ScheduleConstant {
		lr += fmt.Sprintf(" cycles=%d min=%s warmup=%d", c.Training.LRCycles,
			strconv.FormatFloat(c.Training.LRMin, 'g', -1, 64), c.Training.LRWarmUpSteps)
	}
	return fmt.Sprintf("activation=%s hidden=%s output=%d bias=%v layer_norm=%v dropout=%v · image=%dx%dx%d/%s/%s%s · %s",
		c.Architecture.Activation, hidden, c.Architecture.OutputNeurons, c.Architecture.Bias,
		c.Architecture.LayerNorm, c.Architecture.Dropout,
		c.Image.Width, c.Image.Height, c.Image.Channels, c.Image.Resample, c.Image.Normalize,
		map[bool]string{true: ", padded to square", false: ""}[c.Image.PadSquare], lr)
}

func ints(v []int) []string {
	out := make([]string, len(v))
	for i, n := range v {
		out[i] = strconv.Itoa(n)
	}
	return out
}

// ModelDir, OutputDir etc. resolve the configured paths.
func (c *Config) OutputDir() string { return filepath.Clean(c.Paths.Output) }

// TrainingDataDir returns the directory --split-data writes and --train reads.
func (c *Config) TrainingDataDir() string { return filepath.Clean(c.Paths.TrainingData) }

// ClassifiedDataDir returns the directory --split-data writes and --classify reads.
func (c *Config) ClassifiedDataDir() string { return filepath.Clean(c.Paths.ToBeClassifiedData) }

// ModelDir returns the checkpoint directory.
func (c *Config) ModelDir() string { return filepath.Clean(c.Paths.Model) }

// ImagesDir returns the input data root.
func (c *Config) ImagesDir() string { return filepath.Clean(c.Paths.Images) }
