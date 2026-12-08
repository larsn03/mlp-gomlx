// Package modelx wraps GoMLX: it builds the MLP described by config/network.yaml, feeds it the images
// produced by --split-data, and drives the training loop. Everything that decides *what the network is*
// comes from the config, because a GoMLX checkpoint stores only tensors — the activation and the
// preprocessing live in the YAML (§5.3 of SPEC.md).
package modelx

import (
	"errors"
	"fmt"

	"github.com/gomlx/compute/dtypes"
	"github.com/gomlx/gomlx/core/graph"
	"github.com/gomlx/gomlx/ml/layers"
	"github.com/gomlx/gomlx/ml/layers/activation"
	"github.com/gomlx/gomlx/ml/model"
	"github.com/gomlx/gomlx/ml/train/optimizer/cosineschedule"

	"mlp-gomlx/config"
)

// Model is a config plus the label order it was validated against. It is not the weights: it is the
// graph builder that turns those weights into logits the same way every time.
type Model struct {
	Cfg     *config.Config
	Classes []string

	act activationName
}

// activationName keeps the parsed GoMLX activation next to the YAML string that named it, so a log line
// can always quote the config's spelling rather than an enum number.
type activationName struct {
	Type     activation.Type
	Resolved string
}

// New validates the config against the discovered label set and resolves the activation name once, so a
// bad name is an error on the command line rather than a panic halfway through a graph build.
func New(cfg *config.Config, classes []string) (*Model, error) {
	if cfg == nil {
		return nil, errors.New("modelx.New: config is nil")
	}
	if len(classes) == 0 {
		return nil, errors.New("modelx.New: no classes given")
	}
	if err := cfg.Validate(classes); err != nil {
		return nil, err
	}
	act, err := cfg.Activation()
	if err != nil {
		return nil, fmt.Errorf("architecture.activation: %w", err)
	}
	return &Model{
		Cfg:     cfg,
		Classes: classes,
		act:     activationName{Type: act, Resolved: cfg.Architecture.Activation},
	}, nil
}

// Params is the trainable-parameter count of the graph this Model builds (725 126 for the shipped
// [256, 128] · relu · 30×30×3 config).
func (m *Model) Params() int { return m.Cfg.ParameterCount() }

// Fn is the graph builder handed to train.NewTrainer and to the inference Exec. It takes one input of
// shape [batch, features] float32 and returns logits [batch, len(Classes)] — deliberately *not* softmaxed:
// the loss is SparseCategoricalCrossEntropyLogits and --classify does its own softmax for confidence (§6).
//
// The scope names below are part of the on-disk contract: they are the variable names inside the
// checkpoint, so renaming "hidden_0" invalidates every existing checkpoint.
func (m *Model) Fn(scope *model.Scope, spec any, inputs []*graph.Node) []*graph.Node {
	g := inputs[0].Graph() // §6 gotcha 10: the graph comes from the input node.

	if m.Cfg.Training.LRSchedule != config.ScheduleConstant && scope.Store().IsTraining(g) {
		// Training graphs only: the annealed learning rate must not leak into eval or inference
		// (§5.4). FromScope reads the store params set by --train.
		cosineschedule.New(scope, g, dtypes.Float32).FromScope().Done()
	}

	// §6 gotcha 1: In("model") exactly once per build; every layer scope derives from this one.
	scope = scope.In("model")
	x := inputs[0]
	ls := m.Cfg.Layers()
	for _, l := range ls {
		layerScope := scope.In("%s", l.Name) // In takes a format string (§ vet), so the name goes through %s
		dense := layers.NewDense(layerScope, x, l.Dimensions).
			WithBias(m.Cfg.Architecture.Bias) // §6 gotcha 2: NewDense defaults to *no* bias.
		if !l.Output {
			dense = dense.WithActivation(m.act.Type)
		}
		x = dense.Done()
		if m.Cfg.Architecture.LayerNorm && !l.Output {
			x = layers.MustNormalizeByName(layerScope.In("norm"), layers.NormalizationLayerNorm, x)
		}
		if m.Cfg.Architecture.Dropout > 0 && !l.Output {
			// DropoutStatic is a no-op outside training graphs, so inference needs no special casing.
			x = layers.DropoutStatic(layerScope.In("dropout"), x, m.Cfg.Architecture.Dropout)
		}
	}
	return []*graph.Node{x}
}
