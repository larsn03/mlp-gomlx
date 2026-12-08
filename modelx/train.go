package modelx

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"slices"
	"strconv"
	"strings"
	"time"

	"github.com/gomlx/compute"
	_ "github.com/gomlx/compute/gobackend" // pure-Go backend: no CGO, no downloads (SPEC.md §6)
	"github.com/gomlx/gomlx/core/tensors"
	"github.com/gomlx/gomlx/ml/dataset"
	"github.com/gomlx/gomlx/ml/model"
	"github.com/gomlx/gomlx/ml/model/checkpoint"
	"github.com/gomlx/gomlx/ml/train"
	"github.com/gomlx/gomlx/ml/train/loss"
	"github.com/gomlx/gomlx/ml/train/metric"
	"github.com/gomlx/gomlx/ml/train/optimizer"
	"github.com/gomlx/gomlx/ml/train/optimizer/cosineschedule"

	"mlp-gomlx/config"
	"mlp-gomlx/imagex"
)

// Backend returns the compute backend: $GOMLX_BACKEND wins, otherwise the pure-Go backend, so a fresh
// clone trains without CGO and without an XLA download (§6).
func Backend() (compute.Backend, error) {
	if _, set := os.LookupEnv(compute.ConfigEnvVar); !set {
		compute.DefaultConfig = "go"
	}
	b, err := compute.New()
	if err != nil {
		return nil, fmt.Errorf("compute backend %q: %w", compute.DefaultConfig, err)
	}
	return b, nil
}

// EpochReport is one line of output/train.log (§3.3 step 3). The JSON tags are the on-disk contract.
//
// TrainAcc is the moving average of the batch accuracies inside the epoch; EvalAcc is a full pass over
// the dataset in inference mode. With training.validation_fraction: 0 — the shipped default — that
// dataset is the training set, so EvalAcc is a no-dropout/no-training read of the training images, not a
// held-out number. The held-out number is what --classify computes (§3.4).
type EpochReport struct {
	Epoch    int     `json:"epoch"`
	Steps    int     `json:"steps"`
	Loss     float64 `json:"loss"`
	TrainAcc float64 `json:"train_acc"`
	EvalAcc  float64 `json:"eval_acc"`
	Secs     float64 `json:"secs"`

	// Step is the trainer's global step at the end of the epoch: the one number that proves an epoch ran
	// batches at all, and the only way to check --resume's arithmetic from the file alone (§6 gotcha 14).
	Step int64 `json:"step"`

	// Best is for the CLI's progress line; a checkpoint being "best" is already implied by the sequence.
	Best bool `json:"-"`
}

// TrainOptions is what --train needs: a validated config, the labels, and where to write.
type TrainOptions struct {
	Cfg     *config.Config
	Classes []string

	DataDir  string // default: cfg.TrainingDataDir()
	ModelDir string // default: cfg.ModelDir()
	LogPath  string // default: <cfg.OutputDir()>/train.log
	Resume   bool
	Backend  compute.Backend

	// OnEpoch is called once per epoch with the same numbers that go into train.log.
	OnEpoch func(EpochReport)

	// OnProgress reports the decode phase, so --train can show its progress bar (§3.3 step 2).
	OnProgress func(done, total int)
}

// TrainResult is what --train prints at the end, and what --classify later needs to know.
type TrainResult struct {
	Params    int
	Samples   int
	Steps     int // training steps per epoch
	Epochs    int
	Reports   []EpochReport
	Best      EpochReport
	Final     EpochReport
	BestStep  int64
	LoadSecs  time.Duration
	TrainSecs time.Duration
	TotalSecs time.Duration

	// StartEpoch is how far the restored checkpoint had got (--resume); 0 for a fresh run.
	StartEpoch int

	// Schedule reporting: LRSchedule is the YAML string, Period the cosine period in steps that was
	// actually installed (0 for constant).
	LRSchedule string
	Period     int

	ModelDir string
	BestDir  string

	Warnings []string
}

// Train implements §3.3: decode, build, run the epoch loop, log every epoch, keep checkpoints — and copy
// the config plus the label order next to the weights so that the model directory explains itself.
func Train(ctx context.Context, opt TrainOptions) (*TrainResult, error) {
	if opt.Cfg == nil {
		return nil, errors.New("modelx.Train: config is nil")
	}
	totalStart := time.Now() // decode + epochs, the number --train prints as "total"
	m, err := New(opt.Cfg, opt.Classes)
	if err != nil {
		return nil, err
	}
	if opt.DataDir == "" {
		opt.DataDir = opt.Cfg.TrainingDataDir()
	}
	if opt.ModelDir == "" {
		opt.ModelDir = opt.Cfg.ModelDir()
	}
	if opt.LogPath == "" {
		opt.LogPath = filepath.Join(opt.Cfg.OutputDir(), "train.log")
	}
	if opt.Cfg.Checkpoint.EveryEpochs < 1 {
		return nil, fmt.Errorf("checkpoint.every_epochs must be >= 1, got %d", opt.Cfg.Checkpoint.EveryEpochs)
	}

	// 1. Decode the training tree (§3.3 step 2).
	lo := LoadOptionsFrom(opt.Cfg, opt.DataDir, opt.Classes)
	lo.Progress = opt.OnProgress
	ds, err := Load(ctx, lo)
	if err != nil {
		return nil, err
	}
	if ds.Count() == 0 {
		return nil, fmt.Errorf("no usable images under %s", opt.DataDir)
	}
	if len(ds.Skipped) > 0 {
		// --split-data already decoded the whole source tree, so anything failing here means the data
		// changed underneath us. Training on a silently shortened set would be worse than stopping.
		return nil, fmt.Errorf("%d image(s) under %s could not be decoded — rerun ./mlp --split-data, which "+
			"decodes the tree and lists the offenders (%s)", len(ds.Skipped), opt.DataDir, firstSkip(ds.Skipped))
	}
	loadSecs := ds.DecodeSecs

	backend := opt.Backend
	if backend == nil {
		backend, err = Backend()
		if err != nil {
			return nil, err
		}
	}

	// 2. Store and seed: reproducible weight init and shuffling (§6).
	store := model.NewStore()
	if err := store.SetRNGStateFromSeed(opt.Cfg.Training.Seed); err != nil {
		return nil, fmt.Errorf("training.seed %d: %w", opt.Cfg.Training.Seed, err)
	}

	// The single YAML learning rate goes in as a store param: Adam reads that param, and so does the
	// cosine schedule (§6 gotcha 6 — never also pass the value to Adam(), it overrides the param).
	store.SetParam(optimizer.ParamLearningRate, opt.Cfg.Training.LearningRate)

	steps := (ds.Count() + opt.Cfg.Training.BatchSize - 1) / opt.Cfg.Training.BatchSize
	period := 0
	if opt.Cfg.Training.LRSchedule != config.ScheduleConstant {
		var err error
		period, err = cosinePeriod(opt.Cfg, steps)
		if err != nil {
			return nil, err
		}
		// §6 gotcha 12: only cosine_schedule_steps is written. GoMLX rejects steps and cycles together, and
		// cycles alone would anneal once per *epoch* under Loop.RunEpochs, because an epoch loop does not
		// know its step count until the first epoch has run.
		store.SetParam(cosineschedule.ParamPeriodSteps, period)
		store.SetParam(cosineschedule.ParamMinLearningRate, opt.Cfg.Training.LRMin)
		if opt.Cfg.Training.LRWarmUpSteps > 0 {
			// GoMLX honours the warmup for any cosine schedule; training.lr_schedule: cosine_warmup is the
			// spelling that says the author meant it (§5.4).
			store.SetParam(cosineschedule.ParamWarmUpSteps, opt.Cfg.Training.LRWarmUpSteps)
		}
	}

	// 3. Checkpoints. output/model/ holds the recent history for --resume; output/model/best/ always
	//    holds the best-so-far weights, which is what --classify loads (§3.3 step 4).
	bestDir := filepath.Join(opt.ModelDir, "best")
	if err := os.MkdirAll(opt.ModelDir, 0o755); err != nil {
		return nil, err
	}
	if !opt.Resume {
		// A checkpoint Handler loads whatever it finds when it is built, so a leftover tree from an
		// earlier run would silently seed a "fresh" training run with old weights.
		for _, dir := range []string{opt.ModelDir, bestDir} {
			if err := os.RemoveAll(dir); err != nil {
				return nil, fmt.Errorf("clearing %s: %w", dir, err)
			}
		}
	}
	if err := os.MkdirAll(bestDir, 0o755); err != nil {
		return nil, err
	}
	latest, err := checkpoint.Build(store).Dir(opt.ModelDir).Keep(opt.Cfg.Checkpoint.Keep).Done()
	if err != nil {
		return nil, fmt.Errorf("checkpoint dir %s: %w", opt.ModelDir, err)
	}
	if opt.Resume {
		has, err := latest.HasCheckpoints()
		if err != nil {
			return nil, fmt.Errorf("checkpoint dir %s: %w", opt.ModelDir, err)
		}
		if !has {
			return nil, fmt.Errorf("--resume: %s holds no checkpoint (train without --resume first)",
				opt.ModelDir)
		}
	}
	best, err := checkpoint.Build(store).Dir(bestDir).Keep(1).Done()
	if err != nil {
		return nil, fmt.Errorf("checkpoint dir %s: %w", bestDir, err)
	}

	// 4. Dataset: shuffled, last incomplete batch included, so every image trains and every image is
	//    evaluated. ds is *sorted* by (class, rel) here, and Shuffle() is what breaks that order per epoch.
	gds, err := dataset.InMemoryFromData(backend, "train", []any{ds.Inputs}, []any{ds.Labels})
	if err != nil {
		return nil, fmt.Errorf("dataset from %d images: %w", ds.Count(), err)
	}
	// The second argument drops the incomplete batch; we keep it, both so that every image trains and so
	// that the steps-per-epoch the resume arithmetic assumes is the one the loop actually performs.
	gds.BatchSize(opt.Cfg.Training.BatchSize, false).Shuffle()

	// 5. Trainer. Metric values are read back by name, so a change in GoMLX's registration order cannot
	//    silently swap the columns of train.log.
	opti, err := newOptimizer(opt.Cfg.Training.Optimizer)
	if err != nil {
		return nil, err
	}
	trainer := train.NewTrainer(backend, store, m.Fn,
		loss.SparseCategoricalCrossEntropyLogits, opti,
		[]metric.Interface{metric.NewMovingAverageSparseCategoricalAccuracy("train_accuracy", "train_acc", 0.02)},
		[]metric.Interface{metric.NewSparseCategoricalAccuracy("eval_accuracy", "eval_acc")})
	loop := train.NewLoop(trainer)

	// 6. Epoch loop (§3.3 steps 3 and 4).
	var logFile *os.File
	if opt.Resume {
		// A resumed run continues the same log; the epoch numbers in it already tell the two halves apart.
		logFile, err = os.OpenFile(opt.LogPath, os.O_CREATE|os.O_WRONLY|os.O_APPEND, 0o644)
	} else {
		logFile, err = os.Create(opt.LogPath)
	}
	if err != nil {
		return nil, fmt.Errorf("log %s: %w", opt.LogPath, err)
	}
	defer logFile.Close()
	enc := json.NewEncoder(logFile)

	// A resumed run has to continue the epoch numbering, otherwise train.log gets two epoch 1s. The
	// global step that the checkpoint restored tells us where we stopped, measured in steps per epoch.
	// The best-so-far accuracy is not in the checkpoint, so the first epoch after a resume always claims
	// "best" once.
	startEpoch := 0
	if opt.Resume && steps > 0 {
		if gs := optimizer.GetGlobalStep(store); gs > 0 {
			startEpoch = int(gs / int64(steps))
		}
	}

	res := &TrainResult{
		Params: m.Params(), Samples: ds.Count(), Steps: steps, Epochs: opt.Cfg.Training.Epochs,
		StartEpoch: startEpoch,
		LoadSecs:   loadSecs, LRSchedule: opt.Cfg.Training.LRSchedule, Period: period,
		ModelDir: opt.ModelDir, BestDir: bestDir,
		Warnings: append(opt.Cfg.ActivationNotes(), opt.Cfg.LRScheduleNotes()...),
	}

	bestAcc := -1.0
	// Which metric names GoMLX actually offers is resolved once, on the first epoch (mustKey).
	var trainLossKey, trainAccKey, evalAccKey string
	trainStart := time.Now()
	for epoch := startEpoch + 1; epoch <= opt.Cfg.Training.Epochs; epoch++ {
		if err := ctx.Err(); err != nil {
			res.TrainSecs = time.Since(trainStart)
			res.TotalSecs = time.Since(totalStart)
			return res, err
		}
		epochStart := time.Now()
		stepsBefore := int(trainer.GlobalStep())
		trainTensors, err := loop.RunEpochs(gds, 1)
		if err != nil {
			return res, fmt.Errorf("epoch %d: %w", epoch, err)
		}
		trainVals, readErr := values(trainer.TrainMetrics(), trainTensors)
		finalize(trainTensors)
		if readErr != nil {
			return res, fmt.Errorf("epoch %d: train metrics: %w", epoch, readErr)
		}

		evalTensors, err := trainer.Eval(gds)
		if err != nil {
			return res, fmt.Errorf("epoch %d: eval: %w", epoch, err)
		}
		evalVals, readErr := values(trainer.EvalMetrics(), evalTensors)
		finalize(evalTensors)
		if readErr != nil {
			return res, fmt.Errorf("epoch %d: eval metrics: %w", epoch, readErr)
		}

		if trainLossKey == "" {
			if trainLossKey, err = mustKey(trainVals, "train", "moving average loss", "loss"); err != nil {
				return res, err
			}
			if trainAccKey, err = mustKey(trainVals, "train accuracy", "train_accuracy"); err != nil {
				return res, err
			}
			if evalAccKey, err = mustKey(evalVals, "eval accuracy", "eval_accuracy"); err != nil {
				return res, err
			}
			// GoMLX also reports an eval loss ("Mean Loss"); train.log carries the training loss, and
			// --classify recomputes the honest eval numbers from the held-out tree (§3.4).
			if _, err = mustKey(evalVals, "eval", "mean loss", "loss"); err != nil {
				return res, err
			}
		}

		rep := EpochReport{
			Epoch:    epoch,
			Steps:    steps,
			Loss:     value(trainVals, trainLossKey),
			TrainAcc: value(trainVals, trainAccKey),
			EvalAcc:  value(evalVals, evalAccKey),
			Secs:     time.Since(epochStart).Seconds(),
			Step:     trainer.GlobalStep(),
		}

		improved := rep.EvalAcc > bestAcc
		if improved {
			bestAcc, res.BestStep = rep.EvalAcc, rep.Step
			if err := best.Save(); err != nil {
				return res, fmt.Errorf("epoch %d: saving best checkpoint: %w", epoch, err)
			}
		}
		due := epoch%opt.Cfg.Checkpoint.EveryEpochs == 0 || epoch == opt.Cfg.Training.Epochs
		if due {
			if err := latest.Save(); err != nil {
				return res, fmt.Errorf("epoch %d: saving checkpoint: %w", epoch, err)
			}
		}
		rep.Best = improved

		// The step counter tells us how many batches the loop really ran; if that ever differs from the
		// number derived above, --resume's epoch numbering would drift, so say so once.
		if epoch == startEpoch+1 {
			measured := int(rep.Step) - stepsBefore
			if measured <= 0 {
				// The metrics for an epoch with no batches are the accumulators' starting values, which
				// look exactly like a model that has converged to nothing. Better to fail than to log them.
				return res, fmt.Errorf(
					"epoch %d ran %d steps (global step stayed at %d): the training loop produced no batch, "+
						"so any number logged for it would be a starting value rather than a measurement", epoch, measured, rep.Step)
			}
			if measured != steps {
				res.Warnings = append(res.Warnings, fmt.Sprintf(
					"the training loop ran %d steps in the first epoch, expected %d (%d images / batch %d) — "+
						"--resume numbers the epochs by the measured value", measured, steps, ds.Count(),
					opt.Cfg.Training.BatchSize))
				steps = measured
			}
		}

		if err := enc.Encode(rep); err != nil {
			return res, fmt.Errorf("log %s: %w", opt.LogPath, err)
		}
		res.Reports = append(res.Reports, rep)
		res.Final = rep
		if rep.EvalAcc > res.Best.EvalAcc {
			res.Best = rep
		}
		if opt.OnEpoch != nil {
			opt.OnEpoch(rep)
		}
	}
	res.TrainSecs = time.Since(trainStart)
	res.TotalSecs = time.Since(totalStart)

	// 7. Make the model directory self-explanatory (§3.3 step 5).
	if err := writeArtifacts(opt.ModelDir, opt.Cfg, opt.Classes); err != nil {
		return res, err
	}
	latestLine := fmt.Sprintf(
		"best %d %.6f %s\nfinal %d %.6f %s\nparams %d\nepochs %d\nsamples %d\n",
		res.BestStep, bestAcc, filepath.Base(bestDir),
		trainer.GlobalStep(), res.Final.EvalAcc, filepath.Base(opt.ModelDir),
		m.Params(), opt.Cfg.Training.Epochs, ds.Count())
	if err := os.WriteFile(filepath.Join(opt.ModelDir, "checkpoint-latest.txt"), []byte(latestLine), 0o644); err != nil {
		return res, err
	}
	if res.Best.Epoch == 0 {
		res.Best = res.Reports[0]
	}
	res.Best.Best = true
	return res, nil
}

// cosinePeriod resolves the length of one cosine period in steps (§5.4). An explicit
// training.lr_period_steps *is* the period — that is how a resumed run keeps annealing at the rate it
// started with, when the epoch budget no longer describes the run. Left at 0, one period spans the whole
// training budget divided into training.lr_cycles.
func cosinePeriod(cfg *config.Config, stepsPerEpoch int) (int, error) {
	period := cfg.Training.LRPeriodSteps
	if period > 0 {
		return period, nil
	}
	period = stepsPerEpoch * cfg.Training.Epochs
	if cycles := cfg.Training.LRCycles; cycles > 1 {
		period /= cycles
	}
	if period < 1 {
		return 0, fmt.Errorf("training.lr_schedule %q: the cosine period works out to %d step(s), too short — "+
			"lower training.lr_cycles or raise training.lr_period_steps", cfg.Training.LRSchedule, period)
	}
	return period, nil
}

// newOptimizer maps training.optimizer onto a GoMLX optimizer. The learning rate is deliberately not
// passed here: it lives in the store param (§6 gotcha 6).
func newOptimizer(name string) (optimizer.Interface, error) {
	switch name {
	case config.OptimizerAdam:
		return optimizer.Adam().Done(), nil
	case config.OptimizerSGD:
		return optimizer.StochasticGradientDescent().Done(), nil
	default:
		return nil, fmt.Errorf("training.optimizer %q is not implemented (adam or sgd)", name)
	}
}

// firstSkip renders one decode failure for an error message.
func firstSkip(skipped []imagex.Skipped) string {
	for _, s := range skipped {
		rel := s.Item.Meta["rel"]
		if rel == "" {
			rel = s.Item.Path
		}
		return fmt.Sprintf("%s: %v", rel, s.Err)
	}
	return ""
}

// values zips metric names with the tensors the loop or Eval returned: they come back 1-to-1 in
// registration order (§6 gotcha 5).
//
// A metric whose value cannot be read is an error rather than a zero. A zero in the loss column of
// train.log is indistinguishable from a model that has converged to nothing, which is the one thing a
// reader of that file is not supposed to have to guess about — and it has been observed to happen
// intermittently on resumed runs, where the swallowed error turned into three epochs of `loss 0`.
func values(metricList []metric.Interface, out []*tensors.Tensor) (map[string]float64, error) {
	res := make(map[string]float64, len(metricList))
	for i, m := range metricList {
		if i >= len(out) || out[i] == nil {
			continue
		}
		v, err := scalarOf(out[i])
		if err != nil {
			return nil, fmt.Errorf("metric %q: %w", m.Name(), err)
		}
		res[strings.ToLower(m.Name())] = v
	}
	return res, nil
}

// finalize releases the memory behind a batch of metric tensors, the way GoMLX's own training loop does
// (core/tensors' FinalizeAll), so a 60-epoch run does not accumulate 60 × 3 scalar results.
func finalize(ts []*tensors.Tensor) {
	for _, t := range ts {
		if t == nil {
			continue
		}
		if err := t.FinalizeAll(); err != nil {
			// A finalize error is only about bookkeeping of a value nobody holds any more.
			_ = err
		}
	}
}

// mustKey resolves which metric GoMLX actually offered for a slot, once per run, so a rename upstream
// turns into a loud error instead of a column of zeros in train.log.
func mustKey(vals map[string]float64, what string, candidates ...string) (string, error) {
	for _, c := range candidates {
		if _, ok := vals[strings.ToLower(c)]; ok {
			return strings.ToLower(c), nil
		}
	}
	keys := make([]string, 0, len(vals))
	for k := range vals {
		keys = append(keys, k)
	}
	slices.Sort(keys)
	return "", fmt.Errorf("no %s metric: looked for %s among the %s metrics %v — a GoMLX upgrade probably "+
		"renamed them, adjust the metric names in modelx/train.go",
		what, strings.Join(quoteAll(candidates), " or "), what, keys)
}

func quoteAll(in []string) []string {
	out := make([]string, len(in))
	for i, s := range in {
		out[i] = strconv.Quote(s)
	}
	return out
}

// value reads a key that mustKey resolved.
func value(values map[string]float64, key string) float64 { return values[key] }

// scalarOf converts a scalar metric tensor to float64, whatever dtype GoMLX handed back — but only if
// it really handed back a scalar it can read.
func scalarOf(t *tensors.Tensor) (float64, error) {
	raw, err := t.ValueSafe()
	if err != nil {
		return 0, fmt.Errorf("value not readable (%s): %w", t.Shape(), err)
	}
	switch x := raw.(type) {
	case float32:
		return float64(x), nil
	case float64:
		return x, nil
	case int32:
		return float64(x), nil
	case int64:
		return float64(x), nil
	default:
		return 0, fmt.Errorf("value came back as %T, want a float or int scalar", raw)
	}
}

// writeArtifacts copies the config and the label order next to the weights and writes the §5.3 guard
// files. Everything here is deliberately redundant: a model directory must be checkable against the
// config it claims to have been trained with.
func writeArtifacts(modelDir string, cfg *config.Config, classes []string) error {
	if err := os.MkdirAll(modelDir, 0o755); err != nil {
		return err
	}
	if err := os.WriteFile(filepath.Join(modelDir, "classes.txt"), []byte(joinLines(classes)), 0o644); err != nil {
		return err
	}
	if cfg.Source != "" {
		data, err := os.ReadFile(cfg.Source)
		if err != nil {
			return fmt.Errorf("copying %s into %s: %w", cfg.Source, modelDir, err)
		}
		if err := os.WriteFile(filepath.Join(modelDir, "network.yaml"), data, 0o644); err != nil {
			return err
		}
	}
	if _, err := config.WriteFingerprints(modelDir, cfg, classes); err != nil {
		return err
	}
	return os.WriteFile(filepath.Join(modelDir, "preprocess.txt"), []byte(preprocessText(cfg)), 0o644)
}

// preprocessText renders the §4 contract in a form a human can diff between runs.
func preprocessText(cfg *config.Config) string {
	return fmt.Sprintf(`# how images become numbers — the rules --train and --classify must agree on (§4)
# written by --train; --classify re-derives them from config/network.yaml and compares through config.sha256
width:            %d
height:           %d
channels:         %d
input_features:   %d
resample:         %s
normalize:        %s
pad_square:       %t
domain_marker:    %s
label_order:      byte-wise sorted UTF-8, the order recorded in classes.txt
activation:       %s
hidden_layers:    %v
bias:             %t
layer_norm:       %t
dropout:          %s
params:           %d
`,
		cfg.Image.Width, cfg.Image.Height, cfg.Image.Channels, cfg.FeatureCount(),
		cfg.Image.Resample, cfg.Image.Normalize, cfg.Image.PadSquare, cfg.Split.DomainMarker,
		cfg.Architecture.Activation, cfg.Architecture.HiddenLayers, cfg.Architecture.Bias,
		cfg.Architecture.LayerNorm,
		strconv.FormatFloat(cfg.Architecture.Dropout, 'g', -1, 64),
		cfg.ParameterCount())
}

// joinLines ends every line with a newline, including the last, so classes.txt stays wc- and diff-friendly.
func joinLines(lines []string) string {
	out := make([]byte, 0, len(lines)*16)
	for _, l := range lines {
		out = append(out, l...)
		out = append(out, '\n')
	}
	return string(out)
}
