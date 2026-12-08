package modelx

import (
	"context"
	"errors"
	"fmt"
	"math"
	"path/filepath"
	"slices"
	"sort"
	"strings"
	"time"

	"github.com/gomlx/gomlx/core/graph"
	"github.com/gomlx/gomlx/core/tensors"
	"github.com/gomlx/gomlx/ml/model"
	"github.com/gomlx/gomlx/ml/model/checkpoint"

	"mlp-gomlx/config"
)

// InferOptions is what --classify hands to Classify: the config that trained the weights, the label order,
// and where to look.
type InferOptions struct {
	Cfg     *config.Config
	Classes []string

	// ModelDir is output/model. If it holds a best/ subdirectory (what --train writes for the
	// best-by-eval-accuracy checkpoint, §3.3 step 4) that is what gets loaded, because on this dataset the
	// last epoch is measurably worse than the best one.
	ModelDir string

	Limit   int // keep only N images (smoke tests); 0 = everything
	Workers int // decode workers; 0 = inference.workers

	// Progress is called with (done, total) while the images are decoded.
	Progress func(done, total int)
}

// Prediction is one scored image: what the folder said, what the model said, and how sure it was.
type Prediction struct {
	Rel        string    // path relative to the split tree, the only stable image identity (§3.2)
	Class      string    // expected label, from the folder name
	Domain     string    // synthetic crop or real photo (§2)
	Predicted  int       // index into Classes
	Correct    bool      // Predicted == index of Class
	Confidence float32   // softmax probability of Predicted
	Probs      []float32 // softmax over all classes, in Classes order
}

// SkippedImage names an image that could not be read. It never aborts a run (§3.4 step 3): it is logged and
// left out of the denominator.
type SkippedImage struct {
	Rel    string
	Class  string
	Domain string
	Stage  string // "decode" today; --split-data uses the same wording
	Err    error
}

// Tally is a correct/total pair with a rate.
type Tally struct {
	Correct int
	Total   int
}

// Rate is the accuracy, 0 for an empty bucket.
func (t Tally) Rate() float64 {
	if t.Total == 0 {
		return 0
	}
	return float64(t.Correct) / float64(t.Total)
}

// Classification is one --classify run: per-image rows, the aggregates, and the timings.
type Classification struct {
	Classes    []string
	Rows       []Prediction     // sorted by (class, rel) so the log is diffable between runs
	Skipped    []SkippedImage   // undecodable images, excluded from Total
	ModelDir   string           // the directory the checkpoint came from
	Checkpoint string           // base name of the checkpoint file that was loaded
	Confusion  [][]int          // [expected][predicted]
	ByClass    map[string]Tally // expected label → tally
	ByDomain   map[string]Tally // "synthetic" / "photo" → tally
	Total      int              // rows scored — the success-rate denominator
	Correct    int
	Limit      int // 0 when every image was used
	DecodeSecs time.Duration
	InferSecs  time.Duration
	TotalSecs  time.Duration
}

// Rate is the headline success rate over the images that could be decoded.
func (c *Classification) Rate() float64 {
	if c.Total == 0 {
		return 0
	}
	return float64(c.Correct) / float64(c.Total)
}

// WorstConfusions lists the (expected → predicted) pairs the model mixed up most often, for the summary's
// "worst 10 confusions" line (§3.4 step 5).
func (c *Classification) WorstConfusions(n int) []string {
	type pair struct {
		from, to string
		count    int
	}
	var pairs []pair
	for e, row := range c.Confusion {
		for p, count := range row {
			if count == 0 || e == p {
				continue
			}
			pairs = append(pairs, pair{c.Classes[e], c.Classes[p], count})
		}
	}
	sort.SliceStable(pairs, func(i, j int) bool {
		if pairs[i].count != pairs[j].count {
			return pairs[i].count > pairs[j].count
		}
		if pairs[i].from != pairs[j].from {
			return pairs[i].from < pairs[j].from
		}
		return pairs[i].to < pairs[j].to
	})
	out := make([]string, 0, n)
	for i, p := range pairs {
		if i == n {
			break
		}
		out = append(out, fmt.Sprintf("(%s → %s) %d×", p.from, p.to, p.count))
	}
	return out
}

// Classify rebuilds the graph from the config, loads the checkpoint, and scores the
// to-be-classified-data tree (§3.4). The config guard runs in the CLI, not here: a mismatch is a decision
// for the user (--force), not a fact about the weights.
func Classify(ctx context.Context, opt InferOptions) (*Classification, error) {
	if opt.Cfg == nil {
		return nil, errors.New("modelx.Classify: config is nil")
	}
	if len(opt.Classes) == 0 {
		return nil, errors.New("modelx.Classify: no classes given")
	}
	m, err := New(opt.Cfg, opt.Classes)
	if err != nil {
		return nil, err
	}
	if opt.ModelDir == "" {
		opt.ModelDir = opt.Cfg.ModelDir()
	}
	workers := opt.Workers
	if workers < 1 {
		workers = opt.Cfg.Inference.Workers
	}
	totalStart := time.Now()

	// 1. A fresh store gets the weights; nothing else. The checkpoint carries the optimizer state, which an
	// inference Exec ignores, and it re-creates the variables the graph asks for (§7).
	store := model.NewStore()
	dir, name, err := loadBestCheckpoint(store, opt.ModelDir)
	if err != nil {
		return nil, err
	}

	// 2. The inference graph is built by the same Model.Fn the trainer used, so the activation and the layer
	// widths come from the YAML and cannot drift (§5.1). Nobody marks this graph as training, so dropout and
	// layer norm stay in their inference behaviour (model.Store.IsTraining defaults to false).
	backend, err := Backend()
	if err != nil {
		return nil, err
	}
	exec, err := model.NewExec1(backend, store,
		func(scope *model.Scope, inputs []*graph.Node) *graph.Node { return m.Fn(scope, nil, inputs)[0] })
	if err != nil {
		return nil, fmt.Errorf("building the inference graph from %s: %w", opt.Cfg.Source, err)
	}
	defer exec.Finalize()

	// 3. Decode the held-out tree. A file no decoder can read is collected, not fatal (§3.4 step 3).
	loadOpt := LoadOptionsFrom(opt.Cfg, opt.Cfg.ClassifiedDataDir(), opt.Classes)
	loadOpt.Workers = workers
	loadOpt.Limit = opt.Limit
	loadOpt.Progress = opt.Progress
	ds, err := Load(ctx, loadOpt)
	if err != nil {
		return nil, err
	}

	res := &Classification{
		Classes:    append([]string(nil), opt.Classes...),
		ModelDir:   dir,
		Checkpoint: name,
		Limit:      opt.Limit,
		DecodeSecs: ds.DecodeSecs,
		Confusion:  squareMatrix(len(opt.Classes)),
		ByClass:    make(map[string]Tally, len(opt.Classes)),
		ByDomain:   make(map[string]Tally, 2),
	}
	// Load keeps the class and domain of every item it queued, so a skipped image can still be reported
	// with the provenance the log format asks for (§3.4 step 3).
	for _, s := range ds.Skipped {
		res.Skipped = append(res.Skipped, SkippedImage{
			Rel:    s.Item.Meta["rel"],
			Class:  s.Item.Meta["class"],
			Domain: s.Item.Meta["domain"],
			Stage:  "decode",
			Err:    s.Err,
		})
	}

	// 4. Score batch by batch.
	batch := opt.Cfg.Inference.BatchSize
	if batch < 1 {
		batch = 128
	}
	inferStart := time.Now()
	for start := 0; start < ds.Count(); start += batch {
		if err := ctx.Err(); err != nil {
			return res, err
		}
		end := min(start+batch, ds.Count())
		probs, err := infer(exec, ds.Inputs[start:end])
		if err != nil {
			return res, fmt.Errorf("batch %d-%d of %s: %w", start, end, ds.Dir, err)
		}
		for i := start; i < end; i++ {
			row := probs[i-start]
			best := 0
			for c := range row {
				if row[c] > row[best] {
					best = c
				}
			}
			want := int(ds.Labels[i][0])
			res.Rows = append(res.Rows, Prediction{
				Rel:        ds.Rel[i],
				Class:      ds.Class[i],
				Domain:     ds.Domain[i],
				Predicted:  best,
				Correct:    best == want,
				Confidence: row[best],
				Probs:      row,
			})
			res.Total++
			if best == want {
				res.Correct++
			}
			res.Confusion[want][best]++
			res.ByClass[ds.Class[i]] = Tally{
				Correct: res.ByClass[ds.Class[i]].Correct + boolToInt(best == want),
				Total:   res.ByClass[ds.Class[i]].Total + 1,
			}
			res.ByDomain[ds.Domain[i]] = Tally{
				Correct: res.ByDomain[ds.Domain[i]].Correct + boolToInt(best == want),
				Total:   res.ByDomain[ds.Domain[i]].Total + 1,
			}
		}
	}
	res.InferSecs = time.Since(inferStart)
	res.TotalSecs = time.Since(totalStart)

	// 5. Stable order, so classify.log is byte-identical across runs of the same weights and data (§3.4).
	slices.SortFunc(res.Rows, func(a, b Prediction) int {
		if a.Class != b.Class {
			return compareStrings(a.Class, b.Class)
		}
		return compareStrings(a.Rel, b.Rel)
	})
	slices.SortFunc(res.Skipped, func(a, b SkippedImage) int {
		if a.Class != b.Class {
			return compareStrings(a.Class, b.Class)
		}
		return compareStrings(a.Rel, b.Rel)
	})
	return res, nil
}

// loadBestCheckpoint loads the best-by-eval checkpoint when --train wrote one, otherwise the newest
// checkpoint of the model directory, and reports which directory and file were used.
//
// The order matters: output/model/ holds the *resume history*, whose newest entry is the last epoch, and on
// this dataset the last epoch measured 0.6888 while the best epoch measured 0.9203 (§12 item 15).
func loadBestCheckpoint(store *model.Store, modelDir string) (dir, name string, err error) {
	candidate := []string{filepath.Join(modelDir, "best"), modelDir}
	for _, d := range candidate {
		h, err := checkpoint.Build(store).Dir(d).Done()
		if err != nil {
			return "", "", fmt.Errorf("reading the checkpoint directory %s: %w", d, err)
		}
		list, err := h.ListCheckpoints()
		if err != nil {
			return "", "", fmt.Errorf("%s: %w", d, err)
		}
		if len(list) == 0 {
			continue
		}
		return d, list[len(list)-1] + ".json", nil
	}
	return "", "", fmt.Errorf("no checkpoint in %s or %s — run ./mlp --train first, or point --model-dir "+
		"at the directory that holds one", modelDir, filepath.Join(modelDir, "best"))
}

// infer runs one batch through the Exec and returns softmax probabilities, one row per image.
func infer(exec *model.ExecOneOutput, inputs [][]float32) ([][]float32, error) {
	in, err := tensors.FromAnyValue(inputs)
	if err != nil {
		return nil, fmt.Errorf("packing %d images into a tensor: %w", len(inputs), err)
	}
	out, err := exec.Call(in)
	if err != nil {
		return nil, err
	}
	defer func() { _ = out.FinalizeAll() }()
	if err := out.ToLocal(); err != nil {
		return nil, fmt.Errorf("moving the logits to the host: %w", err)
	}
	raw, err := out.ValueSafe()
	if err != nil {
		return nil, err
	}
	var logits [][]float32
	switch v := raw.(type) {
	case [][]float32:
		logits = v
	case [][]float64:
		logits = make([][]float32, len(v))
		for i, row := range v {
			logits[i] = make([]float32, len(row))
			for c, x := range row {
				logits[i][c] = float32(x)
			}
		}
	default:
		return nil, fmt.Errorf("the model returned %T, expected [][]float32 logits", raw)
	}
	// Copy: ValueSafe hands back the tensor's own memory, which FinalizeAll releases.
	probs := make([][]float32, len(logits))
	for i, row := range logits {
		probs[i] = softmax(row)
	}
	return probs, nil
}

// softmax turns logits into probabilities without letting large logits overflow.
func softmax(logits []float32) []float32 {
	max := logits[0]
	for _, v := range logits {
		if v > max {
			max = v
		}
	}
	out := make([]float32, len(logits))
	var sum float64
	for i, v := range logits {
		e := math.Exp(float64(v) - float64(max))
		out[i] = float32(e)
		sum += e
	}
	if sum == 0 {
		// Every logit was -Inf (an undecodable-but-decoded all-zero image cannot do this; a NaN can).
		for i := range out {
			out[i] = 1 / float32(len(out))
		}
		return out
	}
	for i := range out {
		out[i] = float32(float64(out[i]) / sum)
	}
	return out
}

// squareMatrix allocates the n×n confusion matrix, rows first so each row is contiguous.
func squareMatrix(n int) [][]int {
	m := make([][]int, n)
	for i := range m {
		m[i] = make([]int, n)
	}
	return m
}

func boolToInt(b bool) int {
	if b {
		return 1
	}
	return 0
}

// compareStrings orders strings the way classes.txt does: byte-wise UTF-8 (§2).
func compareStrings(a, b string) int { return strings.Compare(a, b) }
