package modelx

import (
	"context"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"sync"
	"time"

	"mlp-gomlx/config"
	"mlp-gomlx/imagex"
	"mlp-gomlx/split"
)

// Dataset is one split tree decoded into the two tensors GoMLX wants (§3.3 step 2):
// Inputs [N, features] float32 and Labels [N, 1] int64, plus the provenance of every row.
type Dataset struct {
	Dir     string
	Classes []string

	Inputs [][]float32
	Labels [][]int64

	// Rel / Class / Domain are per row and keep each image's identity, so a training row can be traced
	// back to the file that produced it. Basenames repeat across classes, hence the relative path.
	Rel    []string
	Class  []string
	Domain []string

	// Skipped are images the decoder rejected. --train turns them into an error (§3.2 already decoded the
	// whole tree, so a failure here means the data changed after --split-data); --classify logs and moves on.
	Skipped []imagex.Skipped

	DecodeSecs time.Duration
}

// Count is the number of rows.
func (d *Dataset) Count() int { return len(d.Rel) }

// LoadOptions mirrors the config knobs that decide how images become numbers.
type LoadOptions struct {
	Dir     string // a split tree: <dir>/<class>/…
	Classes []string
	Marker  string // "" → split.DefaultMarker
	Image   imagex.Options
	Workers int

	// Limit keeps only N images. --classify --limit uses it for smoke tests (§3.4); the sample is taken
	// with a stride so that it still covers every class instead of the alphabetically-first ones.
	Limit int

	// Progress is called with (done, total) while decoding; nil to stay quiet.
	Progress func(done, total int)
}

// Load walks the tree, decodes every image it finds, and returns tensors plus provenance in (class, rel)
// order — the order the decode workers finish in does not affect the result.
func Load(ctx context.Context, opt LoadOptions) (*Dataset, error) {
	if opt.Dir == "" {
		return nil, errors.New("modelx.Load: Dir is empty")
	}
	if len(opt.Classes) == 0 {
		return nil, errors.New("modelx.Load: no classes given")
	}
	if err := opt.Image.Validate(); err != nil {
		return nil, err
	}
	if opt.Workers < 1 {
		opt.Workers = 1
	}
	label := make(map[string]int, len(opt.Classes))
	for i, c := range opt.Classes {
		label[c] = i
	}

	root, err := filepath.Abs(opt.Dir)
	if err != nil {
		return nil, err
	}
	info, err := os.Stat(root)
	if err != nil {
		return nil, err
	}
	if !info.IsDir() {
		return nil, fmt.Errorf("%s is not a directory (run ./mlp --split-data first)", root)
	}

	samples, _, _, _, err := split.Discover(split.Discovery{Root: root, Marker: opt.Marker})
	if err != nil {
		return nil, err
	}
	samples = applyLimit(samples, opt.Limit)
	if len(samples) == 0 {
		return nil, fmt.Errorf("no images found under %s (run ./mlp --split-data first)", root)
	}

	items := make([]imagex.Item, len(samples))
	rowOf := make(map[string]int, len(samples))
	for i, s := range samples {
		items[i] = imagex.Item{
			Path: s.Path(root),
			Meta: map[string]string{"rel": s.Rel, "class": s.Class, "domain": s.Domain},
		}
		rowOf[s.Rel] = i
	}

	ds := &Dataset{Dir: root, Classes: append([]string(nil), opt.Classes...)}
	inputs := make([][]float32, len(samples))
	labels := make([][]int64, len(samples))
	rel := make([]string, len(samples))
	class := make([]string, len(samples))
	domain := make([]string, len(samples))
	var (
		done    int
		abort   error
		skipped []imagex.Skipped
	)
	var skipMu sync.Mutex // imagex.OnSkip runs on several goroutines (§3.4).

	start := time.Now()
	err = imagex.Stream(ctx, items, imagex.StreamOptions{
		Options:   opt.Image,
		BatchSize: 64, // 64 × 2 700 floats ≈ 700 kB per in-flight batch; the queue holds Workers+1 of them.
		Workers:   opt.Workers,
		OnSkip: func(s imagex.Skipped) {
			skipMu.Lock()
			skipped = append(skipped, s)
			skipMu.Unlock()
		},
	}, func(b *imagex.Batch) bool {
		for i, vec := range b.X {
			it := b.Items[i]
			row, found := rowOf[it.Meta["rel"]]
			if !found {
				abort = fmt.Errorf("decoder returned a sample that was not requested: %s", it.Meta["rel"])
				return false
			}
			lab, found := label[samples[row].Class]
			if !found {
				abort = fmt.Errorf("%s sits under class %q, which is not in classes.txt",
					samples[row].Rel, samples[row].Class)
				return false
			}
			inputs[row] = vec
			labels[row] = []int64{int64(lab)}
			rel[row] = samples[row].Rel
			class[row] = samples[row].Class
			domain[row] = samples[row].Domain
		}
		done += len(b.X)
		if opt.Progress != nil {
			opt.Progress(done, len(samples))
		}
		return true
	})
	if err == nil {
		err = abort
	}
	if err != nil {
		return nil, err
	}
	ds.Skipped = skipped
	ds.DecodeSecs = time.Since(start)

	// A row that stayed nil is an image the decoder refused; drop it rather than train on zeros, and keep
	// the (class, rel) order the arrays were filled in.
	if len(ds.Skipped) > 0 {
		keep := make([]int, 0, len(rel))
		for i := range rel {
			if inputs[i] != nil {
				keep = append(keep, i)
			}
		}
		ds.Inputs, ds.Labels = pick(inputs, keep), pick(labels, keep)
		ds.Rel, ds.Class, ds.Domain = pick(rel, keep), pick(class, keep), pick(domain, keep)
	} else {
		ds.Inputs, ds.Labels, ds.Rel, ds.Class, ds.Domain = inputs, labels, rel, class, domain
	}
	if ds.Count() == 0 {
		return nil, fmt.Errorf("none of the %d images under %s could be decoded", len(samples), root)
	}
	return ds, nil
}

// applyLimit keeps at most n samples, spread over the tree by a stride. Samples arrive sorted by
// (class, rel), so plain truncation would return only the first classes; a stride keeps the mix.
func applyLimit(samples []split.Sample, n int) []split.Sample {
	if n <= 0 || n >= len(samples) {
		return samples
	}
	stride := (len(samples) + n - 1) / n
	out := make([]split.Sample, 0, n)
	for i := 0; i < len(samples) && len(out) < n; i += stride {
		out = append(out, samples[i])
	}
	return out
}

func pick[T any](s []T, keep []int) []T {
	out := make([]T, 0, len(keep))
	for _, i := range keep {
		out = append(out, s[i])
	}
	return out
}

// LoadOptionsFrom builds the preprocessing options and the worker count from the YAML (§4).
func LoadOptionsFrom(cfg *config.Config, dir string, classes []string) LoadOptions {
	return LoadOptions{
		Dir:     dir,
		Classes: classes,
		Marker:  cfg.Split.DomainMarker,
		Image:   imagex.OptionsFrom(cfg.Image),
		Workers: cfg.Inference.Workers,
	}
}
