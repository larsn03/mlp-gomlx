package modelx

import (
	"strings"
	"testing"

	"mlp-gomlx/config"
	"mlp-gomlx/imagex"
)

func TestCosinePeriod(t *testing.T) {
	constant := config.Default()
	if constant.Training.LRSchedule != config.ScheduleConstant {
		t.Fatalf("the shipped default must be constant, got %q", constant.Training.LRSchedule)
	}

	cosine := config.Default()
	cosine.Training.LRSchedule = config.ScheduleCosine
	// The numbers of the real dataset: 21 846 images / batch 64 = 342 steps, 60 epochs.
	if got, err := cosinePeriod(cosine, 342); err != nil || got != 342*60 {
		t.Errorf("cosine period = %d, %v, want %d", got, err, 342*60)
	}

	cycled := config.Default()
	cycled.Training.LRSchedule = config.ScheduleCosine
	cycled.Training.LRCycles = 3
	if got, err := cosinePeriod(cycled, 342); err != nil || got != 342*60/3 {
		t.Errorf("cosine period with 3 cycles = %d, %v, want %d", got, err, 342*60/3)
	}

	// An explicit training.lr_period_steps wins, which is what keeps a resumed run on schedule (§5.4).
	explicit := config.Default()
	explicit.Training.LRSchedule = config.ScheduleCosineWarmup
	explicit.Training.LRCycles = 3
	explicit.Training.LRPeriodSteps = 900
	if got, err := cosinePeriod(explicit, 342); err != nil || got != 900 {
		t.Errorf("explicit lr_period_steps = %d, %v, want 900", got, err)
	}

	// A budget too small to anneal is an error, not a schedule that never moves.
	tiny := config.Default()
	tiny.Training.LRSchedule = config.ScheduleCosine
	tiny.Training.Epochs = 1
	tiny.Training.LRCycles = 5
	if got, err := cosinePeriod(tiny, 1); err == nil {
		t.Errorf("period %d with five cycles in one step: want an error", got)
	} else if !strings.Contains(err.Error(), "lr_cycles") {
		t.Errorf("error should name the knob to turn, got %v", err)
	}
}

// TestPreprocessText pins the human-readable twin of the config guard: everything --classify has to redo
// identically has to appear in it (§4).
func TestPreprocessText(t *testing.T) {
	cfg := config.Default()
	txt := preprocessText(cfg)
	for _, want := range []string{
		"width:            30",
		"height:           30",
		"channels:         3",
		"input_features:   2700",
		"resample:         approx_bilinear",
		"normalize:        zeroToOne",
		"activation:       relu",
		"hidden_layers:    [256 128]",
		"params:           725126",
		"domain_marker:    3500",
	} {
		if !strings.Contains(txt, want) {
			t.Errorf("preprocess.txt lacks %q:\n%s", want, txt)
		}
	}
}

// TestLoadOptionsFromImageSection checks that training and classification cannot drift apart: the load
// options come from the config, never from a caller's idea of preprocessing (§4).
func TestLoadOptionsFromImageSection(t *testing.T) {
	cfg := config.Default()
	lo := LoadOptionsFrom(cfg, "somewhere", []string{"a", "b"})
	if lo.Image.Width != cfg.Image.Width || lo.Image.Normalize != cfg.Image.Normalize {
		t.Errorf("LoadOptions image = %+v, want the config's %+v", lo.Image, cfg.Image)
	}
	if lo.Workers != cfg.Inference.Workers {
		t.Errorf("Workers = %d, want inference.workers %d", lo.Workers, cfg.Inference.Workers)
	}
	if lo.Image.Features() != cfg.FeatureCount() {
		t.Errorf("features = %d, want %d", lo.Image.Features(), cfg.FeatureCount())
	}
}

// TestSkippedProvenance checks the field names that the error messages and the --classify logs print.
func TestSkippedProvenance(t *testing.T) {
	d := &Dataset{Skipped: []imagex.Skipped{{
		Item: imagex.Item{Path: "/tmp/x/output/training-data/Stop/0/a.bmp", Meta: map[string]string{
			"rel":    "Stop/0/a.bmp",
			"class":  "Stop",
			"domain": "synthetic",
		}},
		Err: errBoom,
	}}}
	if got := firstSkip(d.Skipped); !strings.Contains(got, "Stop/0/a.bmp") {
		t.Errorf("firstSkip = %q, want the relative path", got)
	}
}

var errBoom = &staticError{"truncated input (decoded 12 of 4 800 bytes)"}

type staticError struct{ msg string }

func (e *staticError) Error() string { return e.msg }

// TestBackendWorks proves the pure-Go backend is reachable without CGO, which is the whole point of §6.
func TestBackendWorks(t *testing.T) {
	b, err := Backend()
	if err != nil {
		t.Fatalf("Backend: %v", err)
	}
	if b.Name() == "" {
		t.Error("backend has no name")
	}
}
