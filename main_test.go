package main

import (
	"bytes"
	"encoding/csv"
	"encoding/json"
	"errors"
	"fmt"
	"image"
	"image/color"
	"image/png"
	"io"
	"io/fs"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"testing"

	"mlp-gomlx/split"
)

// captureStd swaps stdout/stderr for the duration of fn so the CLI's own output can be asserted.
func captureStd(t *testing.T, fn func() int) (int, string, string) {
	t.Helper()
	oldOut, oldErr := os.Stdout, os.Stderr
	rOut, wOut, err := os.Pipe()
	if err != nil {
		t.Fatal(err)
	}
	rErr, wErr, err := os.Pipe()
	if err != nil {
		t.Fatal(err)
	}
	os.Stdout, os.Stderr = wOut, wErr

	var stdout, stderr bytes.Buffer
	var wg sync.WaitGroup
	wg.Add(2)
	go func() { defer wg.Done(); io.Copy(&stdout, rOut) }()
	go func() { defer wg.Done(); io.Copy(&stderr, rErr) }()

	code := fn()

	wOut.Close()
	wErr.Close()
	wg.Wait()
	os.Stdout, os.Stderr = oldOut, oldErr
	return code, stdout.String(), stderr.String()
}

func TestUsageAndVersion(t *testing.T) {
	if code, stdout, _ := captureStd(t, func() int { return run([]string{"--help"}) }); code != exitOK ||
		!strings.Contains(stdout, "--split-data") || !strings.Contains(stdout, "config/network.yaml") {
		t.Errorf("--help = exit %d, must print the three commands and the config path", code)
	}
	if code, stdout, _ := captureStd(t, func() int { return run([]string{"--version"}) }); code != exitOK ||
		!strings.Contains(stdout, "mlp ") || !strings.Contains(stdout, "GoMLX") {
		t.Errorf("--version = exit %d %q, must name the build and the GoMLX version", code, stdout)
	}
	if code, _, stderr := captureStd(t, func() int { return run(nil) }); code != exitBadUsage ||
		!strings.Contains(stderr, "mlp — GoMLX") {
		t.Errorf("no arguments = exit %d, want the usage text on stderr", code)
	}
	if code, _, stderr := captureStd(t, func() int { return run([]string{"--frobnicate"}) }); code != exitBadUsage ||
		!strings.Contains(stderr, "unknown command") {
		t.Errorf("unknown command = exit %d %q", code, stderr)
	}
	// The README uses the dashed form; the bare form must work too.
	for in, want := range map[string]string{
		"--split-data": "split", "split-data": "split", "split": "split",
		"--train": "train", "train": "train",
		"--classify": "classify", "classify": "classify",
		"--help": "help", "-h": "help", "--version": "version", "-v": "version",
	} {
		if got := normalizeCommand(in); got != want {
			t.Errorf("normalizeCommand(%q) = %q, want %q", in, got, want)
		}
	}
	if got := normalizeCommand("--config"); got != "" {
		t.Errorf("normalizeCommand(--config) = %q, want \"\" (unknown)", got)
	}
}

// TestStretchCommandsAreRefused pins the other half of the honesty rule: the commands that are still on the
// wish list (milestone M7 in SPEC.md §10) must be refused as unknown commands, exit 2. A flag that is
// accepted and then does nothing is worse than one that does not exist, because the user sees no output at
// all and assumes there was nothing to do.
func TestStretchCommandsAreRefused(t *testing.T) {
	dir := t.TempDir()
	t.Chdir(dir)
	for _, name := range []string{"--export-json", "--import-json", "--cache", "--train-from-cache"} {
		code, _, stderr := captureStd(t, func() int { return run([]string{name}) })
		if code != exitBadUsage || !strings.Contains(stderr, "unknown command") {
			t.Errorf("%s = exit %d, want exit %d and \"unknown command\":\n%s", name, code, exitBadUsage, stderr)
		}
	}
}

func TestBadFlagsAreExit2(t *testing.T) {
	for _, tc := range []struct {
		name string
		args []string
		want string
	}{
		{"unknown flag", []string{"--split-data", "--wat"}, "flag provided but not defined"},
		{"extra argument", []string{"--split-data", "junk"}, "unexpected argument"},
		{"extra argument for train", []string{"--train", "--config", "config/network.yaml", "junk"}, "unexpected argument"},
		{"bad limit", []string{"--classify", "--limit", "many"}, "invalid value"},
		{"missing config", []string{"--split-data", "--config", "does-not-exist.yaml"}, "cannot read config"},
		{"invalid config", []string{"--split-data", "--config", "testdata/bad-config.yaml"}, "architecture.activation"},
	} {
		code, _, stderr := captureStd(t, func() int { return run(tc.args) })
		if code != exitBadUsage {
			t.Errorf("%s: exit = %d, want %d (%s)", tc.name, code, exitBadUsage, stderr)
		}
		if !strings.Contains(stderr, tc.want) {
			t.Errorf("%s: stderr = %q, want it to mention %q", tc.name, stderr, tc.want)
		}
	}
}

// cfgYAML is the two-class config for the fixture tree below. Relative paths keep the test hermetic.
const cfgYAML = `schema_version: 1
architecture:
  hidden_layers: [8]
  output_neurons: 2
  activation: relu
image:
  width: 6
  height: 6
  channels: 3
training:
  epochs: 2
paths:
  images: assets/images
  output: output
  training_data: output/training-data
  to_be_classified_data: output/to-be-classified-data
  model: output/model
`

func writePNG(t *testing.T, p string) {
	t.Helper()
	if err := os.MkdirAll(filepath.Dir(p), 0o755); err != nil {
		t.Fatal(err)
	}
	f, err := os.Create(p)
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()
	img := image.NewRGBA(image.Rect(0, 0, 8, 8))
	img.Set(0, 0, color.RGBA{200, 10, 10, 255})
	if err := png.Encode(f, img); err != nil {
		t.Fatal(err)
	}
}

// TestSplitDataEndToEnd drives the shipped code path the user types — run() with real flags — over a
// fixture tree, and checks the M3 acceptance criteria of SPEC.md §11.
func TestSplitDataEndToEnd(t *testing.T) {
	dir := t.TempDir()
	t.Chdir(dir)

	root := filepath.Join(dir, "assets", "images")
	for _, class := range []string{"Stop", "Vorfahrt gewähren"} {
		for i := 0; i < 10; i++ {
			writePNG(t, filepath.Join(root, class, "0", "X"+string(rune('0'+i))+".png"))
		}
	}
	if err := os.WriteFile("network.yaml", []byte(cfgYAML), 0o644); err != nil {
		t.Fatal(err)
	}

	// --dry-run: reports the plan, writes nothing.
	code, stdout, stderr := captureStd(t, func() int {
		return run([]string{"--split-data", "--config", "network.yaml", "--dry-run"})
	})
	if code != exitOK {
		t.Fatalf("--dry-run exit = %d: %s", code, stderr)
	}
	for _, want := range []string{"20 images", "12 (60.0%)", "8 (40.0%)", "Vorfahrt gewähren", "activation=relu"} {
		if !strings.Contains(stdout, want) {
			t.Errorf("--dry-run output is missing %q:\n%s", want, stdout)
		}
	}
	if _, err := os.Stat("output"); !os.IsNotExist(err) {
		t.Error("--dry-run wrote something")
	}

	// The real run.
	code, stdout, stderr = captureStd(t, func() int { return run([]string{"--split-data", "--config", "network.yaml"}) })
	if code != exitOK {
		t.Fatalf("--split-data exit = %d: %s", code, stderr)
	}
	for _, name := range []string{"classes.txt", "split-manifest.csv", "split-report.txt", "decode-report.txt", "undecodable.csv"} {
		if _, err := os.Stat(filepath.Join("output", name)); err != nil {
			t.Errorf("output/%s: %v", name, err)
		}
	}
	if !strings.Contains(stdout, "wrote:") {
		t.Errorf("stdout does not list what was written:\n%s", stdout)
	}
	if got := readFile(t, filepath.Join("output", "classes.txt")); got != "Stop\nVorfahrt gewähren\n" {
		t.Errorf("classes.txt = %q", got)
	}
	// The relative path is mirrored on whichever side the manifest names.
	manifest := readFile(t, filepath.Join("output", "split-manifest.csv"))
	if n := strings.Count(manifest, "\n"); n != 21 {
		t.Errorf("manifest has %d lines, want 21 (header + 20)", n)
	}
	trainHas, testHas := strings.Contains(manifest, "Stop/0/X0.png,Stop,synthetic,train"),
		strings.Contains(manifest, "Stop/0/X0.png,Stop,synthetic,test")
	for _, side := range []string{"output/training-data", "output/to-be-classified-data"} {
		_, err := os.Stat(filepath.Join(side, "Stop", "0", "X0.png"))
		switch side {
		case "output/training-data":
			if (err == nil) != trainHas {
				t.Errorf("X0.png on disk in %s but manifest says train=%v", side, trainHas)
			}
		default:
			if (err == nil) != testHas {
				t.Errorf("X0.png on disk in %s but manifest says test=%v", side, testHas)
			}
		}
	}

	// A second run without --force refuses with exit 1 and names the way out.
	code, _, stderr = captureStd(t, func() int { return run([]string{"--split-data", "--config", "network.yaml"}) })
	if code != exitFailed || !strings.Contains(stderr, "--force") {
		t.Errorf("re-run = exit %d, stderr %q, want exit %d and a --force hint", code, stderr, exitFailed)
	}

	// With --force it rebuilds, and the manifest is byte-identical: §10's reproducibility promise.
	before := manifest
	code, _, stderr = captureStd(t, func() int {
		return run([]string{"--split-data", "--config", "network.yaml", "--force"})
	})
	if code != exitOK {
		t.Fatalf("--force exit = %d: %s", code, stderr)
	}
	if after := readFile(t, filepath.Join("output", "split-manifest.csv")); after != before {
		t.Errorf("re-running the same config picked different files:\n%s\n---\n%s", before, after)
	}

	// A class folder with nothing decodable in it is the one hard failure (§3.2).
	writeJunk(t, filepath.Join(root, "Vorfahrtsstraße", "0", "junk.png"))
	if err := os.WriteFile("three.yaml", []byte(strings.Replace(cfgYAML, "output_neurons: 2", "output_neurons: 3", 1)), 0o644); err != nil {
		t.Fatal(err)
	}
	code, _, stderr = captureStd(t, func() int {
		return run([]string{"--split-data", "--config", "three.yaml", "--force"})
	})
	if code != exitFailed || !strings.Contains(stderr, "the split would not work") {
		t.Errorf("class with no decodable image = exit %d, stderr %q", code, stderr)
	}

	// split.strategy is validated: domain-holdout is M7, and saying so beats doing something else.
	if err := os.WriteFile("holdout.yaml", []byte(cfgYAML+"split:\n  strategy: domain-holdout\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	code, _, stderr = captureStd(t, func() int {
		return run([]string{"--split-data", "--config", "holdout.yaml", "--force", "--dry-run"})
	})
	if code != exitFailed || !strings.Contains(stderr, "domain-holdout") {
		t.Errorf("domain-holdout = exit %d, stderr %q, want an honest not-implemented message", code, stderr)
	}

	// The domain marker defaults to the folder that holds the real photographs (§2).
	if split.DefaultMarker != "3500" {
		t.Errorf("DefaultMarker = %q", split.DefaultMarker)
	}
}

func writeJunk(t *testing.T, p string) {
	t.Helper()
	if err := os.MkdirAll(filepath.Dir(p), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(p, []byte("not an image"), 0o644); err != nil {
		t.Fatal(err)
	}
}

func readFile(t *testing.T, p string) string {
	t.Helper()
	data, err := os.ReadFile(p)
	if err != nil {
		t.Fatal(err)
	}
	return string(data)
}

// --- --train (milestone M4) -----------------------------------------------------------------------------

// trainCfgYAML is the three-class config for the --train test. Tiny images and 12 epochs keep the whole
// run well under a second on the pure-Go backend.
const trainCfgYAML = `schema_version: 1
architecture:
  hidden_layers: [8]
  output_neurons: 3
  activation: relu
image:
  width: 6
  height: 6
  channels: 3
training:
  epochs: 12
  batch_size: 4
  learning_rate: 0.05
  seed: 7
checkpoint:
  every_epochs: 4
paths:
  images: assets/images
  output: output
  training_data: output/training-data
  to_be_classified_data: output/to-be-classified-data
  model: output/model
`

// writeTrainFixture lays out the three-class tree the --train tests use: ten synthetic images plus two
// under the domain marker per class, mirroring the layout of the real dataset (§1).
func writeTrainFixture(t *testing.T, root string) {
	t.Helper()
	for band, class := range []string{"alpha", "bravo", "charlie"} {
		for i := 0; i < 10; i++ {
			writePNGPattern(t, filepath.Join(root, class, fmt.Sprintf("%02d.png", i)), band, i%3)
		}
		for i := 0; i < 2; i++ {
			writePNGPattern(t, filepath.Join(root, class, "3500", fmt.Sprintf("%02d.jpg", i)), band, i*2)
		}
	}
}

// writeCfg drops a config into the temp dir and returns its path.
func writeCfg(t *testing.T, dir, body string) string {
	t.Helper()
	p := filepath.Join(dir, "network.yaml")
	if err := os.WriteFile(p, []byte(body), 0o644); err != nil {
		t.Fatal(err)
	}
	return p
}

// writePNGPattern writes a white image with a black vertical band whose position encodes the class, so a
// 6x6 downscale still separates the classes and a tiny MLP has something to learn.
func writePNGPattern(t *testing.T, p string, band, shift int) {
	t.Helper()
	if err := os.MkdirAll(filepath.Dir(p), 0o755); err != nil {
		t.Fatal(err)
	}
	f, err := os.Create(p)
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()
	img := image.NewNRGBA(image.Rect(0, 0, 24, 24))
	for y := range img.Bounds().Dy() {
		for x := range img.Bounds().Dx() {
			img.Set(x, y, color.RGBA{255, 255, 255, 255})
		}
	}
	left := band * 8
	for y := range img.Bounds().Dy() {
		for x := left + shift; x < left+8+shift; x++ {
			img.Set(x, y, color.RGBA{0, 0, 0, 255})
		}
	}
	if err := png.Encode(f, img); err != nil {
		t.Fatal(err)
	}
}

// TestTrainEndToEnd drives the shipped --split-data and --train over a fixture tree and checks the M4
// acceptance criteria of SPEC.md §11: train.log per epoch, checkpoints, and a self-explanatory model dir.
func TestTrainEndToEnd(t *testing.T) {
	dir := t.TempDir()
	t.Chdir(dir)

	root := filepath.Join(dir, "assets", "images")
	writeTrainFixture(t, root)
	cfgPath := writeCfg(t, dir, trainCfgYAML)

	if code, _, stderr := captureStd(t, func() int {
		return run([]string{"--split-data", "--config", cfgPath})
	}); code != exitOK {
		t.Fatalf("--split-data = exit %d: %s", code, stderr)
	}

	code, stdout, stderr := captureStd(t, func() int {
		return run([]string{"--train", "--config", cfgPath})
	})
	if code != exitOK {
		t.Fatalf("--train = exit %d:\n%s\n%s", code, stdout, stderr)
	}

	// 1. The header names the resolved architecture and the parameter count (§3.3 step 4):
	//    6x6x3 inputs → 108·8+8 weights plus 8·3+3 → 899.
	for _, want := range []string{"activation=relu", "params=899", "backend=", "next: ./mlp --classify"} {
		if !strings.Contains(stdout, want) {
			t.Errorf("--train stdout lacks %q:\n%s", want, stdout)
		}
	}
	// 2. train.log holds exactly one JSON line per epoch with the documented keys (§3.3 step 3).
	logPath := filepath.Join(dir, "output", "train.log")
	lines := splitNonEmpty(readFile(t, logPath))
	if len(lines) != 12 {
		t.Fatalf("train.log has %d lines, want 12:\n%s", len(lines), strings.Join(lines, "\n"))
	}
	var first, last map[string]any
	for i, ln := range lines {
		var rec map[string]any
		if err := json.Unmarshal([]byte(ln), &rec); err != nil {
			t.Fatalf("train.log line %d is not JSON: %v\n%s", i+1, err, ln)
		}
		for _, key := range []string{"epoch", "steps", "loss", "train_acc", "eval_acc", "secs", "step"} {
			if _, ok := rec[key]; !ok {
				t.Errorf("train.log line %d lacks %q: %s", i+1, key, ln)
			}
		}
		if got := rec["epoch"]; got != float64(i+1) {
			t.Errorf("train.log line %d: epoch = %v, want %d", i+1, got, i+1)
		}
		if got := rec["steps"]; got != float64(6) {
			t.Errorf("train.log line %d: steps = %v, want 6 (21 training images / batch 4)", i+1, got)
		}
		if i == 0 {
			first = rec
		}
		last = rec
	}
	// 3. Training has to actually descend, otherwise the metric plumbing is lying.
	loss0, _ := first["loss"].(float64)
	loss1, _ := last["loss"].(float64)
	acc1, _ := last["eval_acc"].(float64)
	if !(loss1 < loss0) {
		t.Errorf("loss did not fall: first %v, last %v", loss0, loss1)
	}
	if acc1 < 0.5 {
		t.Errorf("eval_acc after 12 epochs = %v, want the separable fixture learned (≥ 0.5)", acc1)
	}
	if strings.Contains(stdout, "NaN") {
		t.Errorf("NaN in the epoch table:\n%s", stdout)
	}

	// 4. The model directory documents itself (§3.3 step 5, §5.3).
	modelDir := filepath.Join(dir, "output", "model")
	if got := readFile(t, filepath.Join(modelDir, "classes.txt")); got != "alpha\nbravo\ncharlie\n" {
		t.Errorf("model/classes.txt = %q", got)
	}
	if got := readFile(t, filepath.Join(modelDir, "network.yaml")); got != trainCfgYAML {
		t.Errorf("model/network.yaml is not the config verbatim:\n%s", got)
	}
	if got := readFile(t, filepath.Join(modelDir, "config.sha256")); !strings.Contains(got, "graph ") {
		t.Errorf("model/config.sha256 lacks the graph fingerprint: %s", got)
	}
	pre := readFile(t, filepath.Join(modelDir, "preprocess.txt"))
	for _, want := range []string{"input_features:   108", "activation:       relu", "params:           899"} {
		if !strings.Contains(pre, want) {
			t.Errorf("model/preprocess.txt lacks %q:\n%s", want, pre)
		}
	}
	latest := readFile(t, filepath.Join(modelDir, "checkpoint-latest.txt"))
	for _, want := range []string{"best ", "final ", "params 899", "epochs 12", "samples 21"} {
		if !strings.Contains(latest, want) {
			t.Errorf("model/checkpoint-latest.txt lacks %q:\n%s", want, latest)
		}
	}

	// 5. Checkpoints on disk: history in the model dir, exactly one pair in best/, and the JSON names the
	//    scope paths that make the config↔weights contract checkable (§5.3).
	history := checkpointPairs(t, modelDir)
	if len(history) < 3 {
		t.Errorf("%s holds %d checkpoint pairs, want one per checkpoint.every_epochs (3+)", modelDir, len(history))
	}
	best := checkpointPairs(t, filepath.Join(modelDir, "best"))
	if len(best) != 1 {
		t.Errorf("best/ holds %d checkpoint pairs, want 1", len(best))
	}
	sidecar := readFile(t, best[0]+".json")
	for _, want := range []string{"/model/hidden_0/dense/weights", "/model/output/dense/weights", "/global_step"} {
		if !strings.Contains(sidecar, want) {
			t.Errorf("checkpoint sidecar lacks %q — the scope names are part of the on-disk contract (§6 gotcha 1)", want)
		}
	}
}

// TestTrainResumeKeepsTheLogHonest guards the resume path. Epochs have to continue where the checkpoint
// stopped, the log has to be appended rather than rewritten, and the metrics have to keep working: an
// epoch that silently ran no steps used to look exactly like a trained one.
func TestTrainResumeKeepsTheLogHonest(t *testing.T) {
	dir := t.TempDir()
	t.Chdir(dir)
	writeTrainFixture(t, filepath.Join(dir, "assets", "images"))
	cfgPath := writeCfg(t, dir, trainCfgYAML)

	if code, _, stderr := captureStd(t, func() int {
		return run([]string{"--split-data", "--config", cfgPath})
	}); code != exitOK {
		t.Fatalf("--split-data = exit %d: %s", code, stderr)
	}
	if code, _, stderr := captureStd(t, func() int {
		return run([]string{"--train", "--config", cfgPath})
	}); code != exitOK {
		t.Fatalf("--train = exit %d: %s", code, stderr)
	}

	// Extend the budget and resume.
	body := strings.Replace(readFile(t, cfgPath), "epochs: 12", "epochs: 15", 1)
	if err := os.WriteFile(cfgPath, []byte(body), 0o644); err != nil {
		t.Fatal(err)
	}
	code, stdout, stderr := captureStd(t, func() int {
		return run([]string{"--train", "--config", cfgPath, "--resume"})
	})
	if code != exitOK {
		t.Fatalf("--train --resume = exit %d:\n%s\n%s", code, stdout, stderr)
	}
	for _, want := range []string{"epoch  13/15", "epoch  15/15"} {
		if !strings.Contains(stdout, want) {
			t.Errorf("--resume stdout lacks %q, it must continue the epoch numbering:\n%s", want, stdout)
		}
	}

	logPath := filepath.Join(dir, "output", "train.log")
	lines := splitNonEmpty(readFile(t, logPath))
	if len(lines) != 15 {
		t.Fatalf("train.log has %d lines after 12 epochs + resume to 15, want 15", len(lines))
	}
	seen := map[float64]bool{}
	for i, ln := range lines {
		var rec map[string]any
		if err := json.Unmarshal([]byte(ln), &rec); err != nil {
			t.Fatalf("train.log line %d: %v", i+1, err)
		}
		ep, _ := rec["epoch"].(float64)
		if seen[ep] {
			t.Errorf("train.log has epoch %v twice — --resume rewrote rather than continued the log", ep)
		}
		seen[ep] = true
		loss, _ := rec["loss"].(float64)
		acc, _ := rec["eval_acc"].(float64)
		// Every epoch has to move the global step by a full epoch's worth of batches: that is the check
		// the zero-filled log line used to stand in for, and it is the one --resume can get wrong.
		step, _ := rec["step"].(float64)
		if want := float64((i + 1) * 6); step != want {
			t.Errorf("train.log epoch %v: global step %v, want %v (6 batches per epoch × %d epochs, so --resume's numbering can be checked from the file)", ep, step, want, i+1)
		}
		if loss <= 0 || acc <= 0 {
			t.Errorf("train.log epoch %v: loss %v, eval_acc %v — a zero in that file is neither a measurement "+
				"nor an error, and the raw record is:\n%s", ep, loss, acc, ln)
		}
	}
}

// TestTrainCosineSchedule is the M6 smoke test for the learning-rate schedules of §5.4: the period has to
// be derived from the epoch budget, and the run has to survive warm-up and annealing.
func TestTrainCosineSchedule(t *testing.T) {
	for _, sched := range []string{"cosine", "cosine_warmup"} {
		dir := t.TempDir()
		t.Chdir(dir)
		writeTrainFixture(t, filepath.Join(dir, "assets", "images"))
		body := strings.Replace(trainCfgYAML, "  learning_rate: 0.05",
			"  learning_rate: 0.05\n  lr_schedule: "+sched+"\n  lr_min: 0.0005\n  lr_cycles: 2\n  lr_warmup_steps: 3", 1)
		cfgPath := writeCfg(t, dir, body)

		if code, _, stderr := captureStd(t, func() int {
			return run([]string{"--split-data", "--config", cfgPath})
		}); code != exitOK {
			t.Fatalf("%s: --split-data = exit %d: %s", sched, code, stderr)
		}
		code, stdout, stderr := captureStd(t, func() int {
			return run([]string{"--train", "--config", cfgPath})
		})
		if code != exitOK {
			t.Fatalf("%s: --train = exit %d:\n%s\n%s", sched, code, stdout, stderr)
		}
		// 21 images / batch 4 = 6 steps × 12 epochs = 72, in two cycles → 36 steps per period.
		if !strings.Contains(stdout, sched+" peak 0.05 · period 36 steps") {
			t.Errorf("%s: stdout lacks the derived period:\n%s", sched, stdout)
		}
		if lines := splitNonEmpty(readFile(t, filepath.Join(dir, "output", "train.log"))); len(lines) != 12 {
			t.Errorf("%s: train.log has %d lines, want 12", sched, len(lines))
		}
	}
}

// splitNonEmpty drops blank lines, which the CLI's reports are full of.
func splitNonEmpty(s string) []string {
	var out []string
	for _, ln := range strings.Split(s, "\n") {
		if strings.TrimSpace(ln) != "" {
			out = append(out, ln)
		}
	}
	return out
}

// checkpointPairs returns the checkpoint base names in dir that have both the tensor file and its JSON
// sidecar, i.e. a checkpoint that can actually be loaded.
func checkpointPairs(t *testing.T, dir string) []string {
	t.Helper()
	matches, err := filepath.Glob(filepath.Join(dir, "checkpoint-*.bin"))
	if err != nil {
		t.Fatal(err)
	}
	var out []string
	for _, m := range matches {
		base := strings.TrimSuffix(m, ".bin")
		if _, err := os.Stat(base + ".json"); err != nil {
			t.Errorf("%s has no JSON sidecar", base)
			continue
		}
		out = append(out, base)
	}
	return out
}

// --- --classify (milestone M5) --------------------------------------------------------------------------

// trainTinyModel splits and trains the three-class fixture in a fresh temp directory and returns both the
// directory and its config path, so a --classify test starts where a real user starts: weights in
// output/model, held-out images in output/to-be-classified-data, live config on disk.
func trainTinyModel(t *testing.T) (dir, cfgPath string) {
	t.Helper()
	dir = t.TempDir()
	t.Chdir(dir)
	writeTrainFixture(t, filepath.Join(dir, "assets", "images"))
	cfgPath = writeCfg(t, dir, trainCfgYAML)

	if code, _, stderr := captureStd(t, func() int {
		return run([]string{"--split-data", "--config", cfgPath})
	}); code != exitOK {
		t.Fatalf("--split-data = exit %d: %s", code, stderr)
	}
	code, stdout, stderr := captureStd(t, func() int {
		return run([]string{"--train", "--config", cfgPath})
	})
	if code != exitOK {
		t.Fatalf("--train = exit %d:\n%s\n%s", code, stdout, stderr)
	}
	return dir, cfgPath
}

// csvRead parses one CSV line, so the tests check the file the way a reader would open it.
func csvRead(line string) ([]string, error) {
	return csv.NewReader(strings.NewReader(line)).Read()
}

// manifestCount counts the rows of split-manifest.csv whose split column is want.
func manifestCount(t *testing.T, dir, want string) int {
	t.Helper()
	var n int
	for _, ln := range splitNonEmpty(readFile(t, filepath.Join(dir, "output", "split-manifest.csv")))[1:] {
		if fields := strings.Split(ln, ","); len(fields) == 4 && fields[3] == want {
			n++
		}
	}
	return n
}

// successRate reads the "success rate: C/T = P%" line. Spaces are stripped first because the numbers are
// printed with a thousands separator on the real dataset (§3.4).
func successRate(t *testing.T, transcript string) (correct, total int) {
	t.Helper()
	for _, ln := range strings.Split(transcript, "\n") {
		ln = strings.ReplaceAll(strings.TrimSpace(ln), " ", "")
		if !strings.HasPrefix(ln, "successrate:") {
			continue
		}
		if _, err := fmt.Sscanf(ln, "successrate:%d/%d", &correct, &total); err != nil {
			t.Fatalf("cannot parse the success rate from %q: %v", ln, err)
		}
		return correct, total
	}
	t.Fatalf("no success rate line in:\n%s", transcript)
	return 0, 0
}

func TestClassifyEndToEnd(t *testing.T) {
	dir, cfgPath := trainTinyModel(t)

	code, stdout, stderr := captureStd(t, func() int {
		return run([]string{"--classify", "--config", cfgPath, "--json", "output/evaluation.json"})
	})
	if code != exitOK {
		t.Fatalf("--classify = exit %d:\n%s\n%s", code, stdout, stderr)
	}

	// 1. The console gets the whole §3.4 block, and the config guard says it checked.
	for _, want := range []string{
		"config:  ", "matches", "labels:", "per class:", "per domain:",
		"confusion matrix", "skipped images: 0", "timing:",
	} {
		if !strings.Contains(stdout, want) {
			t.Errorf("--classify stdout lacks %q:\n%s", want, stdout)
		}
	}
	testCount := manifestCount(t, dir, "test") // 5 per class × 3 classes for this fixture
	correct, total := successRate(t, stdout)
	if total != testCount {
		t.Errorf("success rate denominator = %d, want every held-out image (%d)", total, testCount)
	}
	if correct*2 < total {
		t.Errorf("--classify scored %d/%d, want the separable fixture learned (≥ half)", correct, total)
	}

	// 2. The best checkpoint is what got loaded, not the newest one in the model directory (§3.3 step 4).
	modelDir := filepath.Join(dir, "output", "model")
	best := checkpointPairs(t, filepath.Join(modelDir, "best"))
	if len(best) != 1 {
		t.Fatalf("best/ holds %d checkpoints, want 1", len(best))
	}
	var loaded string
	for _, ln := range strings.Split(stdout, "\n") {
		if strings.HasPrefix(ln, "model:") {
			loaded = ln
		}
	}
	if !strings.Contains(loaded, filepath.Join("output", "model", "best")) ||
		!strings.Contains(loaded, filepath.Base(best[0])) {
		t.Errorf("--classify loaded from the wrong place, want %s in best/:\n%s", filepath.Base(best[0]), loaded)
	}

	// 3. evaluation.txt holds the same numbers the console printed, plus the version line that makes the
	//    file a standalone artifact (§3.4 step 5).
	evalTxt := readFile(t, filepath.Join(dir, "output", "evaluation.txt"))
	for _, want := range []string{"success rate:", "confusion matrix", versionLine()} {
		if !strings.Contains(evalTxt, want) {
			t.Errorf("evaluation.txt lacks %q:\n%s", want, evalTxt)
		}
	}
	if _, totalTxt := successRate(t, evalTxt); totalTxt != total {
		t.Errorf("evaluation.txt scored %d images, console said %d", totalTxt, total)
	}

	// 4. classify.log: one row per image, with the expected label taken from the folder (§3.4 step 4).
	rows := splitNonEmpty(readFile(t, filepath.Join(dir, "output", "classify.log")))
	if rows[0] != "image,domain,expected,predicted,correct,confidence,probs" {
		t.Errorf("classify.log header = %q", rows[0])
	}
	if len(rows)-1 != testCount {
		t.Errorf("classify.log holds %d rows, want %d", len(rows)-1, testCount)
	}
	for _, ln := range rows[1:] {
		fields, err := csvRead(ln)
		if err != nil {
			t.Fatalf("classify.log row %q: %v", ln, err)
		}
		if len(fields) != 7 {
			t.Fatalf("classify.log row %q is not seven CSV fields", ln)
		}
		if class := strings.SplitN(fields[0], "/", 2)[0]; fields[2] != class {
			t.Errorf("classify.log row %s claims expected %q, its folder says %q", fields[0], fields[2], class)
		}
		if fields[1] != "synthetic" && fields[1] != "photo" {
			t.Errorf("classify.log row %s has domain %q, want synthetic or photo", fields[0], fields[1])
		}
		if fields[3] == "" || fields[5] == "" {
			t.Errorf("classify.log row %s lacks a prediction or a confidence", ln)
		}
		if strings.Count(fields[6], ",") != 2 {
			t.Errorf("classify.log row %s should hold three softmax scores, got %q", ln, fields[6])
		}
	}
	if got := splitNonEmpty(readFile(t, filepath.Join(dir, "output", "skipped-images.log"))); len(got) != 1 {
		t.Errorf("skipped-images.log should hold only its header, got:\n%s", strings.Join(got, "\n"))
	}

	// 5. --json carries the same numbers in a form a script can diff (§3.4).
	var doc struct {
		SuccessRate float64 `json:"success_rate"`
		Total       int     `json:"total"`
		Correct     int     `json:"correct"`
		PerClass    []struct {
			Label string `json:"label"`
			Total int    `json:"total"`
		} `json:"per_class"`
	}
	if err := json.Unmarshal([]byte(readFile(t, filepath.Join(dir, "output", "evaluation.json"))), &doc); err != nil {
		t.Fatalf("evaluation.json: %v", err)
	}
	if doc.Total != total || doc.Correct != correct {
		t.Errorf("evaluation.json says %d/%d, console said %d/%d", doc.Correct, doc.Total, correct, total)
	}
	var perClass int
	for _, b := range doc.PerClass {
		perClass += b.Total
	}
	if perClass != total {
		t.Errorf("per_class totals %d, want %d", perClass, total)
	}

	// 6. --limit is a smoke test: fewer rows, still a valid report.
	code, stdout, stderr = captureStd(t, func() int {
		return run([]string{"--classify", "--config", cfgPath, "--limit", "3"})
	})
	if code != exitOK {
		t.Fatalf("--classify --limit 3 = exit %d:\n%s\n%s", code, stdout, stderr)
	}
	if _, limited := successRate(t, stdout); limited > 3 || limited == 0 {
		t.Errorf("--limit 3 scored %d images", limited)
	}
	if !strings.Contains(stdout, "--limit 3") {
		t.Errorf("--limit must be visible in the report, so a partial run cannot be read as the real one:\n%s", stdout)
	}
}

func TestClassifyConfigGuard(t *testing.T) {
	dir, cfgPath := trainTinyModel(t)
	outDir := filepath.Join(dir, "output")

	// 1. A knob that only changes training must not stop --classify: the weights are still the graph the
	//    live config describes (§5.3). The schedule belongs to that group — shipping lr_schedule: cosine
	//    must not brick the checkpoints made before it (§12 decision 21).
	retrainOnly := strings.Replace(trainCfgYAML, "  learning_rate: 0.05", "  learning_rate: 0.2\n  lr_schedule: cosine", 1)
	retrainOnly = strings.Replace(retrainOnly, "  epochs: 12", "  epochs: 40", 1)
	writeCfg(t, dir, retrainOnly)
	if code, stdout, stderr := captureStd(t, func() int {
		return run([]string{"--classify", "--config", cfgPath})
	}); code != exitOK || !strings.Contains(stdout, "matches") {
		t.Errorf("--classify after a training-only change = exit %d:\n%s\n%s", code, stdout, stderr)
	}

	// 2. Replacing relu with sigmoid renumbers what the hidden layer means: the run must stop, name the key,
	//    and say what to do about it.
	writeCfg(t, dir, strings.Replace(trainCfgYAML, "activation: relu", "activation: sigmoid", 1))
	code, stdout, stderr := captureStd(t, func() int {
		return run([]string{"--classify", "--config", cfgPath})
	})
	if code != exitFailed {
		t.Errorf("--classify after an activation change = exit %d, want %d:\n%s", code, exitFailed, stdout)
	}
	for _, want := range []string{"MISMATCH", "changed: architecture.activation", "./mlp --train again", "--force"} {
		if !strings.Contains(stdout+stderr, want) {
			t.Errorf("the mismatch report lacks %q:\n%s\n%s", want, stdout, stderr)
		}
	}

	// 3. --force scores anyway and says so, because the operator may know the mismatch is harmless.
	code, stdout, stderr = captureStd(t, func() int {
		return run([]string{"--classify", "--config", cfgPath, "--force"})
	})
	if code != exitOK {
		t.Errorf("--classify --force = exit %d:\n%s\n%s", code, stdout, stderr)
	}
	if _, total := successRate(t, stdout); total == 0 {
		t.Errorf("--force produced no score:\n%s", stdout)
	}
	if !strings.Contains(stderr, "--force") {
		t.Errorf("--force must be admitted out loud:\n%s", stderr)
	}
	if !strings.Contains(stdout, "MISMATCH") {
		t.Errorf("--force still has to print the mismatch it ignored:\n%s", stdout)
	}

	// 4. The documented way out, besides --force, is to classify with the config the weights were trained
	//    with — the copy --train left in the model directory. It has to work, or the guard would be a wall.
	stored := filepath.Join(dir, "output", "model", "network.yaml")
	code, stdout, stderr = captureStd(t, func() int {
		return run([]string{"--classify", "--config", stored})
	})
	if code != exitOK || !strings.Contains(stdout, "matches") {
		t.Errorf("--classify --config output/model/network.yaml = exit %d:\n%s\n%s", code, stdout, stderr)
	}

	// 5. A different label order is the other silent killer: the output neurons keep their numbers but mean
	//    something else, so it must trip the guard too.
	if err := os.WriteFile(filepath.Join(outDir, "classes.txt"), []byte("alpha\ncharlie\nbravo\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	writeCfg(t, dir, trainCfgYAML)
	code, stdout, stderr = captureStd(t, func() int {
		return run([]string{"--classify", "--config", cfgPath})
	})
	if code != exitFailed || !strings.Contains(stdout+stderr, "classes") {
		t.Errorf("--classify with a reordered classes.txt = exit %d:\n%s\n%s", code, stdout, stderr)
	}
}

func TestClassifySkipsUndecodable(t *testing.T) {
	dir, cfgPath := trainTinyModel(t)

	// Corrupt one held-out image: a truncated file is exactly the real-world case §3.4 step 3 covers.
	testDir := filepath.Join(dir, "output", "to-be-classified-data")
	var victim string
	err := filepath.WalkDir(testDir, func(p string, d fs.DirEntry, err error) error {
		if err != nil || d == nil || d.IsDir() {
			return err
		}
		victim = p
		return filepath.SkipAll
	})
	if err != nil && !errors.Is(err, filepath.SkipAll) {
		t.Fatal(err)
	}
	if victim == "" {
		t.Fatalf("no held-out image under %s", testDir)
	}
	if err := os.WriteFile(victim, []byte("\x89PNG\r\n\x1a\n truncated"), 0o644); err != nil {
		t.Fatal(err)
	}
	rel, err := filepath.Rel(testDir, victim)
	if err != nil {
		t.Fatal(err)
	}

	code, stdout, stderr := captureStd(t, func() int {
		return run([]string{"--classify", "--config", cfgPath})
	})
	if code != exitOK {
		t.Fatalf("--classify with a corrupt image = exit %d:\n%s\n%s", code, stdout, stderr)
	}

	// The image is logged with its class and the stage that failed...
	skipped := splitNonEmpty(readFile(t, filepath.Join(dir, "output", "skipped-images.log")))
	if len(skipped) != 2 {
		t.Fatalf("skipped-images.log =\n%s", strings.Join(skipped, "\n"))
	}
	if skipped[0] != "image,expected,domain,stage,error" {
		t.Errorf("skipped-images.log header = %q", skipped[0])
	}
	if !strings.Contains(skipped[1], rel) || !strings.Contains(skipped[1], ",decode,") {
		t.Errorf("skipped-images.log row %q should name %s and the decode stage", skipped[1], rel)
	}

	// ... announced on the console...
	if !strings.Contains(stdout, "skipped images: 1") {
		t.Errorf("the console should count the skipped image:\n%s", stdout)
	}

	// ... and left out of the denominator, so 92% of what could be read is not silently diluted.
	correct, total := successRate(t, stdout)
	if want := manifestCount(t, dir, "test") - 1; total != want {
		t.Errorf("success rate denominator = %d, want %d (the unreadable image must not count)", total, want)
	}
	if correct > total {
		t.Errorf("%d correct out of %d", correct, total)
	}
	if rows := splitNonEmpty(readFile(t, filepath.Join(dir, "output", "classify.log"))); len(rows)-1 != total {
		t.Errorf("classify.log holds %d rows, want %d", len(rows)-1, total)
	}
}

func TestClassifyNeedsATrainedModel(t *testing.T) {
	dir := t.TempDir()
	t.Chdir(dir)
	writeTrainFixture(t, filepath.Join(dir, "assets", "images"))
	cfgPath := writeCfg(t, dir, trainCfgYAML)
	if code, _, stderr := captureStd(t, func() int {
		return run([]string{"--split-data", "--config", cfgPath})
	}); code != exitOK {
		t.Fatalf("--split-data = exit %d: %s", code, stderr)
	}

	code, stdout, stderr := captureStd(t, func() int {
		return run([]string{"--classify", "--config", cfgPath})
	})
	if code == exitOK {
		t.Fatalf("--classify without --train succeeded:\n%s", stdout)
	}
	if !strings.Contains(stdout+stderr, "./mlp --train") {
		t.Errorf("the error should say what to run first:\n%s\n%s", stdout, stderr)
	}
}
