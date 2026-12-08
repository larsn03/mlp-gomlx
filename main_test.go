package main

import (
	"bytes"
	"image"
	"image/color"
	"image/png"
	"io"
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

// TestMilestonesNotYetImplemented pins the honest state of the build: --train and --classify parse their
// flags but say they are M4/M5 rather than printing a number they cannot compute.
func TestMilestonesNotYetImplemented(t *testing.T) {
	for _, tc := range []struct{ cmd, milestone string }{{"train", "M4"}, {"classify", "M5"}} {
		code, _, stderr := captureStd(t, func() int {
			return run([]string{"--" + tc.cmd, "--config", "config/network.yaml"})
		})
		if code != exitBadUsage || !strings.Contains(stderr, tc.milestone) {
			t.Errorf("--%s = exit %d, stderr %q, want a %s reference", tc.cmd, code, stderr, tc.milestone)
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
