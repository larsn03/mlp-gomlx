package split

import (
	"context"
	"encoding/csv"
	"errors"
	"image"
	"image/color"
	"image/png"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"mlp-gomlx/config"
	"mlp-gomlx/imagex"
)

// tree writes a miniature version of assets/images/: class folders, a 3500/ photo folder, a broken file,
// an unsupported extension, and a file loose in the root.
//
// Class names deliberately exercise non-ASCII sorting and spaces, like the real six labels.
func tree(t *testing.T, extra map[string]int) string {
	t.Helper()
	root := t.TempDir()
	write := func(rel string, kind string) {
		p := filepath.Join(root, filepath.FromSlash(rel))
		if err := os.MkdirAll(filepath.Dir(p), 0o755); err != nil {
			t.Fatal(err)
		}
		switch kind {
		case "broken":
			if err := os.WriteFile(p, []byte("not an image"), 0o644); err != nil {
				t.Fatal(err)
			}
		case "text":
			if err := os.WriteFile(p, []byte("hello"), 0o644); err != nil {
				t.Fatal(err)
			}
		default:
			img := image.NewRGBA(image.Rect(0, 0, 6, 4))
			for y := 0; y < 4; y++ {
				for x := 0; x < 6; x++ {
					img.Set(x, y, color.RGBA{uint8(x * 40), uint8(y * 60), 128, 255})
				}
			}
			f, err := os.Create(p)
			if err != nil {
				t.Fatal(err)
			}
			defer f.Close()
			if err := png.Encode(f, img); err != nil {
				t.Fatal(err)
			}
		}
	}
	// 8 renderings + 2 photos per class, 3 classes.
	for _, class := range []string{"Vorfahrt gewähren", "Stop", "Fahrtrichtung links"} {
		for i := 0; i < 8; i++ {
			write(class+"/0/80x60/X-"+itoa(i)+".png", "png")
		}
		for i := 0; i < 2; i++ {
			write(class+"/3500/X"+itoa(i)+"Y0.jpg", "png") // PNG bytes in a .jpg: sniffing must cope
		}
	}
	for class, n := range extra {
		for i := 0; i < n; i++ {
			write(class+"/extra/e"+itoa(i)+".png", "png")
		}
	}
	write("Stop/0/80x60/broken.png", "broken")
	write("Stop/notes.txt", "text")
	write("stray.png", "png") // no class folder → ignored with a warning (§2)
	return root
}

func itoa(i int) string { return string(rune('0' + i)) }

func readManifest(t *testing.T, cfg *config.Config) [][]string {
	t.Helper()
	f, err := os.Open(filepath.Join(cfg.OutputDir(), "split-manifest.csv"))
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()
	rows, err := csv.NewReader(f).ReadAll()
	if err != nil {
		t.Fatal(err)
	}
	return rows[1:]
}

func cfgFor(t *testing.T, root string) *config.Config {
	t.Helper()
	cfg := config.Default()
	cfg.Architecture.OutputNeurons = 3 // the fixture has three class folders
	cfg.Paths.Images = root
	cfg.Paths.Output = root + "-output"
	cfg.Paths.TrainingData = filepath.Join(cfg.Paths.Output, "training-data")
	cfg.Paths.ToBeClassifiedData = filepath.Join(cfg.Paths.Output, "to-be-classified-data")
	cfg.Paths.Model = filepath.Join(cfg.Paths.Output, "model")
	cfg.Inference.Workers = 4
	return cfg
}

// --- discovery ---------------------------------------------------------------------------------------

func TestDiscover(t *testing.T) {
	root := tree(t, nil)
	samples, classes, ignored, warnings, err := Discover(Discovery{Root: root})
	if err != nil {
		t.Fatal(err)
	}
	wantClasses := []string{"Fahrtrichtung links", "Stop", "Vorfahrt gewähren"}
	if !slices.Equal(classes, wantClasses) {
		t.Errorf("classes = %q, want %q (byte-wise sorted)", classes, wantClasses)
	}
	// 3 classes x (8 crops + 2 photos) + broken.png, which has a supported extension and is only caught by
	// the decode pass. notes.txt (wrong extension) and stray.png (no class folder) are not samples.
	if len(samples) != 31 {
		t.Errorf("samples = %d, want 31", len(samples))
	}
	if !slices.Equal(ignored, []string{"Stop/notes.txt"}) {
		t.Errorf("ignored = %q, want [Stop/notes.txt]", ignored)
	}
	if len(warnings) != 1 || !strings.Contains(warnings[0], "stray.png") {
		t.Errorf("warnings = %q, want one about stray.png", warnings)
	}
	var photo, syn int
	for _, s := range samples {
		switch s.Domain {
		case DomainPhoto:
			photo++
		case DomainSynthetic:
			syn++
		default:
			t.Errorf("unknown domain %q for %s", s.Domain, s.Rel)
		}
		if s.Class == "" || !strings.HasPrefix(s.Rel, s.Class+"/") {
			t.Errorf("sample %s has class %q", s.Rel, s.Class)
		}
	}
	if photo != 6 || syn != 25 {
		t.Errorf("domains: photo=%d synthetic=%d, want 6/25", photo, syn)
	}
	// Every basename repeats across classes in the real data, so Rel is the only usable identity (§3.2).
	if _, err := os.Stat(filepath.Join(root, "Stop", "3500", "X0Y0.jpg")); err != nil {
		t.Error("the fixture is missing the duplicate-basename case")
	}
	if _, err := os.Stat(filepath.Join(root, "Fahrtrichtung links", "3500", "X0Y0.jpg")); err != nil {
		t.Error("the fixture is missing the duplicate-basename case")
	}
	if _, _, _, _, err := Discover(Discovery{Root: filepath.Join(root, "nope")}); err == nil {
		t.Error("Discover(missing root) should fail")
	}
}

// --- the 60/40 arithmetic ----------------------------------------------------------------------------

// decodable drops the fixture file that the decode pass would reject, so the arithmetic tests stay round.
func decodable(t *testing.T, samples []Sample) []Sample {
	t.Helper()
	out := samples[:0:0]
	for _, s := range samples {
		if s.Rel != "Stop/0/80x60/broken.png" {
			out = append(out, s)
		}
	}
	return out
}

func TestTestCountArithmetic(t *testing.T) {
	for _, tc := range []struct {
		total    int
		fraction float64
		want     int
	}{
		{6069, 0.6, 2428}, // ceil(2427.6): the real per-class numbers of §3.2
		{36414, 0.6, 14566},
		{10, 0.6, 4},
		{10, 0.7, 3},
		{10, 0.5, 5},
		{10, 0.9, 1},
		{10, 1.0, 0},
		{5, 0.6, 2},
		{1, 0.6, 1},
		{0, 0.6, 0},
	} {
		if got := testCount(tc.total, tc.fraction); got != tc.want {
			t.Errorf("testCount(%d, %v) = %d, want %d", tc.total, tc.fraction, got, tc.want)
		}
	}
}

func TestPlanIsStratifiedDeterministicAndStable(t *testing.T) {
	root := tree(t, nil)
	samples, _, _, _, err := Discover(Discovery{Root: root})
	if err != nil {
		t.Fatal(err)
	}
	clean := decodable(t, samples)
	cfg := config.Default()
	train, test := Plan(clean, cfg)
	if len(train)+len(test) != len(clean) {
		t.Fatalf("train %d + test %d != %d samples", len(train), len(test), len(clean))
	}
	// 10 images per class → 4 test, 6 train, per class.
	per := map[string][2]int{}
	for _, s := range train {
		c := per[s.Class]
		c[0]++
		per[s.Class] = c
	}
	for _, s := range test {
		c := per[s.Class]
		c[1]++
		per[s.Class] = c
	}
	for class, got := range per {
		if got != [2]int{6, 4} {
			t.Errorf("class %q got train/test = %v, want [6 4]", class, got)
		}
	}
	// Determinism (§10): the same config must pick the same images, forever.
	againTrain, againTest := Plan(clean, cfg)
	if !slices.Equal(test, againTest) || !slices.Equal(train, againTrain) {
		t.Error("Plan is not deterministic across calls")
	}
	// The seed is honoured (§5).
	other := config.Default()
	other.Split.Seed = 7
	_, testOther := Plan(clean, other)
	if slices.Equal(test, testOther) {
		t.Error("split.seed changed nothing")
	}
	// Adding a class must not reshuffle the other classes: the key is per sample, not positional.
	root2 := tree(t, map[string]int{"Vorfahrtsstraße": 6})
	raw2, classes2, _, _, err := Discover(Discovery{Root: root2})
	samples2 := decodable(t, raw2)
	if err != nil {
		t.Fatal(err)
	}
	if len(classes2) != 4 {
		t.Fatalf("classes2 = %q", classes2)
	}
	_, test2 := Plan(samples2, cfg)
	same := map[string]bool{}
	for _, s := range test2 {
		same[s.Rel] = true
	}
	for _, s := range test {
		if s.Class != "Vorfahrtsstraße" && !same[s.Rel] {
			t.Errorf("adding a class moved %s out of the test set", s.Rel)
		}
	}
	// train_fraction 0.6 really means 60%: no class is starved.
	cfg70 := config.Default()
	cfg70.Split.TrainFraction = 0.7
	t70, te70 := Plan(clean, cfg70)
	if len(t70) != 21 || len(te70) != 9 {
		t.Errorf("0.7 split = %d/%d, want 21/9", len(t70), len(te70))
	}
}

// --- decode validation -------------------------------------------------------------------------------

func TestCheckAllReportsBadFiles(t *testing.T) {
	root := tree(t, nil)
	samples, _, _, _, err := Discover(Discovery{Root: root})
	if err != nil {
		t.Fatal(err)
	}
	// broken.png already sits in the fixture: a supported extension with junk content, which only the
	// decode pass can catch.
	var sawBroken = false
	for _, s := range samples {
		if s.Rel == "Stop/0/80x60/broken.png" {
			sawBroken = true
		}
	}
	if !sawBroken {
		t.Fatal("fixture lost broken.png")
	}

	var progress []int
	c := Checker{Root: root, Options: imagex.OptionsFrom(config.Default().Image), Workers: 4,
		OnProgress: func(done, total int) { progress = append(progress, done) }}
	res := c.CheckAll(context.Background(), samples)
	if len(res.OK) != 30 {
		t.Errorf("ok = %d, want 30 of the 31 discovered files", len(res.OK))
	}
	if len(res.Undecodable) != 1 {
		t.Fatalf("undecodable = %d, want 1: %v", len(res.Undecodable), res.Undecodable)
	}
	bad := res.Undecodable[0]
	if bad.Rel != "Stop/0/80x60/broken.png" || bad.Class != "Stop" {
		t.Errorf("undecodable = %+v, want the broken file", bad)
	}
	if strings.Contains(bad.Reason, root) {
		t.Errorf("reason %q leaks the absolute temp path — the report must be portable", bad.Reason)
	}
	if res.Elapsed <= 0 {
		t.Error("elapsed not measured")
	}
	// Sorted output keeps the reports diff-able.
	if !slices.IsSortedFunc(res.OK, func(a, b Sample) int { return strings.Compare(a.Rel, b.Rel) }) {
		t.Error("CheckAll output is not sorted")
	}
	// Cancelled context must not hang.
	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	if r := c.CheckAll(ctx, samples); len(r.OK)+len(r.Undecodable) == 0 {
		t.Error("cancelled CheckAll produced nothing at all")
	}
}

// --- the whole command -------------------------------------------------------------------------------

func TestRunWritesEverything(t *testing.T) {
	root := tree(t, nil)
	cfg := cfgFor(t, root)
	rep, err := Run(context.Background(), Options{Config: cfg, Copy: true, Force: true})
	if err != nil {
		t.Fatalf("Run: %v", err)
	}
	if len(rep.Samples) != 30 || len(rep.Train) != 18 || len(rep.Test) != 12 {
		t.Errorf("counts = %d samples / %d train / %d test, want 30/18/12", len(rep.Samples), len(rep.Train), len(rep.Test))
	}
	// Every manifest row must exist on disk under the right side, with its relative path mirrored — that
	// is what keeps the duplicated basename X0Y0.jpg from colliding.
	manifestRows := readManifest(t, cfg)
	for _, r := range manifestRows {
		side := cfg.TrainingDataDir()
		if r[3] == Test {
			side = cfg.ClassifiedDataDir()
		}
		if _, err := os.Stat(filepath.Join(side, filepath.FromSlash(r[0]))); err != nil {
			t.Errorf("%s not copied to the %s side: %v", r[0], r[3], err)
		}
	}
	// And nothing extra was copied.
	if n, _ := countFiles(cfg.TrainingDataDir()); n != len(rep.Train) {
		t.Errorf("%s holds %d files, want %d", cfg.TrainingDataDir(), n, len(rep.Train))
	}
	if n, _ := countFiles(cfg.ClassifiedDataDir()); n != len(rep.Test) {
		t.Errorf("%s holds %d files, want %d", cfg.ClassifiedDataDir(), n, len(rep.Test))
	}
	// And the source tree is untouched (copy, never move).
	if _, err := os.Stat(filepath.Join(root, "Stop", "3500", "X0Y0.jpg")); err != nil {
		t.Error("Run must not touch assets")
	}
	for _, name := range []string{"classes.txt", "split-manifest.csv", "split-report.txt", "decode-report.txt", "undecodable.csv"} {
		if _, err := os.Stat(filepath.Join(cfg.OutputDir(), name)); err != nil {
			t.Errorf("%s: %v", name, err)
		}
	}
	classes, err := os.ReadFile(filepath.Join(cfg.OutputDir(), "classes.txt"))
	if err != nil {
		t.Fatal(err)
	}
	if string(classes) != "Fahrtrichtung links\nStop\nVorfahrt gewähren\n" {
		t.Errorf("classes.txt = %q", classes)
	}

	// The manifest is the reproducible record: every decodable file, exactly one side each.
	f, err := os.Open(filepath.Join(cfg.OutputDir(), "split-manifest.csv"))
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()
	rows, err := csv.NewReader(f).ReadAll()
	if err != nil {
		t.Fatal(err)
	}
	if len(rows) != 31 || !slices.Equal(rows[0], []string{"rel", "class", "domain", "split"}) {
		t.Fatalf("manifest has %d rows, header %v", len(rows), rows[0])
	}
	seen := map[string]string{}
	for _, r := range rows[1:] {
		if r[3] != Train && r[3] != Test {
			t.Errorf("manifest split column = %q", r[3])
		}
		if prev, dup := seen[r[0]]; dup {
			t.Errorf("%s appears twice: %s and %s", r[0], prev, r[3])
		}
		seen[r[0]] = r[3]
		if r[1] != strings.SplitN(r[0], "/", 2)[0] {
			t.Errorf("manifest class %q does not match rel %q", r[1], r[0])
		}
	}
	if len(seen) != 30 {
		t.Errorf("manifest lists %d files, want 30", len(seen))
	}

	report := rep.Text()
	for _, want := range []string{"class-stratified", "0.6", "train", "test", "real photos", "Fahrtrichtung links"} {
		if !strings.Contains(report, want) {
			t.Errorf("split report is missing %q:\n%s", want, report)
		}
	}
	dr, err := os.ReadFile(filepath.Join(cfg.OutputDir(), "decode-report.txt"))
	if err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(string(dr), "decodable:    30") {
		t.Errorf("decode report:\n%s", dr)
	}
	// The report must be honest about the file that could not be read.
	if !strings.Contains(string(dr), "undecodable:  1") {
		t.Errorf("decode report should count the broken file:\n%s", dr)
	}
}

func TestRunSkipsBadFilesAndCountsThem(t *testing.T) {
	root := tree(t, nil)
	// A supported extension whose content is junk: it must be reported, not fatal (§3.2 step 2).
	bad := filepath.Join(root, "Stop", "0", "80x60", "broken.png")
	if err := os.WriteFile(bad, []byte("not an image"), 0o644); err != nil {
		t.Fatal(err)
	}
	cfg := cfgFor(t, root)
	rep, err := Run(context.Background(), Options{Config: cfg, Copy: true, Force: true})
	if err != nil {
		t.Fatalf("Run must survive an undecodable file: %v", err)
	}
	if len(rep.Undecodable) != 1 || rep.Undecodable[0].Rel != "Stop/0/80x60/broken.png" {
		t.Errorf("undecodable = %v", rep.Undecodable)
	}
	if len(rep.Samples) != 30 || len(rep.Train)+len(rep.Test) != 30 {
		t.Errorf("30 decodable images expected, got %d samples / %d+%d", len(rep.Samples), len(rep.Train), len(rep.Test))
	}
	for _, s := range append(append([]Sample{}, rep.Train...), rep.Test...) {
		if s.Rel == "Stop/0/80x60/broken.png" {
			t.Error("undecodable file landed in a split")
		}
	}
	if _, err := os.Stat(filepath.Join(cfg.ClassifiedDataDir(), "Stop", "0", "80x60", "broken.png")); err == nil {
		t.Error("undecodable file was copied anyway")
	}
	csvData, err := os.ReadFile(filepath.Join(cfg.OutputDir(), "undecodable.csv"))
	if err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(string(csvData), "Stop/0/80x60/broken.png") {
		t.Errorf("undecodable.csv = %s", csvData)
	}
	if rep.Counts[1].Undecodable != 1 {
		t.Errorf("per-class undecodable tally = %d, want 1", rep.Counts[1].Undecodable)
	}
}

func TestRunGuardRails(t *testing.T) {
	root := tree(t, nil)
	cfg := cfgFor(t, root)

	// --dry-run writes nothing at all.
	if _, err := Run(context.Background(), Options{Config: cfg, DryRun: true}); err != nil {
		t.Fatal(err)
	}
	if _, err := os.Stat(cfg.OutputDir()); !errors.Is(err, os.ErrNotExist) {
		t.Errorf("--dry-run created %s", cfg.OutputDir())
	}

	// First real run, then a second without --force must refuse instead of half-overwriting.
	if _, err := Run(context.Background(), Options{Config: cfg, Copy: true}); err != nil {
		t.Fatal(err)
	}
	if _, err := Run(context.Background(), Options{Config: cfg, Copy: true}); err == nil ||
		!strings.Contains(err.Error(), "--force") {
		t.Errorf("re-run without --force = %v, want a refusal that names the flag", err)
	}
	// A file only the previous split knew about must not survive --force, or it would train on data the
	// manifest says belongs to the test set.
	stale := filepath.Join(cfg.TrainingDataDir(), "Stop", "0", "stale.png")
	if err := os.MkdirAll(filepath.Dir(stale), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(stale, []byte("stale"), 0o644); err != nil {
		t.Fatal(err)
	}
	if _, err := Run(context.Background(), Options{Config: cfg, Copy: true, Force: true}); err != nil {
		t.Errorf("re-run with --force = %v", err)
	}
	if _, err := os.Stat(stale); !errors.Is(err, os.ErrNotExist) {
		t.Error("--force left a stale file behind; the trees must match the manifest exactly")
	}

	// A class that cannot be split at all is the one hard failure (§3.2).
	one := t.TempDir()
	for _, cls := range []string{"a", "b"} {
		p := filepath.Join(one, cls, "x.png")
		if err := os.MkdirAll(filepath.Dir(p), 0o755); err != nil {
			t.Fatal(err)
		}
		f, err := os.Create(p)
		if err != nil {
			t.Fatal(err)
		}
		if err := png.Encode(f, image.NewRGBA(image.Rect(0, 0, 4, 4))); err != nil {
			t.Fatal(err)
		}
		f.Close()
	}
	oneCfg := cfgFor(t, one)
	oneCfg.Architecture.OutputNeurons = 2
	if _, err := Run(context.Background(), Options{Config: oneCfg, Copy: true, Force: true}); err == nil {
		t.Error("a 1-image class should be refused: it cannot appear on both sides")
	}

	// Empty / missing image roots.
	empty := t.TempDir()
	emptyCfg := cfgFor(t, empty)
	emptyCfg.Architecture.OutputNeurons = 3
	if _, err := Run(context.Background(), Options{Config: emptyCfg, Copy: true, Force: true}); err == nil ||
		!strings.Contains(err.Error(), "no .bmp/.jpg/.png files") {
		t.Errorf("Run(empty root) = %v", err)
	}
	missing := cfgFor(t, filepath.Join(empty, "nope"))
	if _, err := Run(context.Background(), Options{Config: missing, Copy: true, Force: true}); err == nil ||
		!strings.Contains(err.Error(), "paths.images") {
		t.Errorf("Run(missing root) = %v, want a hint about paths.images", err)
	}
	// output_neurons must match the classes the folders declare.
	mismatch := cfgFor(t, root)
	mismatch.Architecture.OutputNeurons = 5
	if _, err := Run(context.Background(), Options{Config: mismatch, DryRun: true}); err == nil ||
		!strings.Contains(err.Error(), "output_neurons") {
		t.Errorf("Run with the wrong output_neurons = %v", err)
	}
	// No config at all.
	if _, err := Run(context.Background(), Options{}); err == nil {
		t.Error("Run without a config should fail")
	}
}

// TestRunIsReproducible is the §10 promise: two runs of the same config produce byte-identical reports.
func TestRunIsReproducible(t *testing.T) {
	root := tree(t, nil)
	cfgA := cfgFor(t, root)
	cfgA.Paths.Output = filepath.Join(root, "out-a")
	cfgA.Paths.TrainingData = filepath.Join(cfgA.Paths.Output, "training-data")
	cfgA.Paths.ToBeClassifiedData = filepath.Join(cfgA.Paths.Output, "to-be-classified-data")

	rootB := tree(t, nil)
	cfgB := cfgFor(t, rootB)
	cfgB.Paths.Output = filepath.Join(rootB, "out-b")
	cfgB.Paths.TrainingData = filepath.Join(cfgB.Paths.Output, "training-data")
	cfgB.Paths.ToBeClassifiedData = filepath.Join(cfgB.Paths.Output, "to-be-classified-data")

	// The two roots differ in their absolute paths, so read the manifests and compare the relative paths.
	for _, c := range []*config.Config{cfgA, cfgB} {
		if _, err := Run(context.Background(), Options{Config: c, Copy: true, Force: true}); err != nil {
			t.Fatal(err)
		}
	}
	read := func(c *config.Config) string {
		data, err := os.ReadFile(filepath.Join(c.OutputDir(), "split-manifest.csv"))
		if err != nil {
			t.Fatal(err)
		}
		return string(data)
	}
	if a, b := read(cfgA), read(cfgB); a != b {
		t.Errorf("the same config picked different files:\n%s\n---\n%s", a, b)
	}
}
