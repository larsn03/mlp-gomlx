// Package split turns the labelled tree under assets/images/ into the two directories ./mlp --train and
// ./mlp --classify read (SPEC.md §3.2).
//
// Three rules make this reproducible:
//
//   - Classes are the top-level folder names, and nothing else (§2).
//   - Sample identity is the path relative to the images root. "X0Y0.jpg" and "X-10Y-20.bmp" repeat across
//     class folders, so basenames can be neither output file names nor manifest keys.
//   - The 60/40 choice is a hash of "<split.seed>|<rel>", not math/rand: the same config selects the same
//     images on any Go version, and adding a class changes no other class's assignment (per-sample hash,
//     not positional shuffling).
package split

import (
	"context"
	"encoding/csv"
	"errors"
	"fmt"
	"hash/fnv"
	"io"
	"io/fs"
	"math"
	"os"
	"path/filepath"
	"slices"
	"sort"
	"strings"
	"sync"
	"time"

	"mlp-gomlx/config"
	"mlp-gomlx/imagex"
)

// Split sides and domains.
const (
	Train           = "train"
	Test            = "test"
	DomainPhoto     = "photo"
	DomainSynthetic = "synthetic"
)

// DefaultMarker is the folder that holds real photographs instead of rendered crops (§2).
const DefaultMarker = "3500"

// Sample is one readable image plus the label its folder gives it.
type Sample struct {
	Rel    string // e.g. "Stop/3500/X0Y0.jpg"
	Class  string // first path segment of Rel
	Domain string // DomainPhoto or DomainSynthetic
}

// Path resolves the sample against the images root.
func (s Sample) Path(root string) string { return filepath.Join(root, filepath.FromSlash(s.Rel)) }

// Undecodable is a file that exists but cannot be read as an image (§3.2 step 2).
type Undecodable struct {
	Rel    string
	Class  string
	Domain string
	Reason string
}

// Counts is one line of the per-class report.
// staleCount records how many files a --force run deleted before rebuilding, so the report says what was
// thrown away instead of pretending the trees had been empty.
type staleCount struct {
	Dir   string
	Count int
}

type Counts struct {
	Class       string
	Total       int
	Train       int
	Test        int
	Photo       int
	PhotoTrain  int
	PhotoTest   int
	Undecodable int
}

// Report is everything --split-data learned and wrote.
type Report struct {
	Root        string
	Classes     []string
	Samples     []Sample // decodable only, sorted by (class, rel)
	Train       []Sample
	Test        []Sample
	Undecodable []Undecodable
	Ignored     []string     // files whose extension no decoder knows
	Stale       []staleCount // what --force threw away before rebuilding
	Counts      []Counts
	Warnings    []string
	DecodeSecs  time.Duration
	CopySecs    time.Duration
	Workers     int
	DryRun      bool

	// The settings the report was produced with, echoed back for provenance.
	Strategy string
	Fraction float64
	Seed     int64
}

// Discovery configures Discover.
type Discovery struct {
	Root   string
	Marker string // "" → DefaultMarker

	// Skip lists directories to leave out of the scan, given either absolute or root-relative (slash)
	// paths. Run fills it with the output tree, because paths.output may legitimately live inside the
	// images root — and a previous output/ would otherwise be read as a seventh class.
	Skip []string
}

// Discover walks the tree and returns the samples, the class list (sorted byte-wise), the files whose
// extension no decoder knows, and warnings. Hidden directories are skipped and the tree is never written.
func Discover(d Discovery) ([]Sample, []string, []string, []string, error) {
	var (
		samples  []Sample
		classes  []string
		ignored  []string
		warnings []string
		classSet = map[string]bool{}
	)
	root := d.Root
	marker := strings.ToLower(d.Marker)
	if marker == "" {
		marker = strings.ToLower(DefaultMarker)
	}
	var skip []string
	for _, s := range d.Skip {
		if rel, ok := relUnder(root, s); ok {
			skip = append(skip, rel)
		}
	}
	isSkipped := func(rel string) bool {
		for _, s := range skip {
			if rel == s || strings.HasPrefix(rel, s+"/") {
				return true
			}
		}
		return false
	}
	err := filepath.WalkDir(root, func(p string, d fs.DirEntry, err error) error {
		if err != nil {
			return err
		}
		if d.IsDir() {
			if p == root {
				return nil
			}
			if strings.HasPrefix(d.Name(), ".") {
				return filepath.SkipDir
			}
			if rel, err := filepath.Rel(root, p); err == nil && isSkipped(filepath.ToSlash(rel)) {
				return filepath.SkipDir
			}
			return nil
		}
		if strings.HasPrefix(d.Name(), ".") {
			return nil // .DS_Store & friends
		}
		rel, err := filepath.Rel(root, p)
		if err != nil {
			return err
		}
		rel = filepath.ToSlash(rel)
		if !strings.Contains(rel, "/") {
			// A file loose in the root has no label folder; §2 forbids inferring a label from its name.
			warnings = append(warnings, fmt.Sprintf("ignoring %s: not inside a class folder", rel))
			return nil
		}
		class := strings.SplitN(rel, "/", 2)[0]
		if !imagex.IsSupported(p) {
			ignored = append(ignored, rel)
			return nil
		}
		domain := DomainSynthetic
		for _, seg := range strings.Split(rel, "/") {
			if strings.ToLower(seg) == marker {
				domain = DomainPhoto
				break
			}
		}
		samples = append(samples, Sample{Rel: rel, Class: class, Domain: domain})
		classSet[class] = true
		return nil
	})
	if err != nil {
		return nil, nil, nil, nil, err
	}
	for c := range classSet {
		classes = append(classes, c)
	}
	// One label per output neuron, in one fixed order shared by training, both splits and classify (§2).
	sort.Strings(classes)
	slices.SortFunc(samples, func(a, b Sample) int {
		if c := strings.Compare(a.Class, b.Class); c != 0 {
			return c
		}
		return strings.Compare(a.Rel, b.Rel)
	})
	slices.Sort(ignored)
	slices.Sort(warnings)
	return samples, classes, ignored, warnings, nil
}

// Checker decodes every discovered file before anything is copied.
type Checker struct {
	Root    string
	Options imagex.Options
	Workers int

	// OnProgress, if set, is called every 2 000 files so the CLI can show that nothing hung.
	OnProgress func(done, total int)
}

// CheckResult is what CheckAll measured.
type CheckResult struct {
	OK          []Sample
	Undecodable []Undecodable
	Elapsed     time.Duration
}

type checkOutcome struct {
	idx int
	err error
}

// CheckAll proves that every file really decodes. Measured: 36 414 files in 42 s with 12 workers, 49 s with
// 8 (§8). --classify calls the very same decoder later, so this is also a rehearsal of that path (§3.2 #2).
func (c Checker) CheckAll(ctx context.Context, samples []Sample) CheckResult {
	workers := max(c.Workers, 1)
	start := time.Now()
	var res CheckResult
	if len(samples) == 0 {
		return res
	}

	var (
		jobs = make(chan int)
		out  = make(chan checkOutcome, 256)
		wg   sync.WaitGroup
	)
	for w := 0; w < workers; w++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for i := range jobs {
				err := imagex.Check(samples[i].Path(c.Root), c.Options)
				select {
				case out <- checkOutcome{idx: i, err: err}:
				case <-ctx.Done():
					return
				}
			}
		}()
	}
	go func() {
		defer close(jobs)
		for i := range samples {
			select {
			case jobs <- i:
			case <-ctx.Done():
				return
			}
		}
	}()
	go func() { wg.Wait(); close(out) }()

	seen := 0
	for o := range out {
		if o.err != nil {
			res.Undecodable = append(res.Undecodable, Undecodable{
				Rel:    samples[o.idx].Rel,
				Class:  samples[o.idx].Class,
				Domain: samples[o.idx].Domain,
				Reason: strings.ReplaceAll(c.relativeMessage(o.err), "\n", " "),
			})
		} else {
			res.OK = append(res.OK, samples[o.idx])
		}
		seen++
		if c.OnProgress != nil && seen%2000 == 0 {
			c.OnProgress(seen, len(samples))
		}
	}
	if ctx.Err() != nil {
		res.Undecodable = append(res.Undecodable, Undecodable{Rel: "<context>", Reason: ctx.Err().Error()})
	}
	// Both slices must come out in a stable order for the manifest and the diff-able reports.
	slices.SortFunc(res.OK, func(a, b Sample) int { return strings.Compare(a.Rel, b.Rel) })
	slices.SortFunc(res.Undecodable, func(a, b Undecodable) int { return strings.Compare(a.Rel, b.Rel) })
	res.Elapsed = time.Since(start)
	return res
}

// relativeMessage keeps the root prefix out of the undecodable.csv, so the report is portable.
func (c Checker) relativeMessage(err error) string {
	msg := err.Error()
	for _, abs := range []string{c.Root, filepath.Clean(c.Root)} {
		if abs == "" {
			continue
		}
		msg = strings.ReplaceAll(msg, abs+string(os.PathSeparator), "")
	}
	return msg
}

// selectionKey is the deterministic pick: FNV-1a over "seed|rel". Deliberately not math/rand and not
// Go's own map hash, both of which can change between releases and would silently reshuffle the split.
func selectionKey(seed uint64, rel string) uint64 {
	h := fnv.New64a()
	_, _ = fmt.Fprintf(h, "%d|%s", seed, rel)
	return h.Sum64()
}

// testCount is the whole-percentage ceiling of §3.2: 6 069 per class becomes 2 428 test + 3 641 train.
func testCount(total int, trainFraction float64) int {
	if total == 0 {
		return 0
	}
	testPct := math.Round((1 - trainFraction) * 100)
	return int(math.Ceil(float64(total) * testPct / 100))
}

// Plan assigns every sample to train or test. The selection is per class, so every class contributes to
// both sides; if a class has fewer than two images the caller gets a warning (a 1-image class cannot be
// split) and the image lands in the training set.
func Plan(samples []Sample, cfg *config.Config) (train, test []Sample) {
	seed := uint64(cfg.Split.Seed)
	byClass := map[string][]Sample{}
	for _, s := range samples {
		byClass[s.Class] = append(byClass[s.Class], s)
	}
	for _, class := range sortedKeys(byClass) {
		list := byClass[class]
		n := testCount(len(list), cfg.Split.TrainFraction)
		if n > 0 && len(list) > 1 {
			// Rank by hash and take the first n — stable no matter what other classes exist.
			ranked := append([]Sample(nil), list...)
			sort.SliceStable(ranked, func(i, j int) bool {
				ki, kj := selectionKey(seed, ranked[i].Rel), selectionKey(seed, ranked[j].Rel)
				if ki != kj {
					return ki < kj
				}
				return ranked[i].Rel < ranked[j].Rel
			})
			test = append(test, ranked[:n]...)
			trainSet := map[string]bool{}
			for _, s := range ranked[:n] {
				trainSet[s.Rel] = true
			}
			for _, s := range list {
				if !trainSet[s.Rel] {
					train = append(train, s)
				}
			}
		} else {
			train = append(train, list...)
		}
	}
	byRel := func(a, b Sample) int {
		if c := strings.Compare(a.Class, b.Class); c != 0 {
			return c
		}
		return strings.Compare(a.Rel, b.Rel)
	}
	slices.SortFunc(train, byRel)
	slices.SortFunc(test, byRel)
	return train, test
}

func sortedKeys[V any](m map[string]V) []string {
	out := make([]string, 0, len(m))
	for k := range m {
		out = append(out, k)
	}
	sort.Strings(out)
	return out
}

// Options configures Run.
type Options struct {
	Config *config.Config

	// Marker is the folder name that marks real photographs; "" means DefaultMarker.
	Marker string

	Force  bool // overwrite an existing output tree
	DryRun bool // discover + validate + plan, write nothing
	Copy   bool // actually copy the files

	// OnProgress gets ("decode"|"copy", done, total) for progress lines.
	OnProgress func(stage string, done, total int)
}

// Run performs §3.2 steps 1–7 and returns the report the CLI prints and writes.
func Run(ctx context.Context, opt Options) (*Report, error) {
	cfg := opt.Config
	if cfg == nil {
		return nil, errors.New("split: no config")
	}
	if opt.Marker == "" {
		opt.Marker = DefaultMarker
	}
	if cfg.Split.Strategy != config.SplitClassStratified {
		// The config accepts domain-holdout as a plan (SPEC.md §5, §11 M7), but only the stratified split
		// is implemented — say so instead of quietly doing something else.
		return nil, fmt.Errorf("split.strategy %q is not implemented yet, only %q",
			cfg.Split.Strategy, config.SplitClassStratified)
	}
	root := cfg.ImagesDir()
	if fi, err := os.Stat(root); err != nil {
		return nil, fmt.Errorf("images directory %s: %w (set paths.images in %s)", root, err, cfg.Source)
	} else if !fi.IsDir() {
		return nil, fmt.Errorf("%s is not a directory", root)
	}

	rep := &Report{Root: root, DryRun: opt.DryRun, Workers: max(cfg.Inference.Workers, 1)}

	// 1+2. discover, then decode everything.
	// A previous output tree that lives inside the images root must not be mistaken for labels.
	var skip []string
	for _, dir := range []string{cfg.OutputDir(), cfg.TrainingDataDir(), cfg.ClassifiedDataDir(), cfg.ModelDir()} {
		if rel, ok := relUnder(root, dir); ok {
			skip = append(skip, rel)
			rep.Warnings = append(rep.Warnings, fmt.Sprintf(
				"%s lives inside the image tree and is skipped while scanning", filepath.Join(root, rel)))
			break
		}
	}
	samples, classes, ignored, warnings, err := Discover(Discovery{Root: root, Marker: opt.Marker, Skip: skip})
	if err != nil {
		return nil, fmt.Errorf("scanning %s: %w", root, err)
	}
	if len(samples) == 0 {
		return nil, fmt.Errorf("no .bmp/.jpg/.png files found under %s", root)
	}
	rep.Classes, rep.Ignored, rep.Warnings = classes, ignored, warnings
	rep.Strategy, rep.Fraction, rep.Seed = cfg.Split.Strategy, cfg.Split.TrainFraction, cfg.Split.Seed
	if len(ignored) > 0 {
		rep.Warnings = append(rep.Warnings, fmt.Sprintf("%d file(s) ignored: extension not in %v", len(ignored), imagex.Extensions))
	}

	// The class list is only known after the scan, so the config is re-validated against it here: this is
	// where "six folders but architecture.output_neurons: 5" is caught before any work is wasted.
	if err := cfg.Validate(classes); err != nil {
		return nil, err
	}

	// Refuse to clobber an existing tree before spending 45 s decoding: --force has to be a deliberate
	// decision, not something the user discovers after the work is gone.
	if !opt.DryRun && !opt.Force {
		for _, d := range []string{cfg.TrainingDataDir(), cfg.ClassifiedDataDir()} {
			if existing, err := countFiles(d); err == nil && existing > 0 {
				return rep, fmt.Errorf("%s already holds %d file(s); pass --force to rebuild the split", d, existing)
			}
		}
	}

	check := Checker{Root: root, Options: imagex.OptionsFrom(cfg.Image), Workers: rep.Workers}
	if opt.OnProgress != nil {
		check.OnProgress = func(done, total int) { opt.OnProgress("decode", done, total) }
	}
	res := check.CheckAll(ctx, samples)
	rep.DecodeSecs = res.Elapsed
	rep.Undecodable = res.Undecodable
	rep.Samples = res.OK
	if len(res.Undecodable) > 0 {
		rep.Warnings = append(rep.Warnings, fmt.Sprintf("%d file(s) could not be decoded and were left out of both splits — see %s",
			len(res.Undecodable), filepath.Join(cfg.OutputDir(), "undecodable.csv")))
	}

	// 3+5. stratified 60/40.
	rep.Train, rep.Test = Plan(rep.Samples, cfg)
	rep.Counts = tally(classes, rep.Train, rep.Test, res.Undecodable)
	if err := verifyCounts(rep); err != nil {
		return rep, err
	}
	if opt.DryRun {
		return rep, nil
	}

	// 6. copy.
	training, classified := cfg.TrainingDataDir(), cfg.ClassifiedDataDir()
	if opt.Copy {
		// A rebuild has to be a rebuild: a file the previous split put in training-data but this split
		// assigns to the test set would otherwise sit in *both* trees and leak the label into training.
		// So --force empties the two trees first; how much was thrown away stays in the report.
		for _, d := range []string{training, classified} {
			n, err := countFiles(d)
			if err == nil && n > 0 {
				rep.Stale = append(rep.Stale, staleCount{Dir: d, Count: n})
			}
			if err := os.RemoveAll(d); err != nil {
				return rep, fmt.Errorf("clearing %s: %w", d, err)
			}
		}
		start := time.Now()
		if err := copyAll(ctx, root, training, classified, rep.Train, rep.Test, rep.Workers, opt.OnProgress); err != nil {
			return rep, err
		}
		rep.CopySecs = time.Since(start)
	}

	// 7. reports.
	if err := writeReports(cfg, rep); err != nil {
		return rep, err
	}
	return rep, nil
}

// verifyCounts is §3.2's only hard failure: a class must appear on both sides.
func verifyCounts(rep *Report) error {
	var dead []string
	for _, c := range rep.Counts {
		if c.Total == 0 {
			dead = append(dead, fmt.Sprintf("%s: no decodable image at all", c.Class))
			continue
		}
		if c.Train == 0 {
			dead = append(dead, fmt.Sprintf("%s: no training image left", c.Class))
		}
		if c.Test == 0 {
			dead = append(dead, fmt.Sprintf("%s: no image left to classify", c.Class))
		}
	}
	if len(dead) > 0 {
		return fmt.Errorf("the split would not work: %s", strings.Join(dead, "; "))
	}
	return nil
}

func tally(classes []string, train, test []Sample, bad []Undecodable) []Counts {
	rows := make(map[string]*Counts, len(classes))
	for _, c := range classes {
		rows[c] = &Counts{Class: c}
	}
	add := func(s Sample, side string) {
		r, ok := rows[s.Class]
		if !ok {
			r = &Counts{Class: s.Class}
			rows[s.Class] = r
		}
		r.Total++
		switch side {
		case Train:
			r.Train++
		case Test:
			r.Test++
		}
		if s.Domain == DomainPhoto {
			r.Photo++
			if side == Train {
				r.PhotoTrain++
			} else {
				r.PhotoTest++
			}
		}
	}
	for _, s := range train {
		add(s, Train)
	}
	for _, s := range test {
		add(s, Test)
	}
	for _, u := range bad {
		if r, ok := rows[u.Class]; ok {
			r.Undecodable++
		}
	}
	out := make([]Counts, 0, len(rows))
	for _, c := range sortedKeys(rows) {
		out = append(out, *rows[c])
	}
	return out
}

// --- copying -----------------------------------------------------------------------------------------

func countFiles(dir string) (int, error) {
	var n int
	err := filepath.WalkDir(dir, func(p string, d fs.DirEntry, err error) error {
		if err != nil {
			return nil
		}
		if !d.IsDir() {
			n++
		}
		return nil
	})
	return n, err
}

// copyAll mirrors the relative paths into the two output trees with a small worker pool. Files are copied,
// never moved: assets/ must stay untouched (§3.2).
func copyAll(ctx context.Context, root, training, classified string, train, test []Sample, workers int,
	onProgress func(stage string, done, total int)) error {

	type job struct {
		src, dst string
	}
	var jobs []job
	for _, s := range train {
		jobs = append(jobs, job{s.Path(root), filepath.Join(training, filepath.FromSlash(s.Rel))})
	}
	for _, s := range test {
		jobs = append(jobs, job{s.Path(root), filepath.Join(classified, filepath.FromSlash(s.Rel))})
	}

	var (
		ch   = make(chan job)
		done = make(chan int, len(jobs))
		wg   sync.WaitGroup
		dirs sync.Map // created directories, ~163 of them
		fErr error
		mu   sync.Mutex
	)
	worker := func() {
		defer wg.Done()
		buf := make([]byte, 256*1024)
		for j := range ch {
			dir := filepath.Dir(j.dst)
			if _, ok := dirs.Load(dir); !ok {
				if err := os.MkdirAll(dir, 0o755); err != nil {
					mu.Lock()
					if fErr == nil {
						fErr = err
					}
					mu.Unlock()
					return
				}
				dirs.Store(dir, true)
			}
			if err := copyFile(j.src, j.dst, buf); err != nil {
				mu.Lock()
				if fErr == nil {
					fErr = err
				}
				mu.Unlock()
				return
			}
			done <- 1
		}
	}
	for w := 0; w < workers; w++ {
		wg.Add(1)
		go worker()
	}
	go func() {
		defer close(ch)
		for _, j := range jobs {
			select {
			case ch <- j:
			case <-ctx.Done():
				return
			}
		}
	}()
	go func() { wg.Wait(); close(done) }()

	copied := 0
	for range done {
		copied++
		if onProgress != nil && (copied%2000 == 0 || copied == len(jobs)) {
			onProgress("copy", copied, len(jobs))
		}
	}
	if fErr != nil {
		return fmt.Errorf("copying into %s / %s: %w", training, classified, fErr)
	}
	return ctx.Err()
}

func copyFile(src, dst string, buf []byte) error {
	in, err := os.Open(src)
	if err != nil {
		return err
	}
	defer in.Close()
	tmp := dst + ".tmp"
	out, err := os.OpenFile(tmp, os.O_WRONLY|os.O_CREATE|os.O_TRUNC, 0o644)
	if err != nil {
		return err
	}
	if _, err := io.CopyBuffer(out, in, buf); err != nil {
		out.Close()
		os.Remove(tmp)
		return fmt.Errorf("copy %s: %w", src, err)
	}
	if err := out.Close(); err != nil {
		os.Remove(tmp)
		return err
	}
	return os.Rename(tmp, dst)
}

// --- reports -----------------------------------------------------------------------------------------

func writeReports(cfg *config.Config, rep *Report) error {
	out := cfg.OutputDir()
	if err := os.MkdirAll(out, 0o755); err != nil {
		return err
	}
	classesPath := filepath.Join(out, "classes.txt")
	if err := os.WriteFile(classesPath, []byte(strings.Join(rep.Classes, "\n")+"\n"), 0o644); err != nil {
		return err
	}
	if err := writeManifest(filepath.Join(out, "split-manifest.csv"), rep); err != nil {
		return err
	}
	if err := os.WriteFile(filepath.Join(out, "split-report.txt"), []byte(rep.Text()), 0o644); err != nil {
		return err
	}
	if err := writeDecodeReport(filepath.Join(out, "decode-report.txt"), rep); err != nil {
		return err
	}
	// undecodable.csv is written even when empty, so a script can always read it.
	f, err := os.Create(filepath.Join(out, "undecodable.csv"))
	if err != nil {
		return err
	}
	defer f.Close()
	w := csv.NewWriter(f)
	if err := w.Write([]string{"rel", "domain", "error"}); err != nil {
		return err
	}
	for _, u := range rep.Undecodable {
		if err := w.Write([]string{u.Rel, u.Domain, u.Reason}); err != nil {
			return err
		}
	}
	w.Flush()
	return w.Error()
}

func writeManifest(p string, rep *Report) error {
	f, err := os.Create(p)
	if err != nil {
		return err
	}
	defer f.Close()
	w := csv.NewWriter(f)
	header := []string{"rel", "class", "domain", "split"}
	if err := w.Write(header); err != nil {
		return err
	}
	emit := func(list []Sample, side string) error {
		for _, s := range list {
			if err := w.Write([]string{s.Rel, s.Class, s.Domain, side}); err != nil {
				return err
			}
		}
		return nil
	}
	if err := emit(rep.Train, Train); err != nil {
		return err
	}
	if err := emit(rep.Test, Test); err != nil {
		return err
	}
	w.Flush()
	return w.Error()
}

func writeDecodeReport(p string, rep *Report) error {
	var b strings.Builder
	fmt.Fprintf(&b, "decode report — %s\n\n", rep.Root)
	fmt.Fprintf(&b, "discovered:   %d image file(s)\n", len(rep.Samples)+len(rep.Undecodable))
	fmt.Fprintf(&b, "decodable:    %d\n", len(rep.Samples))
	fmt.Fprintf(&b, "undecodable:  %d\n", len(rep.Undecodable))
	fmt.Fprintf(&b, "ignored:      %d (extension not in %v)\n", len(rep.Ignored), imagex.Extensions)
	fmt.Fprintf(&b, "workers:      %d\n", rep.Workers)
	fmt.Fprintf(&b, "took:         %s (%.0f images/sec)\n", rep.DecodeSecs.Round(time.Millisecond),
		float64(len(rep.Samples)+len(rep.Undecodable))/math.Max(rep.DecodeSecs.Seconds(), 1e-9))
	if len(rep.Undecodable) > 0 {
		b.WriteString("\nundecodable files (also in undecodable.csv):\n")
		for _, u := range rep.Undecodable {
			fmt.Fprintf(&b, "  %s [%s]: %s\n", u.Rel, u.Domain, u.Reason)
		}
	}
	if len(rep.Ignored) > 0 {
		b.WriteString("\nignored files:\n")
		for _, r := range rep.Ignored {
			fmt.Fprintf(&b, "  %s\n", r)
		}
	}
	return os.WriteFile(p, []byte(b.String()), 0o644)
}

// Text renders the human-readable split report (§3.2: per class and per domain).
func (r *Report) Text() string {
	var b strings.Builder
	train, test, total := len(r.Train), len(r.Test), len(r.Samples)
	fmt.Fprintf(&b, "split report — %s\n\n", r.Root)
	fmt.Fprintf(&b, "strategy:        %s\n", r.Strategy)
	fmt.Fprintf(&b, "train_fraction:  %v (seed %d)\n", r.Fraction, r.Seed)
	fmt.Fprintf(&b, "classes:         %d (%s)\n", len(r.Classes), strings.Join(r.Classes, ", "))
	fmt.Fprintf(&b, "decodable:       %d images\n", total)
	if len(r.Stale) > 0 {
		parts := make([]string, 0, len(r.Stale))
		for _, s := range r.Stale {
			parts = append(parts, fmt.Sprintf("%d in %s", s.Count, s.Dir))
		}
		fmt.Fprintf(&b, "rebuilt:         removed %s first (--force)\n", strings.Join(parts, "; "))
	}
	fmt.Fprintf(&b, "training:        %d (%.1f%%)\n", train, pct(train, total))
	fmt.Fprintf(&b, "to be classified: %d (%.1f%%)\n", test, pct(test, total))
	if len(r.Undecodable) > 0 {
		fmt.Fprintf(&b, "undecodable:     %d (excluded from both)\n", len(r.Undecodable))
	}
	if len(r.Ignored) > 0 {
		fmt.Fprintf(&b, "ignored:         %d (unknown extension)\n", len(r.Ignored))
	}
	b.WriteString("\nper class (train / test, and the real-photo share of each):\n")
	fmt.Fprintf(&b, "  %-24s %8s %8s %8s   %s\n", "class", "train", "test", "total", "photos train/test")
	for _, c := range r.Counts {
		fmt.Fprintf(&b, "  %-24s %8d %8d %8d   %d/%d\n", c.Class, c.Train, c.Test, c.Total, c.PhotoTrain, c.PhotoTest)
	}
	var pt, ptt, ph int
	for _, c := range r.Counts {
		pt += c.PhotoTrain
		ptt += c.PhotoTest
		ph += c.Photo
	}
	fmt.Fprintf(&b, "\nreal photos: %d training, %d to be classified (the rest is rendered crops)\n", pt, ptt)
	fmt.Fprintf(&b, "decode pass: %s · copy: %s\n", r.DecodeSecs.Round(time.Millisecond), r.CopySecs.Round(time.Millisecond))
	return b.String()
}

// relUnder returns rel when dir sits inside root, and reports false otherwise.
func relUnder(root, dir string) (string, bool) {
	rel, err := filepath.Rel(filepath.Clean(root), filepath.Clean(dir))
	if err != nil || rel == "." || rel == "" || strings.HasPrefix(rel, "..") {
		return "", false
	}
	return filepath.ToSlash(rel), true
}

func pct(part, total int) float64 {
	if total == 0 {
		return 0
	}
	return 100 * float64(part) / float64(total)
}
