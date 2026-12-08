// Package report turns a modelx.Classification into the files --classify promises (§3.4 of SPEC.md):
// classify.log, evaluation.txt and skipped-images.log. The same summary text the console prints is what
// evaluation.txt holds, so a teammate pasting a run and a teammate reading the output directory are looking
// at the same numbers.
package report

import (
	"encoding/csv"
	"encoding/json"
	"fmt"
	"io"
	"math"
	"os"
	"path/filepath"
	"sort"
	"strconv"
	"strings"
	"time"

	"mlp-gomlx/config"
	"mlp-gomlx/modelx"
	"mlp-gomlx/split"
)

// Options carries what the summary should say about the run itself, none of which is a measurement over
// the images.
type Options struct {
	ConfigPath string
	TrainedDir string   // the directory --train wrote
	LoadedDir  string   // the checkpoint directory actually loaded (output/model/best, usually)
	Checkpoint string   // the checkpoint file that was loaded
	Guard      []string // the fingerprint lines, e.g. `config: … (matches …)` or the mismatch warning
	Labels     []string
	Started    time.Time
	Limit      int
	Backend    string
}

// Summary renders the block §3.4 step 5 promises: headline, per class, per domain, the confusion matrix,
// the worst confusions, skipped images, and timings.
func Summary(o Options, cls *modelx.Classification, cfg *config.Config) string {
	var b strings.Builder
	fmt.Fprintf(&b, "model:   %s · %s\n", o.LoadedDir, o.Checkpoint)
	for _, line := range o.Guard {
		fmt.Fprintf(&b, "%s\n", line)
	}
	if len(o.Labels) > 0 {
		fmt.Fprintf(&b, "labels:  %s\n", strings.Join(o.Labels, " | "))
	}
	if !o.Started.IsZero() {
		fmt.Fprintf(&b, "started: %s\n", o.Started.Format(time.RFC3339))
	}
	b.WriteByte('\n')

	if cls.Total == 0 {
		b.WriteString("success rate: no image could be decoded\n")
	} else {
		fmt.Fprintf(&b, "success rate: %s/%s = %.2f%%\n",
			human(cls.Correct), human(cls.Total), 100*cls.Rate())
	}
	if cls.Limit > 0 {
		fmt.Fprintf(&b, "            (--limit %d: only part of the tree was scored)\n", cls.Limit)
	}
	b.WriteByte('\n')

	// Per class, in label order — the order classes.txt fixes, not alphabetical-by-accident (§2).
	b.WriteString("per class:\n")
	width := 4
	for _, c := range cls.Classes {
		width = max(width, len([]rune(c)))
	}
	for _, c := range cls.Classes {
		t := cls.ByClass[c]
		fmt.Fprintf(&b, "  %-*s %7s/%-7s %5.1f%%\n", width, c, human(t.Correct), human(t.Total), 100*t.Rate())
	}

	// Per domain, because a synthetic-crop average would otherwise hide the photographs (§2).
	b.WriteString("per domain:\n")
	for _, d := range []string{split.DomainSynthetic, split.DomainPhoto} {
		t, ok := cls.ByDomain[d]
		if !ok {
			continue
		}
		fmt.Fprintf(&b, "  %-*s %7s/%-7s %5.1f%%\n", 21, domainLabel(d), human(t.Correct), human(t.Total), 100*t.Rate())
	}
	if len(cls.ByDomain) > 1 {
		b.WriteString("  (the headline is the mix of both domains — the two are not comparable, SPEC.md §2)\n")
	}

	b.WriteString(confusionTable(cls))

	if worst := cls.WorstConfusions(10); len(worst) > 0 {
		fmt.Fprintf(&b, "\nworst 10 confusions: %s\n", strings.Join(worst, ", "))
	}

	if n := len(cls.Skipped); n > 0 {
		fmt.Fprintf(&b, "\nskipped images: %d → output/skipped-images.log\n", n)
	} else {
		b.WriteString("\nskipped images: 0\n")
	}

	fmt.Fprintf(&b, "timing:  decode %.1fs · inference %.1fs · total %.1fs\n",
		cls.DecodeSecs.Seconds(), cls.InferSecs.Seconds(), cls.TotalSecs.Seconds())
	if o.Backend != "" {
		fmt.Fprintf(&b, "backend: %s · image %dx%dx%d · batch %d · workers %d\n",
			o.Backend, cfg.Image.Width, cfg.Image.Height, cfg.Image.Channels,
			cfg.Inference.BatchSize, cfg.Inference.Workers)
	}
	return b.String()
}

// confusionTable renders rows=expected, cols=predicted. The column headers are the label indices, because
// six German class names do not fit across a console; the row labels carry the names, in classes.txt order.
func confusionTable(cls *modelx.Classification) string {
	var b strings.Builder
	n := len(cls.Classes)
	width := 4
	for _, c := range cls.Classes {
		width = max(width, len([]rune(c)))
	}
	b.WriteString("\nconfusion matrix (rows=expected, cols=predicted; labels in classes.txt order):\n")
	b.WriteString(strings.Repeat(" ", width+2))
	for i := 0; i < n; i++ {
		fmt.Fprintf(&b, "%7d", i)
	}
	b.WriteString("   total\n")
	for e := 0; e < n; e++ {
		fmt.Fprintf(&b, "%-*s  ", width, cls.Classes[e])
		row := cls.Confusion[e]
		var total int
		for p := 0; p < n; p++ {
			count := 0
			if p < len(row) {
				count = row[p]
			}
			total += count
			fmt.Fprintf(&b, "%7s", human(count))
		}
		fmt.Fprintf(&b, "%8s\n", human(total))
	}
	return b.String()
}

// domainLabel names a domain the way the SPEC sample does.
func domainLabel(d string) string {
	switch d {
	case split.DomainPhoto:
		return "real photos"
	case split.DomainSynthetic:
		return "synthetic (bmp crops)"
	default:
		return d
	}
}

// floatList renders the softmax vector for classify.log; 4 decimals is enough to spot a 0.51-vs-0.49 call
// without tripling the file size.
func floatList(in []float32) []string {
	out := make([]string, len(in))
	for i, v := range in {
		out[i] = strconv.FormatFloat(float64(v), 'f', 4, 32)
	}
	return out
}

// human prints 14568 as "14 568" — the separator the SPEC transcripts use, which makes the columns of a
// 6×6 matrix readable without monospace gymnastics.
func human(n int) string {
	s := strconv.Itoa(n)
	if n < 0 {
		return s
	}
	var out []byte
	for i, c := range []byte(s) {
		if i > 0 && (len(s)-i)%3 == 0 {
			out = append(out, ' ')
		}
		out = append(out, c)
	}
	return string(out)
}

// Files writes the three files §3.4 lists. classify.log and skipped-images.log are CSV with a header, so
// the German folder names and any comma in a path survive round-tripping.
func Files(dir string, cls *modelx.Classification, summary string) error {
	if err := os.MkdirAll(dir, 0o755); err != nil {
		return err
	}
	if err := writeFile(filepath.Join(dir, "evaluation.txt"), strings.NewReader(summary)); err != nil {
		return err
	}

	predictions, err := os.Create(filepath.Join(dir, "classify.log"))
	if err != nil {
		return err
	}
	defer predictions.Close()
	w := csv.NewWriter(predictions)
	header := []string{"image", "domain", "expected", "predicted", "correct", "confidence", "probs"}
	if err := w.Write(header); err != nil {
		return err
	}
	for _, row := range cls.Rows {
		// probs is quoted by encoding/csv, so a reviewer can grep the row and read the six scores without
		// the file stopping being valid CSV (§3.4 step 4).
		probs := strings.Join(floatList(row.Probs), ",")
		rec := []string{
			row.Rel,
			row.Domain,
			row.Class,
			cls.Classes[row.Predicted],
			strconv.FormatBool(row.Correct),
			strconv.FormatFloat(float64(row.Confidence), 'f', 4, 32),
			probs,
		}
		if err := w.Write(rec); err != nil {
			return err
		}
	}
	w.Flush()
	if err := w.Error(); err != nil {
		return err
	}
	if err := predictions.Close(); err != nil {
		return err
	}

	skipped, err := os.Create(filepath.Join(dir, "skipped-images.log"))
	if err != nil {
		return err
	}
	defer skipped.Close()
	sw := csv.NewWriter(skipped)
	if err := sw.Write([]string{"image", "expected", "domain", "stage", "error"}); err != nil {
		return err
	}
	for _, s := range cls.Skipped {
		if err := sw.Write([]string{s.Rel, s.Class, s.Domain, s.Stage, s.Err.Error()}); err != nil {
			return err
		}
	}
	sw.Flush()
	if err := sw.Error(); err != nil {
		return err
	}
	return skipped.Close()
}

// writeFile is os.WriteFile for a stream, so evaluation.txt does not need the summary in memory twice.
func writeFile(path string, r io.Reader) error {
	f, err := os.Create(path)
	if err != nil {
		return err
	}
	defer f.Close()
	if _, err := io.Copy(f, r); err != nil {
		return err
	}
	return f.Close()
}

// JSON is the --json export (§3.4): the same numbers as evaluation.txt in a form a script can diff against
// the previous run, which is how an ablation table gets written without anyone re-reading a transcript.
func JSON(path string, cls *modelx.Classification, o Options) error {
	type bucket struct {
		Label    string  `json:"label"`
		Correct  int     `json:"correct"`
		Total    int     `json:"total"`
		Accuracy float64 `json:"accuracy"`
	}
	pack := func(m map[string]modelx.Tally) []bucket {
		out := make([]bucket, 0, len(m))
		for label, t := range m {
			out = append(out, bucket{label, t.Correct, t.Total, round4(t.Rate())})
		}
		sort.Slice(out, func(i, j int) bool { return out[i].Label < out[j].Label })
		return out
	}
	doc := struct {
		SuccessRate float64            `json:"success_rate"`
		Correct     int                `json:"correct"`
		Total       int                `json:"total"`
		Skipped     int                `json:"skipped"`
		Limit       int                `json:"limit,omitempty"`
		ModelDir    string             `json:"model_dir"`
		Checkpoint  string             `json:"checkpoint"`
		Config      string             `json:"config"`
		Labels      []string           `json:"labels"`
		PerClass    []bucket           `json:"per_class"`
		PerDomain   []bucket           `json:"per_domain"`
		Confusion   [][]int            `json:"confusion_matrix"`
		Timing      map[string]float64 `json:"timing_seconds"`
	}{
		SuccessRate: round4(cls.Rate()),
		Correct:     cls.Correct,
		Total:       cls.Total,
		Skipped:     len(cls.Skipped),
		Limit:       cls.Limit,
		ModelDir:    cls.ModelDir,
		Checkpoint:  cls.Checkpoint,
		Config:      o.ConfigPath,
		Labels:      cls.Classes,
		PerClass:    pack(cls.ByClass),
		PerDomain:   pack(cls.ByDomain),
		Confusion:   cls.Confusion,
		Timing: map[string]float64{
			"decode":    round4(cls.DecodeSecs.Seconds()),
			"inference": round4(cls.InferSecs.Seconds()),
			"total":     round4(cls.TotalSecs.Seconds()),
		},
	}
	data, err := json.MarshalIndent(doc, "", "  ")
	if err != nil {
		return err
	}
	if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
		return err
	}
	return os.WriteFile(path, append(data, '\n'), 0o644)
}

func round4(v float64) float64 { return math.Round(v*10000) / 10000 }
