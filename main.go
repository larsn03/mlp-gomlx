// Command mlp classifies German traffic signs with a small MLP built on GoMLX.
//
//	./mlp --split-data   copy assets/images/ into output/training-data + output/to-be-classified-data (60/40)
//	./mlp --train        train the network described by config/network.yaml on the training split
//	./mlp --classify     classify the to-be-classified split and report the success rate
//
// There are deliberately no architecture flags: config/network.yaml is the only place activation, hidden
// layers, learning-rate schedule and image normalisation are set, and --classify refuses to score a
// checkpoint whose stored config fingerprint disagrees (SPEC.md §5.1, §5.3).
package main

import (
	"context"
	"errors"
	"flag"
	"fmt"
	"os"
	"os/signal"
	"path/filepath"
	"strconv"
	"strings"
	"syscall"

	"mlp-gomlx/config"
	"mlp-gomlx/split"
)

// Exit codes (§3.6). Anything else would make a script's `if [ $? -ne 0 ]` useless.
const (
	exitOK       = 0
	exitFailed   = 1 // the command ran but its guard or its own check failed
	exitBadUsage = 2 // bad flag, unreadable or invalid config
)

func main() { os.Exit(run(os.Args[1:])) }

func run(args []string) int {
	if len(args) == 0 {
		fmt.Fprint(os.Stderr, usage)
		return exitBadUsage
	}
	switch normalizeCommand(args[0]) {
	case "help":
		fmt.Print(usage)
		fmt.Print(flagHelpSuffix)
		return exitOK
	case "version":
		fmt.Println(versionLine())
		return exitOK
	case "split":
		return cmdSplitData(args[1:])
	case "train":
		return cmdTrain(args[1:])
	case "classify":
		return cmdClassify(args[1:])
	default:
		fmt.Fprintf(os.Stderr, "mlp: unknown command %q\n\n%s", args[0], usage)
		return exitBadUsage
	}
}

// normalizeCommand accepts --split-data, split-data and split; the README uses the dashed form.
func normalizeCommand(s string) string {
	s = strings.TrimPrefix(strings.TrimPrefix(s, "--"), "-")
	switch strings.ToLower(s) {
	case "help", "h", "?":
		return "help"
	case "version", "v":
		return "version"
	case "split-data", "split":
		return "split"
	case "train":
		return "train"
	case "classify", "evaluate", "eval":
		return "classify"
	}
	return ""
}

const usage = `mlp — GoMLX traffic-sign classifier

Usage:
  ./mlp --split-data   [--config F] [--force] [--dry-run]
  ./mlp --train        [--config F] [--model-dir D] [--resume]
  ./mlp --classify     [--config F] [--model-dir D] [--limit N] [--out F] [--force]
  ./mlp --help | --version

Files and directories (paths.* in the config):
  assets/images/<Class>/...          labelled input; the folder name IS the label
  output/training-data/...           60% training split (copy, relative paths preserved)
  output/to-be-classified-data/...   40% evaluation split
  output/model/                      GoMLX checkpoint + the config that produced it
  output/classes.txt, split-manifest.csv, split-report.txt, decode-report.txt, undecodable.csv
  output/train.log, classify.log, skipped-images.log, evaluation.txt

There are no --activation, --hidden, --lr or --epochs flags on purpose: config/network.yaml describes the
model, and --classify checks the checkpoint against that config before it prints a single number.
`

const flagHelpSuffix = `Flags
  --config F      config file (default config/network.yaml)
  --force         --split-data: rebuild an existing output tree · --classify: ignore the config guard
  --dry-run       --split-data: plan and validate, write nothing
  --model-dir D   checkpoint directory (default paths.model)
  --resume        --train: continue from the latest checkpoint in the model dir
  --limit N       --classify: only the first N images (0 = all)
  --out F         --classify: evaluation file to write instead of output/evaluation.txt

Exit codes
  0  the command did what it was told
  1  guard or acceptance failed: config drift, a class with no images, unreadable output tree
  2  bad usage: unknown flag or command, missing/invalid config
`

// --- --split-data ------------------------------------------------------------------------------------

func cmdSplitData(args []string) int {
	fs := newFlagSet("split-data")
	configPath := fs.String("config", config.DefaultPath, "config file")
	force := fs.Bool("force", false, "rebuild the output tree even if it already holds files")
	dryRun := fs.Bool("dry-run", false, "discover, decode and plan, but write nothing")
	marker := fs.String("domain-marker", split.DefaultMarker,
		"folder name whose images are real photographs rather than rendered crops")
	if !parseFlags(fs, args) {
		return exitBadUsage
	}

	// The class list comes from the folder names, so the config is loaded without it and re-validated
	// after the scan (§2).
	cfg, err := config.Load(*configPath, nil)
	if err != nil {
		// A config error is exit 2 (§3.6): the program did not get as far as doing anything.
		fmt.Fprintf(os.Stderr, "mlp: %v\n", err)
		return exitBadUsage
	}
	fmt.Println(versionLine())
	fmt.Println("config:", cfg.String())

	ctx, stop := signalContext()
	defer stop()

	printer := newProgressPrinter()
	rep, err := split.Run(ctx, split.Options{
		Config:     cfg,
		Marker:     *marker,
		Force:      *force,
		DryRun:     *dryRun,
		Copy:       true,
		OnProgress: printer.handle,
	})
	printer.finish()
	if err != nil {
		// A half-filled report is worse than none: print what is known and stop.
		if rep != nil {
			for _, w := range rep.Warnings {
				fmt.Fprintf(os.Stderr, "warning: %s\n", w)
			}
		}
		return fail(err)
	}
	fmt.Print("\n" + rep.Text())
	for _, w := range rep.Warnings {
		fmt.Fprintf(os.Stderr, "warning: %s\n", w)
	}
	if rep.DryRun {
		fmt.Printf("\n--dry-run: nothing written. Re-run without --dry-run to create:\n  %s\n  %s\n  %s\n",
			cfg.TrainingDataDir(), cfg.ClassifiedDataDir(), cfg.OutputDir())
		return exitOK
	}
	wrote := []string{
		cfg.TrainingDataDir() + "/",
		cfg.ClassifiedDataDir() + "/",
		filepath.Join(cfg.OutputDir(), "classes.txt"),
		filepath.Join(cfg.OutputDir(), "split-manifest.csv"),
		filepath.Join(cfg.OutputDir(), "split-report.txt"),
		filepath.Join(cfg.OutputDir(), "decode-report.txt"),
		filepath.Join(cfg.OutputDir(), "undecodable.csv"),
	}
	fmt.Printf("\nwrote:\n  %s\n", strings.Join(wrote, "\n  "))
	return exitOK
}

// --- --train / --classify (milestones M4 and M5) ------------------------------------------------------

func cmdTrain(args []string) int {
	fs := newFlagSet("train")
	configPath := fs.String("config", config.DefaultPath, "config file")
	modelDir := fs.String("model-dir", "", "model directory (default paths.model)")
	resume := fs.Bool("resume", false, "continue from the latest checkpoint")
	if !parseFlags(fs, args) {
		return exitBadUsage
	}
	cfg, err := config.Load(*configPath, nil)
	if err != nil {
		fmt.Fprintf(os.Stderr, "mlp: %v\n", err)
		return exitBadUsage
	}
	_ = modelDir
	_ = resume
	fmt.Println(versionLine())
	fmt.Println("config:", cfg.String())
	fmt.Fprintln(os.Stderr, "mlp --train: not implemented yet — milestone M4 of SPEC.md §11")
	return exitBadUsage
}

func cmdClassify(args []string) int {
	fs := newFlagSet("classify")
	configPath := fs.String("config", config.DefaultPath, "config file")
	modelDir := fs.String("model-dir", "", "model directory (default paths.model)")
	limit := fs.Int("limit", 0, "classify only the first N images (0 = all)")
	out := fs.String("out", "", "write the evaluation here instead of output/evaluation.txt")
	force := fs.Bool("force", false, "score anyway even if the config no longer matches the checkpoint")
	if !parseFlags(fs, args) {
		return exitBadUsage
	}
	cfg, err := config.Load(*configPath, nil)
	if err != nil {
		fmt.Fprintf(os.Stderr, "mlp: %v\n", err)
		return exitBadUsage
	}
	_ = modelDir
	_ = limit
	_ = out
	_ = force
	fmt.Println(versionLine())
	fmt.Println("config:", cfg.String())
	fmt.Fprintln(os.Stderr, "mlp --classify: not implemented yet — milestone M5 of SPEC.md §11")
	return exitBadUsage
}

// --- small CLI helpers -------------------------------------------------------------------------------

func newFlagSet(name string) *flag.FlagSet {
	fs := flag.NewFlagSet(name, flag.ContinueOnError)
	fs.SetOutput(os.Stderr)
	fs.Usage = func() {
		fmt.Fprintf(os.Stderr, "mlp %s [flags]\n\n", name)
		fs.PrintDefaults()
		fmt.Fprint(os.Stderr, "\nRun ./mlp --help for the whole picture.\n")
	}
	return fs
}

// parseFlags reports whether parsing succeeded; on failure flag has already printed the reason.
func parseFlags(fs *flag.FlagSet, args []string) bool {
	if err := fs.Parse(args); err != nil {
		if errors.Is(err, flag.ErrHelp) {
			return false
		}
		return false
	}
	if fs.NArg() > 0 {
		fmt.Fprintf(os.Stderr, "mlp %s: unexpected argument %q\n", fs.Name(), fs.Arg(0))
		fs.Usage()
		return false
	}
	return true
}

// fail prints a one-line error and returns exit 1: the command ran and its own guard stopped it (§3.6).
func fail(err error) int {
	if err == nil {
		return exitOK
	}
	fmt.Fprintf(os.Stderr, "mlp: %v\n", err)
	return exitFailed
}

// signalContext cancels the command on Ctrl-C so a long decode pass can be interrupted cleanly.
func signalContext() (context.Context, func()) {
	ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt, syscall.SIGTERM)
	return ctx, stop
}

// progressPrinter reports a long decode or copy pass on stderr, so stdout stays a parseable report.
// On a terminal it rewrites one line in place; when piped into a log file it emits one line per 5 000.
type progressPrinter struct {
	tty  bool
	last string
}

func newProgressPrinter() *progressPrinter {
	p := &progressPrinter{}
	if fi, err := os.Stderr.Stat(); err == nil {
		p.tty = fi.Mode()&os.ModeCharDevice != 0
	}
	return p
}

func (p *progressPrinter) handle(stage string, done, total int) {
	line := fmt.Sprintf("%s %s/%s (%.0f%%)", stage, thousands(done), thousands(total), 100*float64(done)/float64(total))
	switch {
	case p.tty:
		fmt.Fprintf(os.Stderr, "\r%-58s", line)
	case done == total || done%5000 == 0:
		fmt.Fprintf(os.Stderr, "m %s\n", line)
	}
	p.last = line
}

func (p *progressPrinter) finish() {
	if !p.tty || p.last == "" {
		return
	}
	fmt.Fprintf(os.Stderr, "\r%-58s\r", "")
	p.last = ""
}

// thousands renders 21846 as 21 846 — the dataset is big enough to need digit groups.
func thousands(n int) string {
	s := strconv.Itoa(n)
	for i := len(s) - 3; i > 0; i -= 3 {
		s = s[:i] + " " + s[i:]
	}
	return s
}
