# mlp-gomlx

A 30&times;30 traffic-sign classifier: an MLP built with
[GoMLX](https://github.com/gomlx/gomlx) and nothing else (plus `golang.org/x/image` for BMP/JPEG
decoding and resizing).

Six classes, taken from the folder names under `assets/images/`:
`Fahrtrichtung links`, `Fahrtrichtung rechts`, `Stop`, `Vorfahrt gewähren`, `Vorfahrt von rechts`,
`Vorfahrtsstraße`.

Specification and implementation plan: **[SPEC.md](SPEC.md)**.

## Usage

```sh
go build -o mlp .        # CGO_ENABLED=0 works; the pure-Go GoMLX backend is the default

./mlp --split-data       # 60% -> output/training-data, 40% -> output/to-be-classified-data
./mlp --train            # trains on output/training-data, writes output/model
./mlp --classify         # classifies output/to-be-classified-data, prints the success rate
```

Results are logged in `output/`:

* `output/classify.log` &mdash; one line per image: what it *should* have been and what it *was* classified as
* `output/evaluation.txt` &mdash; success rate, per-class and per-domain accuracy, confusion matrix
* `output/train.log` &mdash; per-epoch loss/accuracy history
* `output/decode-report.txt` + `output/undecodable.csv` &mdash; `--split-data` decodes every one of the
  36 414 images first to prove the tree is readable (today: 0 undecodable)
* `output/skipped-images.log` &mdash; images `--classify` could not decode; they are excluded from the
  success rate and never abort a run

## Tuning the network

`config/network.yaml` drives everything. The network itself is a list of numbers, one entry per
hidden layer:

```yaml
architecture:
  hidden_layers: [256, 128]   # input(2700) -> 256 -> 128 -> 6
  output_neurons: 6
  activation: relu            # relu or sigmoid (or tanh, gelu, swish, ...) - see config/network.yaml
```

The activation is a YAML value too, and `relu` and `sigmoid` are both fully supported &mdash; nothing is
baked into the code. Switch it, retrain, and the new function is used everywhere:

```yaml
  activation: sigmoid        # was: relu
```

```sh
./mlp --train              # trains with the activation from config/network.yaml
./mlp --classify           # rebuilds the graph with that same activation, then classifies
```

There are no `--activation` / `--hidden` flags on purpose: a GoMLX checkpoint stores only the numbers, not
the activation function or the image resizing, so the config *is* half of the model. `--train` therefore
copies `config/network.yaml` into `output/model/` and `--classify` verifies the live config against it &mdash;
if you changed `activation` without retraining, classification refuses instead of quietly scoring the
wrong function. To score an existing checkpoint with the settings it was trained with:

```sh
./mlp --classify --config output/model/network.yaml
```

Images are always normalised to 30&times;30 (`image.width` / `image.height` / `image.channels`).

### The learning rate is YAML too

`relu` and `sigmoid` do not want the same learning rate, so the schedule is config rather than code &mdash;
otherwise one of the two activations loses for the wrong reason:

```yaml
training:
  learning_rate: 0.001      # flat value with lr_schedule: constant, and the peak for the cosine variants
  lr_schedule: constant     # constant | cosine | cosine_warmup
  lr_cycles: 1              # cosine*: a single cosine decay over the whole run
  lr_min: 0.0               # cosine*: where the decay bottoms out
  lr_warmup_steps: 0        # cosine_warmup*: linear ramp up to learning_rate
  lr_period_steps: 0        # cosine*: steps in one cosine; 0 = epochs × steps-per-epoch ÷ lr_cycles
```

With the default `lr_schedule: constant` that one `learning_rate` is what every step uses, first to last;
there is no other learning rate anywhere in the program. The schedule only affects training (GoMLX
documents no effect on evaluation or inference), so changing it never invalidates a checkpoint, and
`--train` prints the resolved policy (`lr=0.001 schedule=constant`) plus the cosine period it derived.
GoMLX has no separate warm-up schedule &mdash; a cosine schedule with `lr_warmup_steps` set warms up &mdash;
so `lr_schedule: cosine` combined with a non-zero `lr_warmup_steps` warns and behaves like
`cosine_warmup` rather than silently disagreeing with the YAML.

### Timing (measured on this machine)

`--split-data` takes 49 s with 8 workers, `--train` takes **4 m 48 s** for the default `[256, 128]` over 60
epochs (30 s decoding + 4.30 s/epoch), and classifying the 14 568 held-out images is expected to take about
20 s, most of it JPEG decoding of the 696 photos. Numbers and budgets are in SPEC.md &sect;8.

## Status

Milestones M0&ndash;M4 of `SPEC.md` &sect;10 are done and measured on the real data. `--classify` (M5) is the
next commit, and until it exists the command prints `not implemented yet — milestone M5` and exits 2 instead
of inventing a number. `go test -race -count=1 ./...` is green over `mlp-gomlx`, `config`, `imagex`,
`modelx` and `split`.

Training the real 21 846-image split:

```console
$ ./mlp --train
mlp 0.1.0-dev · GoMLX v0.28.48 · 1.27.4 linux/amd64 · git d430d30cdd 2026-12-08
config: activation=relu hidden=[256,128] output=6 bias=true layer_norm=false dropout=0 · image=30x30x3/approx_bilinear/zeroToOne · lr=0.001 schedule=constant params=725126 classes=6 backend="Go Backend"
labels: Fahrtrichtung links | Fahrtrichtung rechts | Stop | Vorfahrt gewähren | Vorfahrt von rechts | Vorfahrtsstraße
epoch   1/60 · 342 steps · loss 1.4124 · train 0.4723 · eval 0.4109 · 4.2s · best
epoch   2/60 · 342 steps · loss 0.9435 · train 0.6514 · eval 0.7121 · 4.2s · best
…
epoch  60/60 · 342 steps · loss 0.2780 · train 0.8682 · eval 0.6888 · 4.2s

trained: 60 epochs · 342 steps/epoch · 21 846 images · 725126 params
best:    epoch 52 · eval_acc 0.9203 · step 17784 · output/model/best
final:   epoch 60 · eval_acc 0.6888 · output/model
lr:      constant peak 0.001
timing:  decode 30.0s · train 257.8s (4.30s/epoch) · total 287.8s
note:    train_acc/eval_acc are measured on the training images — training.validation_fraction
         is 0. The held-out number is ./mlp --classify on output/to-be-classified-data.
```

Two things that transcript makes obvious, and both are why `--classify` will load
`output/model/best/` rather than the newest checkpoint: with a flat `lr: 0.001` the **last** epoch is not
the best epoch (0.9203 on epoch 52 vs. 0.6888 on epoch 60), and neither number is a test score &mdash;
the held-out accuracy is what `--classify` computes over `output/to-be-classified-data`.

Every run also leaves the model directory self-describing, which is what lets `--classify` prove a
checkpoint and the live config belong together (&sect;5.3):

```console
$ ls output/model
best/  checkpoint-…-step-00019836.bin  checkpoint-…-step-00019836.json  …  checkpoint-latest.txt
classes.txt  config.sha256  network.yaml  preprocess.txt
$ cat output/model/checkpoint-latest.txt
best 17784 0.920306 best
final 20520 0.688822 model
params 725126
epochs 60
samples 21846
```

### Splitting, unchanged

```console
$ ./mlp --split-data
…
strategy:        class-stratified
train_fraction:  0.6 (seed 42)
decodable:       36414 images
training:        21846 (60.0%)
to be classified: 14568 (40.0%)
decode pass: 47.146s · copy: 1.025s
```

Re-running the same config &mdash; even with `--force`, which empties both trees and copies all 36 414
files again &mdash; produces a byte-identical `output/split-manifest.csv`, which is the point of hashing
each sample path instead of shuffling a directory listing (&sect;3.2).

### Resuming

`./mlp --train --resume` continues from the newest checkpoint in `output/model/`: it numbers the epochs
from the restored step, appends to `output/train.log`, and refuses (exit 1) if that directory holds no
checkpoint. Without `--resume` the directory is deleted first, because a "fresh" run that quietly started
from yesterday&rsquo;s weights is worse than one that says what it did.
