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
./mlp --classify         # classifies output/to-be-classified-data, prints the held-out success rate

./mlp --classify --limit 400                     # smoke test: 400 images strided over all six classes
./mlp --classify --json output/evaluation.json   # the same numbers as data, for ablation tables
```

Results are logged in `output/`:

* `output/classify.log` &mdash; one CSV line per image: what it *should* have been, what it *was* classified
  as, and the six softmax scores (`grep ',false,'` is the mistake list)
* `output/evaluation.txt` &mdash; success rate, per-class and per-domain accuracy, confusion matrix (the same
  block the console printed, with the version line on top); `output/evaluation.json` with `--json`
* `output/train.log` &mdash; one JSON line per epoch: loss, both accuracies, seconds, and the global step,
  so `--resume`&rsquo;s arithmetic can be checked from the file rather than trusted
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

`relu` and `sigmoid` tolerate very different learning rates &mdash; `sigmoid` is dead at 0.005, where `relu`
is comfortable &mdash; so the rate and the schedule are config rather than code, otherwise one of the two
activations loses for the wrong reason:

```yaml
training:
  learning_rate: 0.001      # flat value with lr_schedule: constant, and the peak for the cosine variants
  lr_schedule: cosine       # constant | cosine | cosine_warmup
  lr_cycles: 1              # cosine*: a single cosine decay over the whole run
  lr_min: 0.0               # cosine*: where the decay bottoms out
  lr_warmup_steps: 0        # cosine_warmup*: linear ramp up to learning_rate
  lr_period_steps: 0        # cosine*: steps in one cosine; 0 = epochs × steps-per-epoch ÷ lr_cycles
```

Switch `lr_schedule` to `constant` and that one `learning_rate` is what every step uses, first to last;
there is no other learning rate anywhere in the program. The shipped default is `cosine`, because it
measured 1.2&ndash;2.4 points better than a flat 0.001 on the held-out set (see “What the ablations say”).
The schedule only affects training (GoMLX documents no effect on evaluation or inference), so changing it
never invalidates a checkpoint &mdash; `./mlp --classify` printed the same `graph 15d9dcde` and kept scoring
the old flat-lr weights after that default changed &mdash; and `--train` prints the resolved policy
(`lr=0.001 schedule=cosine cycles=1 min=0 warmup=0`) plus the cosine period it derived.
GoMLX has no separate warm-up schedule &mdash; a cosine schedule with `lr_warmup_steps` set warms up &mdash;
so `lr_schedule: cosine` combined with a non-zero `lr_warmup_steps` warns and behaves like
`cosine_warmup` rather than silently disagreeing with the YAML.

### Timing (measured on this machine)

All three commands are measured on this machine (24 cores, pure-Go backend, no GPU):

| Command | Time | What dominates |
| --- | --- | --- |
| `--split-data` | **49 s** | 47 s decoding all 36 414 images; the copy itself is 1 s |
| `--train` (default `[256, 128]`, 60 epochs, `lr_schedule: cosine`) | **4 m 58 s** | 30 s decoding + 60 × 4.41 s of epochs, eval included |
| `--train` with `lr_schedule: constant` | **4 m 48 s** | the schedule costs ~0.1 s/epoch and buys 1.2&ndash;2.4 held-out points |
| `--classify` (14 568 held-out images) | **27.1 s** | 24.3 s decoding &mdash; 729 of the images are 3750×3750 JPEGs; inference is 2.8 s |
| `--classify --limit 400` | **0.9 s** | the smoke test to reach for before a full run |
| `go test -race -count=1 ./...` | **4.9 s** | 11 CLI end-to-end cases plus the config, image and split units |

Budgets and every other measurement are in SPEC.md &sect;8. A `--split-data` re-run without `--force` costs
5 ms&ndash;70 ms because the guards all run before anything is decoded &mdash; which is also where the config
guard of `--classify` lives.

## Status

Milestones M0&ndash;M5 of `SPEC.md` &sect;10 are done, and the ablation table that M6 was going to write has
been written: the questions the spec deliberately left open &mdash; does the test set prefer `relu` or
`sigmoid`, flat learning rate or cosine &mdash; are answered by measurement in “What the ablations say”
below. `go test -race -count=1 ./...` is green over `mlp-gomlx`, `config`, `imagex`, `modelx`, `report` and
`split`.

Classifying the held-out 40% &mdash; the number the whole project is about, with the shipped config
(`relu`, `lr_schedule: cosine`):

```console
$ ./mlp --classify
model:   output/model/best · checkpoint-n0000017-20261208-212841-step-00018468.json
config:  config/network.yaml matches output/model (graph 15d9dcde)

success rate: 13 573/14 568 = 93.17%

per class:
  Fahrtrichtung links       2 204/2 428    90.8%
  Fahrtrichtung rechts      1 954/2 428    80.5%
  Stop                      2 312/2 428    95.2%
  Vorfahrt gewähren         2 303/2 428    94.9%
  Vorfahrt von rechts       2 397/2 428    98.7%
  Vorfahrtsstraße           2 403/2 428    99.0%

per domain:
  synthetic (bmp crops)    12 914/13 839    93.3%
  real photos                 659/729    90.4%

skipped images: 0
timing:  decode 24.3s · inference 2.8s · total 27.1s
```

The confusion matrix underneath that block says where the 995 misses are, and it is one interesting failure
and nothing else: **691 of them are `Fahrtrichtung links` ↔ `Fahrtrichtung rechts`** (470 + 221), mirrored
arrows &mdash; the median confidence on those rows is 0.544, so the network is not wrong with conviction, it
is guessing. 663 of the 691 are *synthetic crops*: at 30&times;30 a centred, mirrored arrow really is
ambiguous, and the photographs, where an arrow comes with its context, get the pair almost right (28 errors).
The second cluster is the octagon family (297 mistakes, led by `Vorfahrt gew&auml;hren` → `Stop` 91 and
`Stop` → `Vorfahrt von rechts` 69 &mdash; three eight-sided signs, two of which differ only by an inner ring).
Photographs are now the weaker domain (90.4% vs. 93.3%), which is the honest reason the headline number is
printed next to the per-domain breakdown instead of on its own.

The `skipped images: 0` line above is the boring outcome, and it is a measured one rather than a promise:
truncating a 16 MB JPEG to 4 KB and a BMP to 10 bytes inside `output/to-be-classified-data` makes
`--classify` exit **0** anyway, log both files to `skipped-images.log` with `stage=decode, unexpected EOF`,
and print `13 571/14 566` &mdash; the undecodable images leave the denominator instead of aborting a 26-second
run. `grep -c ',false,' output/classify.log` is the mistake list, and the `confidence` column tells you which
mistakes were coin flips.

The dataset is nothing but 24-bit BMPs and baseline JPEGs, so the decoders are tested against what it does
*not* hold: `imagex/formats_test.go` hand-builds an 8-bit indexed BMP, a 1&times;1, a 200&times;3 strip and a
PNG and runs them through the shipped preprocessing &mdash; all land on 2 700 sane features, in RGB and in
luma mode, and the 8-bit file matches its 24-bit twin feature for feature.

Training the real 21 846-image split:

```console
$ ./mlp --train
mlp 0.1.0-dev · GoMLX v0.28.48 · 1.27.4 linux/amd64 · git d430d30cdd 2026-12-08
config: activation=relu hidden=[256,128] output=6 bias=true layer_norm=false dropout=0 · image=30x30x3/approx_bilinear/zeroToOne · lr=0.001 schedule=cosine cycles=1 min=0 warmup=0 params=725126 classes=6 backend="Go Backend"
labels: Fahrtrichtung links | Fahrtrichtung rechts | Stop | Vorfahrt gewähren | Vorfahrt von rechts | Vorfahrtsstraße
epoch   1/60 · 342 steps · loss 1.3794 · train 0.4868 · eval 0.6193 · 4.3s · best
epoch   2/60 · 342 steps · loss 0.9703 · train 0.6299 · eval 0.7311 · 4.3s · best
…
epoch  54/60 · 342 steps · loss 0.1481 · train 0.9363 · eval 0.9399 · 4.3s · best
epoch  60/60 · 342 steps · loss 0.1318 · train 0.9457 · eval 0.9395 · 4.3s

trained: 60 epochs · 342 steps/epoch · 21 846 images · 725126 params
best:    epoch 54 · eval_acc 0.9399 · step 18468 · output/model/best
final:   epoch 60 · eval_acc 0.9395 · output/model
lr:      cosine peak 0.001 · period 20520 steps
timing:  decode 29.9s · train 264.6s (4.41s/epoch) · total 297.5s
note:    train_acc/eval_acc are measured on the training images — training.validation_fraction
         is 0. The held-out number is ./mlp --classify on output/to-be-classified-data.
```

Two things to read off that transcript. Neither number is a test score &mdash; the held-out accuracy is what
`--classify` computes over `output/to-be-classified-data`, and the best epoch here is 0.9399 in-sample against
93.17% held-out. And the last epoch is now within 0.04 points of the best one, which it was *not* before:
with `lr_schedule: constant` the same network ended at 0.6888 after peaking at 0.9203, a 23-point collapse
that only the `best/` checkpoint saves you from. `--classify` loads `best/` either way &mdash; that 0.04 is
worth 35 images &mdash; but cosine is what turned “always take the best checkpoint” from a necessity into a
habit.

Every run also leaves the model directory self-describing, which is what lets `--classify` prove a
checkpoint and the live config belong together (&sect;5.3):

```console
$ ls output/model
best/  checkpoint-…-step-00019836.bin  checkpoint-…-step-00019836.json  …  checkpoint-latest.txt
classes.txt  config.sha256  network.yaml  preprocess.txt
$ cat output/model/checkpoint-latest.txt
best 18468 0.939897 best
final 20520 0.939485 model
params 725126
epochs 60
samples 21846
```

### What the ablations say

Six complete train+classify runs on the real data, one YAML key apart each, each into its own `--model-dir`
so nothing clobbers anything — and the `relu` rows are run twice, because one run of anything is inside the
noise of this backend:

| Activation | Learning rate / schedule | Held-out | Note |
| --- | --- | --- | --- |
| `relu` | 0.001, `constant` | 91.98% / 91.50% | last epoch 23 or 5 points below the best one |
| `relu` | 0.001, `cosine` | **94.36% / 93.17%** | the shipped default |
| `sigmoid` | 0.001, `constant` | 91.77% | level with `relu`, within noise |
| `sigmoid` | 0.005, `cosine` | 16.67% | chance, from step 342 on &mdash; the network is dead |
| `sigmoid` | 0.01, `constant` | 16.67% | same |

Four conclusions that are worth knowing before editing `config/network.yaml`:

* **The schedule is worth more than the activation.** The two arms average 91.74% and 93.77%, and the worse
  cosine run still beats the better flat-lr one by 1.2 points &mdash; a gap bigger than either arm wanders
  internally. Cosine also removes what a flat lr cannot control: its *last* epoch came out at 0.6888 and
  0.8698 in two runs identical but for the luck of the reductions, an 18-point swing that the `best/`
  checkpoint exists to absorb. That is why `lr_schedule: cosine` ships now.
* **`sigmoid` is not a worse function here, it is a narrower one.** At 0.001 it keeps pace with `relu` to
  within 30 images of 14 568; at 0.005 every pre-activation is in saturation and the loss never leaves
  ln(6) = 1.79. The textbook reflex &mdash; “it saturates, raise the learning rate” &mdash; is exactly
  backwards on this data, so the config comment and the runtime warning now say which way to turn it.
* **One run is not a measurement.** The flat-lr pair agreed to half a point, the cosine pair disagreed by
  1.2. Every single held-out number here carries that much slack, which is why the rows above are paired and
  why `relu` against `sigmoid` (0.21 apart, one run each) is written up as a tie rather than a result.
* **One number is not a verdict.** `sigmoid` matched `relu`&rsquo;s total while spending its errors
  differently: 722 of them were `Fahrtrichtung rechts` read as `links`, a left-bias `relu` does not have.
  That is the concrete reason `--classify` prints per-class accuracy and a confusion matrix next to the
  headline rather than underneath it.

And the caveat that makes all of this interpretable: the pure-Go backend is **not bitwise reproducible**.
Two runs of one YAML with one seed came out 94.36% and 93.17%, and the flat-lr pair differed by 0.5. `training.seed` fixes the initialisation and
the shuffling, not the order in which a multithreaded float32 reduction adds up &mdash; the Go backend picks
its worker counts from a timed hardware probe cached in `~/.cache/gomlx/compute/hw_probe_v1.json`
(`GOMLX_BACKEND="go:no_probe"` skips the probing). Anything under about a point is a tie, and the tables
above are read that way.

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
