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

All three commands are measured on this machine (24 cores, pure-Go backend, no GPU):

| Command | Time | What dominates |
| --- | --- | --- |
| `--split-data` | **49 s** | 47 s decoding all 36 414 images; the copy itself is 1 s |
| `--train` (default `[256, 128]`, 60 epochs) | **4 m 48 s** | 30 s decoding + 60 × 4.30 s of epochs, eval included |
| `--classify` (14 568 held-out images) | **26.1 s** | 23.2 s decoding &mdash; 729 of the images are 3750×3750 JPEGs; inference is 2.8 s |

Budgets and every other measurement are in SPEC.md &sect;8. A `--split-data` re-run without `--force` costs
5 ms&ndash;70 ms because the guards all run before anything is decoded &mdash; which is also where the config
guard of `--classify` lives.

## Status

Milestones M0&ndash;M5 of `SPEC.md` &sect;10 are done: split, train and classify all run on the real data and
all three timings are measured. `go test -race -count=1 ./...` is green over `mlp-gomlx`, `config`, `imagex`,
`modelx`, `report` and `split`. What is left is M6 (robustness sweep, ablation table) and the stretch list.

Classifying the held-out 40% &mdash; the number the whole project is about:

```console
$ ./mlp --classify
model:   output/model/best · checkpoint-n0000009-20261208-194644-step-00017784.json
config:  config/network.yaml matches output/model (graph 15d9dcde)

success rate: 13 399/14 568 = 91.98%

per class:
  Fahrtrichtung links       2 013/2 428    82.9%
  Fahrtrichtung rechts      2 148/2 428    88.5%
  Stop                      2 209/2 428    91.0%
  Vorfahrt gewähren         2 388/2 428    98.4%
  Vorfahrt von rechts       2 274/2 428    93.7%
  Vorfahrtsstraße           2 367/2 428    97.5%

per domain:
  synthetic (bmp crops)    12 739/13 839    92.1%
  real photos                 660/729    90.5%

skipped images: 0
timing:  decode 23.2s · inference 2.8s · total 26.1s
```

The confusion matrix underneath that block says where the 1 169 misses are, and it is one interesting
failure and nothing else: **666 of them are `Fahrtrichtung links` ↔ `Fahrtrichtung rechts`** (400 + 266),
i.e. mirrored arrows &mdash; and the confidence on those rows is near 0.52, so the network is not wrong with
conviction, it is guessing. The second cluster is the octagon family: 319 mistakes are `Stop` →
`Vorfahrt gewähren` (175) and `Vorfahrt von rechts` → `Vorfahrt gewähren` (144), and 400 images in total land
on class 3. The photographs are *not* the weak spot (90.5% vs. 92.1%
on the synthetic crops), which is the honest reason the headline number is printed next to the per-domain
breakdown instead of on its own.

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
