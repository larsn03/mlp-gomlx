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
```

With the default `lr_schedule: constant` that one `learning_rate` is what every step uses, first to last;
there is no other learning rate anywhere in the program. The schedule only affects training (GoMLX
documents no effect on evaluation or inference), so changing it never invalidates a checkpoint, and
`--train` prints the resolved policy (`lr=0.001 schedule=constant`).

### Timing (measured on this machine)

The decode-everything pass in `--split-data` takes 49 s with 8 workers; training the default `[256, 128]`
for 60 epochs about 4 minutes (3.1 s/epoch); classifying the 14 568 held-out images about 20 s, most of it
JPEG decoding of the 696 photos. Numbers and targets are in SPEC.md §8.

## Status

Milestones M0&ndash;M3 of `SPEC.md` §10 are done and measured on the real data; M4 (`--train`) and M5
(`--classify`) are the next two commits, and until they exist those two commands print
`not implemented yet — milestone M4/M5` and exit 2 instead of inventing a number.

What works today, run on the 36 414-image tree:

```console
$ ./mlp --split-data
mlp 0.1.0-dev · GoMLX v0.28.48 · 1.27.4 linux/amd64 · git 8c6a90ee37 2026-12-08
config: activation=relu hidden=[256,128] output=6 bias=true layer_norm=false dropout=0 · image=30x30x3/approx_bilinear/zeroToOne · lr=0.001 schedule=constant

split report — assets/images

strategy:        class-stratified
train_fraction:  0.6 (seed 42)
classes:         6 (Fahrtrichtung links, Fahrtrichtung rechts, Stop, Vorfahrt gewähren, Vorfahrt von rechts, Vorfahrtsstraße)
decodable:       36414 images
training:        21846 (60.0%)
to be classified: 14568 (40.0%)
…
decode pass: 47.146s · copy: 1.025s
```

Re-running the same config &mdash; even with `--force`, which empties both trees and copies all 36 414
files again &mdash; produces a byte-identical `output/split-manifest.csv`, which is the point of hashing
each sample path instead of shuffling a directory listing (§3.2). `go test -race -count=1 ./...` is green
over `mlp-gomlx`, `config`, `imagex` and `split`.
