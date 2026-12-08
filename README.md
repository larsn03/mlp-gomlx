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

## Tuning the network

`config/network.yaml` drives everything. The network itself is a list of numbers, one entry per
hidden layer:

```yaml
architecture:
  hidden_layers: [256, 128]   # input(2700) -> 256 -> 128 -> 6
  output_neurons: 6
  activation: relu            # relu or sigmoid (or tanh, gelu, swish, ...) - see config/network.yaml
```

The activation is a YAML value, and `relu` and `sigmoid` are both fully supported &mdash; nothing is baked
into the code. Whichever one you train with is written into `output/model/<variant>/network.yaml`, so
classification always uses the function the weights were trained with:

```sh
./mlp --train                          # uses activation from config/network.yaml
./mlp --train --activation=sigmoid     # one-off, recorded with the weights
./mlp --train --compare=relu,sigmoid   # train + score both, prints a comparison table
./mlp --classify --variant act-relu-h256x128-30x30x3
```

Each variant keeps its own weights under `output/model/<variant>/`, and every run appends a row to
`output/experiments.csv`.

Images are always normalised to 30&times;30 (`image.width` / `image.height` / `image.channels`).

## Status

`SPEC.md` is written and approved; the implementation follows the milestones (M1&ndash;M7) listed there.
