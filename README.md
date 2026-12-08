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

## Status

`SPEC.md` is written and approved; the implementation follows the milestones (M1&ndash;M7) listed there.
