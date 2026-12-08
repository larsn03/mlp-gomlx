# SPEC.md — `mlp`: 30×30 traffic-sign classifier on GoMLX

Status: **v1.0 — approved for implementation** (2026-12-08)
Repository: <https://github.com/larsn03/mlp-gomlx> · Language: Go 1.27 · Engine: [GoMLX](https://github.com/gomlx/gomlx) `v0.28.47`

---

## 1. Goal

A single command-line program `./mlp` that trains a multi-layer perceptron (MLP) to classify
photographs/renderings of six German traffic signs, using **only GoMLX** for the maths/training and
`golang.org/x/image` for image decoding + resizing.

Three commands, exactly as requested:

| Command | Behaviour |
| --- | --- |
| `./mlp --split-data` | Splits `assets/images/` into 60 % training and 40 % to-be-classified images, copied into `./output/training-data/` and `./output/to-be-classified-data/`. |
| `./mlp --train` | Trains the MLP on `./output/training-data/` and writes the model into `./output/model/`. |
| `./mlp --classify` | Classifies every image under `./output/to-be-classified-data/`, prints the success rate, and writes a per-image log (expected label vs. predicted label) into `./output/`. |

Every image is resized/normalised to **30 × 30 pixels** by the shared image pipeline, and the network
shape is driven by a **YAML file containing a list of numbers** (one entry per hidden layer).
The output layer is **6 neurons** (6 sign classes).

Non-goals for v1: convolutional networks, data augmentation, GPU setup work (backend is pluggable via
`GOMLX_BACKEND`), and any dependency beyond GoMLX + an image codec/resizer.

---

## 2. The data (measured on 2026-12-08)

```
assets/images/
├── Fahrtrichtung links/      6069 files
├── Fahrtrichtung rechts/     6069 files
├── Stop/                     6069 files
├── Vorfahrt gewähren/        6069 files
├── Vorfahrt von rechts/      6069 files
└── Vorfahrtsstraße/          6069 files
                          -------  36 414 files total (perfectly balanced, 6 classes)
```

* **Folder name = ground-truth label.** Only the *top-level* folder under `assets/images/` carries the
  label; each class folder contains nested variant sub-folders that must be ignored for labelling:
  `<class>/{0,+1,-1,+2,-2}/80x60{,+1,+2,+3}/X<dx>Y<dy>.bmp` and `<class>/3500/X<dx>Y<dy>.jpg`.
* **Two very different domains** (this is the single most important fact about the dataset):

  | Domain | Files | Format | Size | Content |
  | --- | --- | --- | --- | --- |
  | synthetic crops | 34 680 (`.bmp`) | Windows BMP, 24 bit | 80 × 60 | sign, centred, white **or** grey background; the `80x60+1/2/3` variants are darkened, blurred and off-centre |
  | real photos | 1 734 (`.jpg`) | JPEG, EXIF | 3 750 × 3 750 | sign photographed at an angle, white background, often small in frame |

* All class folder names are UTF-8 **NFC**, no sub-`/` nesting is meaningful, file names repeat across
  variant folders (`X-10Y-20.bmp` exists in many places) → **relative paths, never base names, are the identity of a sample**.
* Label index = class name sorted byte-wise (deterministic, stable, written to `output/classes.txt`):

  | idx | class |
  | --- | --- |
  | 0 | `Fahrtrichtung links` |
  | 1 | `Fahrtrichtung rechts` |
  | 2 | `Stop` |
  | 3 | `Vorfahrt gewähren` |
  | 4 | `Vorfahrt von rechts` |
  | 5 | `Vorfahrtsstraße` |

* Classes 3 (`Vorfahrt gewähren`, red yield triangle) and 4 (`Vorfahrt von rechts`, yield-to-right
  triangle with a cross) differ only in a small inner symbol → they will dominate the confusion matrix.
* Colour is informative (blue circles vs. red triangles vs. yellow diamond), so the default input is
  **3 channels × 30 × 30 = 2 700 features**; `channels: 1` (luma) is available for ablations.

---

## 3. CLI contract

```
./mlp --split-data [--config F] [--force] [--dry-run]
./mlp --train      [--config F] [--activation relu|sigmoid|…] [--hidden 512,256] [--lr F] [--epochs N]
                   [--compare relu,sigmoid] [--model-dir D] [--resume]
./mlp --classify   [--config F] [--model-dir D] [--variant NAME] [--limit N] [--out F]
./mlp --help | --version
```

* `--activation`, `--hidden`, `--lr`, `--epochs` are one-off overrides of `config/network.yaml` (they do not
  edit that file); the effective values are written to the model's own YAML — see §5.1.

* Exactly one action flag must be given; anything else → usage on stderr + exit code 2.
* `./mlp` is produced by `go build -o mlp .` (repo root, `CGO_ENABLED=0` works).
* Machine-noise (GoMLX/klog) goes to **stderr**, results go to **stdout**.
* Exit codes: `0` success, `1` runtime error (missing model, unreadable folder), `2` usage/config error.
* `--train` and `--classify` both read the same config file (`--config`, default `config/network.yaml`),
  so the preprocessing/architecture cannot drift apart. Additionally the model directory carries a copy
  of the config and the class list; if they disagree, `--classify` refuses to run unless `--force`.

### 3.1 Output tree (all generated, all git-ignored)

```
output/
├── classes.txt                      # one class name per line, index == line number
├── split-manifest.csv               # every source file: relpath, class, domain, split
├── split-report.txt                 # counts per class/domain that ended up in each split
├── training-data/<Class>/<same-relative-path-as-source>/…
├── to-be-classified-data/<Class>/…
├── model/
│   ├── <variant>/                       # e.g. act-relu-h256x128-30x30x3/  (§5.1)
│   │   ├── checkpoint-…-step-….json     # GoMLX native checkpoint (see §7)
│   │   ├── checkpoint-…-step-….bin
│   │   ├── checkpoint-latest.txt        # the step to load (newest / best)
│   │   ├── classes.txt
│   │   ├── network.yaml                 # the EFFECTIVE config of these weights, activation included (§5.1)
│   │   └── preprocess.txt               # e.g. "30x30x3/approx_bilinear/zeroToOne"
│   └── latest.txt                       # name of the variant written last → --classify default
├── train.log                        # per-epoch loss/accuracy history (JSON lines)
├── classify.log                     # ← the requested log: expected vs. predicted per image
└── evaluation.txt                   # human-readable summary: success rate, per-class, confusion matrix
```

### 3.2 `--split-data`

1. Walk `assets/images/<Class>/**` recursively; accept `.bmp .jpg .jpeg .png`; anything else → warning.
2. Assign the label from the top-level class folder; assign `domain = photo` if the extension is
   `.jpg/.jpeg/.png` **and** the parent folder is `3500`, else `domain = synthetic` (cheap proxy: the
   extension alone is sufficient for this dataset, but the check is explicit so it survives data refreshes).
3. Deterministic **class-stratified** split with `split.seed`: shuffle each class' file list with a
   seeded PRNG, take the first `round(n * train_fraction)` (0.6) as training, the rest as
   to-be-classified. With 6 069 per class → **3 641 train + 2 428 test per class**
   (21 846 train / 14 568 test). Guarantees both splits contain all 6 classes and, per class, the same
   proportion of the two domains (the shuffle is over the class' whole list, so domains mix naturally).
4. **Copy** (never move) files with their relative sub-path preserved, `0644`, source tree untouched.
5. Write `classes.txt`, `split-manifest.csv`, `split-report.txt`.
6. Idempotency: if `output/training-data` or `output/to-be-classified-data` is non-empty → stop with a
   clear message unless `--force` (with `--force` both trees are removed first). `--dry-run` only prints the plan.
7. Alternative strategies selectable via `split.strategy` (documented, not required for v1 acceptance):
   `class-stratified` (default) · `domain-holdout` (train only on `synthetic`, test only on real photos).

> **Honesty note that belongs in the report:** the `80x60*` folders contain near-duplicates that differ
> only by pixel offset (`X-10Y-20.bmp` vs. `X-10Y-30.bmp`). A random 60/40 split therefore leaks
> information between train and test, and the headline success rate will be optimistic. `--classify`
> must report the rate **per domain** so that the (hard) real-photo number is visible next to the
> (easy) synthetic number; `--split-data` also prints this caveat.

### 3.3 `--train`

1. Load config, load `output/classes.txt` (recreate from `output/training-data` folders if absent).
2. Decode + normalise the training images (§4) into two host tensors:
   `inputs [N, 2700] float32`, `labels [N, 1] int64`; report decode progress + timing on stderr.
3. Build the model (§5) and the trainer (§6), then run `training.epochs` epochs, printing/ logging
   one JSON line per epoch: `{"epoch":1,"steps":342,"loss":1.79,"train_acc":0.24,"eval_acc":0.31,"secs":3.1}`.
4. Save a checkpoint after every `checkpoint.every_epochs` (default 1) and always one final save;
   keep the best-by-eval-accuracy one in memory and make sure it is what `checkpoint-latest.txt` points to.
5. Refuse to start (exit 1) if the training-data tree is empty; warn if a `model/` dir already exists
   (it is re-created, i.e. training restarts from scratch unless `--resume`).

### 3.4 `--classify`

1. Load config + model directory, build the identical `modelFn`, load the newest checkpoint,
   build a read-only inference `Exec`.
2. Stream the to-be-classified images in batches of `inference.batch_size` (default 128) — decode
   workers in parallel (§8), arg-max over the 6 logits, softmax for confidence.
3. Write `output/classify.log` — one line per image, CSV, in stable (class, path) order:

   ```
   image,domain,expected,predicted,correct,confidence,probs
   Stop/+2/80x60+3/X-10Y-70.bmp,synthetic,Stop,Stop,true,0.981,"0.002,0.004,0.981,0.005,0.004,0.004"
   Vorfahrt von rechts/3500/X10Y20.jpg,photo,Vorfahrt von rechts,Vorfahrt gewähren,false,0.612,"…"
   ```
4. Print on stdout and write to `output/evaluation.txt`:

   ```
   classified 14568 images in 78.6s
   SUCCESS RATE: 95.26% (13877/14568)
   by domain:  synthetic  97.82% (13570/13872)   photo  44.11% (307/696)
   by class:   Stop 99.1% | Vorfahrt gewähren 88.4% | ...
   confusion matrix (rows = expected, cols = predicted) …
   worst 10 confusions: (Vorfahrt von rechts → Vorfahrt gewähren) 214×
   mislabelled images: 691 (see classify.log, column correct=false)
   ```
5. Exit code 0 even if the success rate is low; `1` if the model or data is missing.

---

## 4. Image normalisation (identical in `--train` and `--classify`)

The pipeline is a pure function `image file → []float32` and is **never baked into the copied files** —
`--split-data` only copies, so a config change (e.g. 32×32) only costs a re-decode, not a re-split.

1. Decode: `.bmp` → `golang.org/x/image/bmp`, `.jpg/.jpeg` → stdlib `image/jpeg`, `.png` → stdlib `image/png`;
   unknown format or decode error → skip the file with a warning (never abort a run).
2. Convert to `image.RGBA`.
3. Resample to `image.width × image.height` (default 30 × 30) with `draw.ApproxBiLinear.Scale`
   (options: `bilinear`, `catmull_rom`, `nearest`). Aspect ratio is **stretched**, as required by
   "images should always be normalized in dimensions" — 80×60 and 3750×3750 both become 30×30.
4. Per pixel, per channel: `float32(value) / 255.0` → range `[0,1]`
   (`image.normalize: zeroToOne`, alternative `meanStd` with ImageNet-ish means for the 3 channels).
5. Flatten **row-major, HWC** (`y*W*3 + x*3 + c`) → `[]float32` of length `width*height*channels = 2700`.
6. Optional `image.pad_square: true` (v1.x) letterboxes onto a neutral background first, to remove the
   aspect distortion for the square real photos; off by default.

The exact preprocessing parameters are part of the model artifact (`output/model/<variant>/network.yaml`) and a
short fingerprint (`"30x30x3/approx_bilinear/zeroToOne"`) is stored in `output/model/preprocess.txt` and
re-validated at `--classify` time.

Memory: the full training set is `21 846 × 2700 × 4 B ≈ 236 MB` (host) — loaded once, kept resident. Fine.

---

## 5. Architecture & YAML configuration

`config/network.yaml` (shipped, the only file the user edits before training):

```yaml
# The MLP: one entry per hidden layer, value = neurons in that layer.
architecture:
  hidden_layers: [256, 128]     # [] is legal → logistic regression (input → output only)
  output_neurons: 6             # fixed by the dataset: 6 traffic signs
  activation: relu              # DEFAULT relu — switchable in this file only (see §5.1)
  bias: true                    # trainable bias per layer
  layer_norm: false             # optional "layer" normalisation between hidden layers
  dropout: 0.0                  # 0..1, applied between hidden layers (training only)

image:
  width: 30
  height: 30
  channels: 3                   # 1 = luma, 3 = RGB → input features = w*h*c = 2700
  resample: approx_bilinear
  normalize: zeroToOne
  pad_square: false

training:
  seed: 42
  epochs: 60
  batch_size: 64
  optimizer: adam               # adam | sgd
  learning_rate: 0.001
  eval_every_epochs: 1
  validation_fraction: 0.0      # >0 carves a val slice out of training-data (0 = user spec: no val set)

inference:
  batch_size: 128
  workers: 8                    # parallel image decoders

split:
  train_fraction: 0.6
  seed: 42
  strategy: class-stratified    # class-stratified | domain-holdout

checkpoint:
  every_epochs: 1
  keep: 3

paths:
  images: assets/images
  output: output
  training_data: output/training-data
  to_be_classified_data: output/to-be-classified-data
  model: output/model
```

Validation rules (config loader fails fast with the file, key, and expected type):

* `hidden_layers`: each value `1…4096`, length `0…8`, `output_neurons` must be `1…64` (default 6).
* `activation`: one of the names in §5.1 (compared case-insensitively); anything else → error that lists
  the valid names, never a silent fall-back to `relu`.
* `epochs 1…10_000`, `batch_size 1…2048`, `learning_rate (0, 1)`, `dropout 0…0.9`.
* Unknown keys → warning (typos in a hand-edited file are the most common failure mode);
  `--config` file missing → error, unless `--defaults-ok`.

### 5.1 Activation function — `relu` and `sigmoid` are both first-class; switch them per command

**Nothing in the code hard-codes an activation.** `relu` and `sigmoid` (and every other GoMLX activation)
are equal, first-class choices, and **the activation that is used always ends up written in a YAML file**:
`config/network.yaml` is where you pick it, and `output/model/<variant>/network.yaml` is the record of the
activation the weights were actually trained with. `relu` is only the value shipped as the starting point.
Two ways to flip it, neither needs a rebuild:

```
# 1) the YAML (the canonical place, and what gets recorded with the model)
#    config/network.yaml
activation: sigmoid
./mlp --train

# 2) per command (transient override; --train writes the effective value back into the model's YAML)
./mlp --train --activation=sigmoid
./mlp --classify                      # ← reads the activation from the model's own YAML

# 3) try both in one command (images decoded only once)
./mlp --train --compare=relu,sigmoid
```

**Precedence:** `--activation` (and likewise `--hidden`, `--lr`, `--epochs`) ⇒ `config/network.yaml` ⇒
built-in default (`relu`). The flag never edits `config/network.yaml` — it only changes the copy that is
saved with the model, so the YAML next to the weights is always the truth (see below). Every run prints
what it resolved: `variant=act-relu-h256x128-30x30x3 activation=Relu params=725382 backend="Go Backend"`.

**The model carries its own YAML.** `--train` writes the *effective* configuration — defaults +
`config/network.yaml` + command-line overrides merged — to `output/model/<variant>/network.yaml`, with the
activation line annotated if a flag overrode it:

```yaml
architecture:
  hidden_layers: [256, 128]
  output_neurons: 6
  activation: sigmoid          # from --activation=sigmoid (config/network.yaml had relu)
```

Consequences: `--classify` needs no flags at all, `./mlp --train --config output/model/<variant>/network.yaml`
reproduces that exact model, and a weights directory is self-describing when it is copied elsewhere (the
same file also fixes the layer sizes, the 30×30 preprocessing and the class list — §3.1/§7).

**Every variant keeps its own weights, so switching is free and reversible.** `output/model/` holds one
sub-directory per variant, named by a tag built from the settings that change the weights or the inputs
(`modelx.VariantTag(cfg)` = `act-<activation>-h<layer>x<layer>-<W>x<H>x<C>`):

```
output/model/
├── act-relu-h256x128-30x30x3/      # checkpoint .json/.bin + network.yaml + classes.txt + preprocess.txt
├── act-sigmoid-h256x128-30x30x3/   # same architecture, different weights
└── latest.txt                      # name of the variant written last → --classify uses it unless --variant NAME
```

`--classify` reads the variant's own `network.yaml`, so the activation (and the layer sizes and the
preprocessing) can never disagree with the weights it loads — and `output/evaluation.txt` always names
the variant it scored. Switching back is just `--variant act-relu-…` or deleting the other directory.

`--compare=relu,sigmoid` (any comma-separated list of activations, `--compare` with `--hidden` variants
later) trains each variant in turn, classifies each against the same 40 % set, and prints

```
variant                          params   epochs   train_acc   SUCCESS RATE   photo     synthetic   secs
act-relu-h256x128-30x30x3        725382      60       0.998          95.3%     44.1%       97.8%     214
act-sigmoid-h256x128-30x30x3     725382      60       0.996          94.1%     41.7%       96.7%     221
```

and appends one row per variant to `output/experiments.csv` (timestamp, variant, activation, hidden
layers, epochs, lr, params, best train acc, test success rate, per-domain rates, seconds) — that file is
the running record of what was tried, which is the point of not being locked to one activation.

Accepted names — resolved by `activation.FromName(strings.ToLower(name))`; these are exactly the
spellings GoMLX `v0.28.47` accepts (verified with a throwaway program: **case-insensitive**, underscores
*not* allowed). All of them work for every hidden layer at once; the output layer is always linear
(`SparseCategoricalCrossEntropyLogits` applies the softmax internally):

| YAML / flag value | GoMLX constant | Trade-off worth knowing |
| --- | --- | --- |
| `relu` | `activation.TypeRelu` | default in the shipped YAML: no gradient decay for `z > 0`, cheap, never saturates on the positive side; dying units possible with a too-high lr |
| `sigmoid` | `activation.TypeSigmoid` | the classic choice, fully supported: bounded `(0,1)` output, saturates for `\|z\| ≳ 3`, derivative ≤ 0.25 → often wants a larger lr; the only real difference is that one epoch can be slower to make progress |
| `tanh`, `leakyrelu`, `hardsigmoid`, `hardswish`, `selu`, `softplus` | `activation.Type*` | supported alternates, same one-command switch |
| `gelu`, `geluapprox` (alias `gelu_pytorch_tanh`) | `TypeGelu`, `TypeGeluApprox` | supported; `gelu` is the usual "maybe better than relu" candidate for an A/B run |
| `swish`, `silu` | `TypeSwish`, `TypeSilu` | supported (same function, two names) |
| `swiglu` | `TypeSwiGLU` | ⚠ gated: `HiddenDimMultiplier() == 2`, so `hidden_layers: [256]` really allocates ~2× the neurons — the printed `params=` count is the source of truth |
| `none` | `TypeNone` | linear stack: the hidden layers collapse mathematically; allowed, `--train` warns |

Notes for the implementation:

* The activation is passed to the fused dense kernel —
  `layers.NewDense(scope, x, units).WithBias(true).WithActivation(act).Done()` — there is no separate
  activation node, so all activations cost the same and switching never changes the graph shape
  (identical variable names/shapes ⇒ `--train` and `--classify` work for any variant).
* `activation.FromName` **panics** on an unknown name (`"invalid activation name %q: options are …"`);
  the config package recovers it into a normal error + exit code 2.
* `--train` prints the resolved activation together with the parameter count, and the **effective**
  `output/model/<variant>/network.yaml` records it — so a trained checkpoint can always be attributed to
  the activation that produced it, and `--classify` needs no `--activation` flag at all.
* Switching `relu → sigmoid` and back never requires deleting a model directory (variable names and shapes
  are identical, only the weights differ); both variants coexist (§5.1 tree), and `output/evaluation.txt`
  names the variant + activation it scored.

**Evidence so far** (throwaway prototype, 21 848 synthetic examples of shape 2 700 → `[256,128]` → 6,
Adam, 15 epochs, pure-Go backend, final eval accuracy on the training data — i.e. a *smoke* benchmark,
not the traffic signs):

| activation | lr = 0.001 | lr = 0.01 |
| --- | --- | --- |
| `relu` | 0.9973 | 0.9982 |
| `sigmoid` | 1.0000 | 1.0000 |
| `tanh` | — | 1.0000 |

On that easy task all three saturate the metric, so **the toy benchmark cannot decide between them** —
which is exactly why `--compare=relu,sigmoid` (§5.1) exists: the decision is made on the real 40 % test
set, per domain, and logged in `output/experiments.csv`. No code path prefers one of them.

### 5.2 Network shape & loss

Network shape (GoMLX), `D = width*height*channels`, shown here for `activation: relu`:

```
[D=2700] → Dense(256, relu, bias) → [optional dropout] → Dense(128, relu, bias) → Dense(6, linear, bias) → logits
```

(The `relu` in the diagram is just the shipped default — swap in `sigmoid` in the YAML and the two
`Dense(...)` blocks evaluate `sigmoid` instead; the shapes and the parameter count do not change.)

Loss = `loss.SparseCategoricalCrossEntropyLogits` (labels are `int64` class indices, shape `[batch,1]`),
metrics = moving-average sparse-categorical accuracy (train) + mean sparse-categorical accuracy (eval).
Softmax is applied only for reporting, never inside the graph.

With `[256, 128]` the trainable parameter count is **725 382**
(2700·256+256 + 256·128+128 + 128·6+6) — the exact number is printed by `--train`.

---

## 6. Training recipe (all calls verified against GoMLX v0.28.47)

```go
import (
    "github.com/gomlx/compute"
    _ "github.com/gomlx/compute/gobackend"      // pure-Go backend, no CGO, no downloads
    "github.com/gomlx/gomlx/ml/dataset"
    "github.com/gomlx/gomlx/ml/layers"
    "github.com/gomlx/gomlx/ml/layers/activation"
    "github.com/gomlx/gomlx/ml/model"
    "github.com/gomlx/gomlx/ml/model/checkpoint"
    "github.com/gomlx/gomlx/ml/train"
    "github.com/gomlx/gomlx/ml/train/loss"
    "github.com/gomlx/gomlx/ml/train/metric"
    "github.com/gomlx/gomlx/ml/train/optimizer"
)

compute.DefaultConfig = "go"                    // overridable with $GOMLX_BACKEND=go|xla|cuda
backend := compute.MustNew()

store := model.NewStore()
_ = store.SetRNGStateFromSeed(cfg.Training.Seed) // reproducible weight init (philox)

// One YAML string selects the activation of every hidden layer (see §5.1); "relu" is the default.
act := activation.FromName(strings.ToLower(cfg.Architecture.Activation))  // e.g. "relu" → activation.TypeRelu

modelFn := func(scope *model.Scope, spec any, inputs []*graph.Node) (predictions []*graph.Node) {
    scope = scope.In("model")                    // ⚠ call In("model") exactly ONCE per build
    x := inputs[0]
    for ii, units := range cfg.Architecture.HiddenLayers {
        x = layers.NewDense(scope.In(fmt.Sprintf("hidden_%d", ii)), x, units).
            WithBias(cfg.Architecture.Bias).
            WithActivation(act).
            Done()
    }
    return []*graph.Node{layers.NewDense(scope.In("output"), x, cfg.Architecture.OutputNeurons).
        WithBias(cfg.Architecture.Bias).Done()}
}

ds, err := dataset.InMemoryFromData(backend, "train",
    []any{inputs /* [][]float32, N×2700 */}, []any{labels /* [][]int64, N×1 */})
ds.BatchSize(cfg.Training.BatchSize, true).Shuffle()

trainer := train.NewTrainer(backend, store, modelFn,
    loss.SparseCategoricalCrossEntropyLogits,
    optimizer.Adam().LearningRate(cfg.Training.LearningRate).Done(),
    []metric.Interface{metric.NewMovingAverageSparseCategoricalAccuracy("train_accuracy", "train_acc", 0.02)},
    []metric.Interface{metric.NewSparseCategoricalAccuracy("accuracy", "acc")})

loop := train.NewLoop(trainer)
ck, _ := checkpoint.Build(store).Dir(modelDir).Keep(cfg.Checkpoint.Keep).Done()
train.EveryNSteps(loop, stepsPerEpoch, "checkpoint", 100, ck.SaveOnStepFn)

for epoch := 1; epoch <= cfg.Training.Epochs; epoch++ {
    _, _ = loop.RunEpochs(ds, 1)                 // 1 epoch per call → simple per-epoch logging
    out, _ := trainer.Eval(ds)                   // out[0] = mean loss, out[1] = accuracy
    fmt.Fprintf(log, "{...}\n", out[0], out[1])  // + keep the best checkpoint
}
```

Verified API gotchas (each one cost a panic in the prototype, so they are part of the spec):

1. `scope.In("model")` twice inside one model build ⇒ *"sub-scope "model" already visited"* — keep one
   `scope = scope.In("model")` at the top and derive the per-layer scopes from it.
2. `layers.NewDense(...)` defaults to **no bias** (`WithBias(false)`); forgetting `.WithBias(true)`
   silently drops ~30 k parameters.
3. `metric.NewMovingAverageSparseCategoricalAccuracy(name, short, newExampleWeight)` needs 3 arguments.
4. Sparse labels must be **integer** tensors of shape `[batch, 1]`, i.e. `[][]int64{{2},{0},…}`.
5. `trainer.Eval(ds)` returns `[]*tensors.Tensor` — index 0 is the mean loss, the rest are the eval
   metrics in registration order; read them with `ToLocal()` + `ValueSafe()`.

Reproducibility: data order is fixed by `split.seed`/`training.seed`, weight init by
`SetRNGStateFromSeed`. Small run-to-run jitter is acceptable and must be mentioned in `README.md`
(the pure-Go backend uses intra-op parallelism, so float reductions are not bitwise deterministic).

---

## 7. Persistence — "is it a good idea to save the MLP as JSON?"

**Short answer: JSON is the right format for the *architecture and metadata* (and GoMLX already writes
a JSON sidecar for exactly that); it is the wrong format for the *weights*, which stay binary. The
canonical artifact therefore stays GoMLX's native checkpoint; `--export-json` is provided as an
opt-in, portable single-file snapshot.**

Measured on this project's model (`[2700→256→128→6]`, 725 382 trainable params,
3 epochs, `training/` = 21 848 examples):

| Artifact | Size (measured) | Notes |
| --- | --- | --- |
| `checkpoint-…-step-….json` | **5 425 B** | GoMLX checkpoint header: variable path, dtype, dims, byte offset/length for every variable |
| `checkpoint-…-step-….bin` | **8 692 884 B** | raw little-endian tensor blob: weights (2.90 MB) + Adam 1st/2nd moments (5.80 MB) + scalars |
| same weights as hand-written JSON arrays | ≈ **8.7 MB** for weights alone | ~3× larger than the binary weights, ~10× larger than the whole checkpoint; text parsing + `float32↔float64` round-trips on every load |
| `--export-json` (this project, base64 blobs) | ≈ **3.9 MB** | one readable file: architecture, classes, preprocessing fingerprint, per-variable shape/dtype + base64 raw bytes; exact round-trip, zero float formatting loss |

Decision:

* **Canonical (`--train` → `--classify`): GoMLX checkpoint dir `output/model/`.** Reasons: it is what
  the trainer's own checkpoint handler produces (`checkpoint.Build(store).Dir(dir).Keep(n).Done()`,
  `ck.Save()`), it preserves variable identity (`/model/hidden_0/dense/weights`), dtype and shapes, it
  carries optimizer state so `--resume` works, and it is already inspectable thanks to the JSON sidecar.
  Verified: a *fresh* `model.NewStore()` + `checkpoint.Build(store).Dir(dir).Done()` re-creates the
  missing variables from the checkpoint and inference reproduces the training accuracy (measured
  100 % on the synthetic smoke dataset) — extra optimizer/metric variables in the checkpoint are ignored.
* **`--export-json output/model.json` / `--import-json F` (v1.1, optional):** single file, human-openable,
  ideal for diffing experiments and shipping the model. Weights as **base64 of the raw little-endian
  float32 buffer**, not as decimal numbers. Implementation ≈ 80 lines using `store.IterVariables()` →
  `v.Path()/v.Shape()/v.DType()/v.Value().MustConstFlatData(...)` and, on import, `tensors` + `v.MustSetValue()`.
* **Rejected:** `gob`-encoded custom structs (brittle across GoMLX versions, opaque to users) and
  decimal-array JSON as the primary format (3–10× the size, slower, no benefit — the JSON sidecar already
  gives inspection).

`output/model/<variant>/checkpoint-latest.txt` (a one-line text file naming the checkpoint step) is written
by `--train`; `--classify` loads through the same handler, so "keep N checkpoints + newest wins" needs no
custom logic.

---

## 8. Performance budget (measured on this machine: AMD 24-core, 23 GB RAM, Go 1.27.4, pure-Go backend)

| Step | Measurement |
| --- | --- |
| BMP decode + resize to 30×30 + normalise | **4 880 images/s** single-threaded |
| JPEG 3750×3750 decode + resize | **~7 images/s** single-threaded (140 ms each — 1734 photos ⇒ ~4 min serial) |
| same JPEG decode, 4 parallel workers | **~24 images/s aggregate** (near-linear, 4 procs × 289 photos in 48 s) |
| 1 epoch, `[256,128]`, batch 64, 21 848 × 2700 (≈ the 21 846 training images) | **3.1 s** (7 092 examples/s, 341 steps, 9.0 ms/step) |
| 1 epoch, `[512,256,128]`, batch 64 | 7.3 s |
| 1 epoch, `[1024,512]`, batch 128 | 12.0 s |
| eval pass over 21 848 examples | 0.89 s |
| full classify (14 568 images = 13 872 crops + 696 photos, 8 workers) | ≈ **1–2 min**, most of it the 696 large JPEGs |

Budget / acceptance targets:

* `--split-data` ≤ 90 s (36 414 file copies, 21 846 + 14 568; I/O bound).
* `--train` with the default `[256,128]`, 60 epochs ≤ **8 min** (60 × 3.1 s + 2 × decode).
* `--classify` ≤ **3 min**, of which ≥ 70 % is JPEG decode → parallel decoders (`workers: 8`) are
  mandatory, single-threaded decode is not acceptable UX.
* Optional `cache:` step (v1.1): `--split-data` additionally writes `output/.cache/<split>.bin`
  (`tensors.Save`/`tensors.Load`) with the normalised tensors, so `--train`/`--classify` skip decoding
  entirely (→ train start < 5 s, classify < 20 s). Cache key = preprocessing fingerprint + split manifest hash.

---

## 9. Software design

Small packages, `main.go` only wires flags. No interface is introduced that only has one
implementation — plain functions and structs.

```
main.go                     flags (stdlib flag), action dispatch, exit codes, --version
config/config.go            Config structs ↔ YAML (gopkg.in/yaml.v3), defaults, validation, CLI-override merge
config/network.yaml         shipped default config (the user's tuning surface: hidden_layers, activation, …)
imagex/load.go              DecodeFile(path) (image.Image, error)   [bmp/jpeg/png]
imagex/normalize.go         ToFeatures(img, cfg) []float32          [resize, /255, HWC flatten]
imagex/batch.go             LoadFolder(root, cfg, workers) → batches with per-image paths/labels
split/split.go              Walk classes → plan (label, domain, relpath) → stratified split → copy + manifest
data/load.go                LoadSplit(dir, cfg) (inputs [][]float32, labels [][]int64, meta []Meta, err)
modelx/model.go             ModelFn(scope, spec, inputs), activation.FromName mapping, shape validation
modelx/variant.go           VariantTag(cfg) = act-<act>-h<L>x<L>-<W>x<H>x<C>; per-variant model dir + effective YAML writer
modelx/train.go             Store+Trainer+Loop assembly, per-epoch logging, best-checkpoint tracking, --compare loop
modelx/infer.go             Fresh store + checkpoint load + Exec, ClassifyBatch → (class, probs)
modelx/jsonio.go            (v1.1) --export-json / --import-json
report/log.go               classify.log (CSV writer), evaluation.txt (summary + confusion matrix)
report/experiment.go        output/experiments.csv append (one row per trained variant, §5.1)
report/logx.go              train.log (JSON lines), stdout progress helper
version.go                  `mlp build` version/date via -ldflags
*_test.go                   unit tests per package (see §10)
```

Dependencies (nothing else):

```
github.com/gomlx/gomlx v0.28.47         // + transitive github.com/gomlx/compute (the "go" backend)
golang.org/x/image  v0.47.0             // bmp decoder + draw.ApproxBiLinear resizer
gopkg.in/yaml.v3    v3.0.1              // already a transitive GoMLX dependency
```

`CGO_ENABLED=0` builds and runs (verified, 22.8 MB static binary, `GOMLX_BACKEND` unset → "Go Backend").
`go.mod` stays `module mlp-gomlx`; the `go get` lines land in M1.

---

## 10. Milestones & acceptance criteria

| # | Deliverable | Acceptance check |
| --- | --- | --- |
| **M0** | Repo hygiene: `SPEC.md`, `README.md`, `.gitignore`, `config/network.yaml`, `go.mod` pinned | `git ls-files` shows no `assets/` or `output/` entries |
| **M1** | `config` package + deps (`go get`, `go mod tidy`) | `go vet ./... && go test ./config` passes; a typo'd key produces an actionable error; **table test: every YAML activation name in §5.1 maps to the exact `activation.Type*` constant, `relu` is the default, an unknown name returns an error instead of panicking** |
| **M2** | `imagex` + unit tests (BMP 80×60 → 2700 floats in [0,1]; JPEG → same; gray/black/white known values) | `go test ./imagex` deterministic; measured ≥ 4 000 images/s |
| **M3** | `./mlp --split-data` | 36 414 inputs → 21 846 + 14 568 files, every class 3 641/2 428, `assets/` byte-identical (`git status` clean, `sha256sum` spot check), manifest + report written, re-run without `--force` refuses |
| **M4** | `./mlp --train` | trains ≥ 60 epochs, `train.log` has one line/epoch with rising accuracy ≥ 0.9 on the training set, checkpoint files + `checkpoint-latest.txt` + the effective `network.yaml` present, wall time ≤ 8 min |
| **M5** | `./mlp --classify` | `classify.log` has exactly 14 568 rows; stdout prints `SUCCESS RATE: xx.xx%` + per-domain/per-class breakdown + confusion matrix; `evaluation.txt` written; reruns are deterministic (same file, same rate) |
| **M6** | Robustness & polish + the activation A/B | `--help`, missing-model error message, unreadable-image warning (never abort), `README.md` quickstart, timings in `README.md`; `go vet`, `gofmt -l` empty; **`./mlp --train --activation=relu`, then `--activation=sigmoid`, then `--compare=relu,sigmoid` — all without rebuilding: two variant directories survive, `--classify --variant=…` scores each, `output/experiments.csv` holds both rows, and re-running `--activation=relu` reproduces the first run's rate within run-to-run noise** |
| **M7** (stretch) | `--export-json`/`--import-json`, tensor cache, `domain-holdout` split, `layer_norm`/`dropout` ablations | JSON round-trip: `--import-json` + `--classify` reproduces the same success rate bit-for-bit |

Test strategy: unit tests for `config`, `imagex`, `split` (pure, fast, no GoMLX); one `modelx`
integration test that trains the tiny net `[] → 6` (logistic regression, 60 synthetic samples, 5 epochs)
and asserts the accuracy improves and that a checkpoint reload gives identical logits —
that single test guards §6's five API gotchas and §7's reload path.

---

## 11. Risks & mitigations

| Risk | Mitigation |
| --- | --- |
| Real-photo JPEGs (~696 in the test set) drag the headline number down and can be misread as a bug | classify reports **per-domain** rates; `--train` prints the domain mix of the training set |
| JPEG decode is the bottleneck (140 ms/image) | parallel decoders (8), and the optional `.cache` tensors (M7) |
| Train/test leakage from near-duplicate synthetic variants | documented in §3.2, reported per domain; `split.strategy: domain-holdout` available for an honest number |
| MLP on 2 700 raw pixels may under-fit the subtle class 3 vs 4 difference | confusion matrix + worst-pairs report makes it visible; the YAML makes `hidden_layers: [512,256,128]` a one-line experiment; `layer_norm`/`dropout` already in the config surface |
* Someone switches `relu → sigmoid` (or `none` / `swiglu`) and gets a worse score, or loses the weights of
  the other variant | every variant keeps its own directory + config (§5.1), `--compare` scores both in one
  command, `output/experiments.csv` records every run, `--train` prints the resolved activation and
  parameter count, and `none`/`swiglu` emit an explicit warning |
| Config drift between `--train` and `--classify` (e.g. 30×30 vs 32×32) | the effective config (incl. activation) + `preprocess.txt` + `classes.txt` are written into the variant's own `output/model/<variant>/`; mismatch ⇒ hard error unless `--force` |
| GoMLX API churn (v0.28.x moves fast: `retrain` → `ml/train`, `simplego` → `gobackend`) | pin `v0.28.47` in `go.mod`/`go.sum`; the five verified call signatures live in §6 so an upgrade is a diff, not an archaeology dig |
| Checkpoint contains optimizer + metric variables with UUID names | verified harmless on load; `--export-json` filters to `/model/**` only |
| Unicode class names (`straße`, `ähren`) | names are NFC on disk; comparisons are byte-wise; tests include `Vorfahrtsstraße`; CSV is UTF-8 |
| 236 MB resident training tensor + 22.8 MB binary | fits easily; still log peak RSS at the end of `--train` |

---

## 12. Open questions (answers assumed, correct them if wrong)

1. **Input channels** — using RGB (2 700 features) because colour separates these six signs; `channels: 1` available.
2. **Aspect ratio** — 80×60 and 3 750×3 750 are both *stretched* to 30×30 (that is what "always
   normalized in dimensions" asks for); `pad_square: true` is the escape hatch.
3. **Copies, not moves** — `assets/` stays untouched; the 40 % bucket is *duplicates* of source files.
4. **`--classify` scores the whole 40 % set** in one run (that is the requested success rate); no
   per-image CLI mode in v1.
5. **Model format** — native GoMLX checkpoint as canonical, JSON export as opt-in (§7).
6. **GPU/XLA** — not required: the pure-Go backend trains this MLP in ~3 s/epoch; `$GOMLX_BACKEND=xla`
   keeps working if the user installs the XLA library later.
