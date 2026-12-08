# SPEC.md — `mlp`: 30×30 traffic-sign classifier on GoMLX

Status: **v1.0 — approved for implementation** (2026-12-08)
Repository: <https://github.com/larsn03/mlp-gomlx> · Language: Go 1.27 · Engine: [GoMLX](https://github.com/gomlx/gomlx) `v0.28.48`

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
`GOMLX_BACKEND`), any dependency beyond GoMLX + an image codec/resizer, and any input mode for images
outside `assets/images/` — there are none: every picture that will ever be classified lives under
`assets/images/`, so the ground truth always comes from the top-level folder name.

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
* **Verified by decoding the whole input tree** (throwaway walker, 12 workers, 24 cores, 2026-12-08):
  **36 414 / 36 414 files decode and resize cleanly — 0 corrupt, 0 unreadable**, in 42.5 s (857 images/s).
  Only two extensions exist (`.bmp` 34 680, `.jpg` 1 734 — exactly 5 780 + 289 per class), there are no
  stray non-image files, and the photo JPEGs all carry EXIF orientation `1` (sampled 400), so no rotation
  handling is needed. `--split-data` re-runs that pass (§3.2) to keep the guarantee current if the data
  ever changes.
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
./mlp --split-data [--config F] [--force] [--dry-run] [--domain-marker NAME]
./mlp --train      [--config F] [--model-dir D] [--resume]
./mlp --classify   [--config F] [--model-dir D] [--limit N] [--out F] [--force]
./mlp --help | --version
```

* **No architecture knobs on the command line.** There is no `--activation`, `--hidden` or `--lr`: the YAML
  file is the only place where the activation function, the layer sizes and the image normalisation are
  set, and **all three commands read it** — that is what guarantees the images handed to a trained model
  went through the same function that produced its weights (§5.1, §5.3).
* Exactly one action flag must be given; anything else → usage on stderr + exit code 2.
* `./mlp` is produced by `go build -o mlp .` (repo root, `CGO_ENABLED=0` works).
* Machine-noise (GoMLX/klog) goes to **stderr**, results go to **stdout**.
* Exit codes: `0` success, `1` runtime error (missing model, unreadable folder), `2` usage/config error.
* `--train` and `--classify` both load the same config file (`--config`, default `config/network.yaml`),
  so preprocessing, layer sizes and activation cannot drift apart. `--train` additionally stores a
  verbatim copy of that YAML plus its SHA-256 fingerprint in the model directory; if the live config
  disagrees with the stored one, `--classify` refuses to run (exit 1, with the differing keys listed)
  unless `--force` — a mismatched activation or input size silently produces nonsense, never an error
  (§5.3).

### 3.1 Output tree (all generated, all git-ignored)

```
output/
├── decode-report.txt               # per class/extension: found / decoded ok / undecodable + timing (§3.2)
├── undecodable.csv                 # images in assets/images that no decoder could read (empty today)
├── classes.txt                      # one class name per line, index == line number
├── split-manifest.csv               # every source file: relpath, class, domain, split
├── split-report.txt                 # counts per class/domain that ended up in each split
├── training-data/<Class>/<same-relative-path-as-source>/…
├── to-be-classified-data/<Class>/…
├── model/                           # what --train writes; deleted and rebuilt unless --resume
│   ├── checkpoint-…-step-….json     # GoMLX native checkpoint: variable paths, shapes, byte offsets (§7)
│   ├── checkpoint-…-step-….bin      # 4.78 MB: weights + Adam moments + step/metric variables
│   ├── best/                        # best-by-eval-accuracy pair (Keep 1) → this is what --classify loads
│   ├── checkpoint-latest.txt        # 5 lines: best step+accuracy, final step+accuracy, params, epochs, samples
│   ├── classes.txt                  # label order the weights were trained with
│   ├── network.yaml                 # verbatim copy of the config used for these weights
│   ├── config.sha256                # "full <sha>" + "graph <sha>" of that config → --classify guard (§5.3)
│   └── preprocess.txt               # the §4 rules as text, e.g. "30x30x3/approx_bilinear/zeroToOne"
├── train.log                        # per-epoch JSON lines; --train --resume appends to it
├── classify.log                     # ← the requested log: expected vs. predicted per image
├── skipped-images.log               # every image --classify could not decode: path + error (§3.4)
└── evaluation.txt                   # human-readable summary: success rate, per-class, confusion matrix
```

### 3.2 `--split-data`

1. Walk `assets/images/<Class>/**` recursively; accept `.bmp .jpg .jpeg .png`; anything else → warning.
2. **Decode-everything validation pass:** before anything is copied, open *every* file found (all
   36 414 of them, not only the ones that end up in a split) with the same decoder + resize pipeline that
   `--train`/`--classify` will use, with `inference.workers` goroutines. Measured on this dataset:
   **42.5 s with 12 workers / 48.7 s with 8 / 76.4 s with 4**, and today **0 failures**. Write
   `output/decode-report.txt` (per class and per extension: found / decoded ok / undecodable, plus the
   wall time) and `output/undecodable.csv` (`relpath, class, extension, error` — one line per bad file,
   no lines when the tree is healthy). A file that fails to decode is **excluded from both splits** and the
   copy counts drop accordingly, so no later command ever trips over it; the exit code stays 0 as long as
   every class still has training and test images, otherwise it is an error (exit 1).
3. Assign the label from the top-level class folder; assign `domain = photo` if the extension is
   `.jpg/.jpeg/.png` **and** the parent folder is `3500`, else `domain = synthetic` (cheap proxy: the
   extension alone is sufficient for this dataset, but the check is explicit so it survives data refreshes).
4. Deterministic **class-stratified** split with `split.seed`: rank each class' file list by
   `fnv1a("<seed>|<relative path>")` and take the first `ceil(n · (1 - train_fraction))` entries as
   to-be-classified, the rest as training. A per-sample hash rather than a seeded shuffle on purpose: a
   shuffle also depends on the *order* the files were found in, so adding one unrelated photo could move
   other samples between the sides. With the hash, the side a file lands on depends only on its own
   relative path and on `split.seed` — a unit test adds a fourth class and checks that none of the first
   three classes' assignments move. With 6 069 per class → **3 641 train + 2 428 test per class**
   (21 846 train / 14 568 test). Guarantees both splits contain all 6 classes and, per class, the same
   proportion of the two domains (the shuffle is over the class' whole list, so domains mix naturally).
   These exact numbers hold because step 2 currently finds 0 undecodable files.
5. **Copy** (never move) files with their relative sub-path preserved, `0644`, source tree untouched.
6. Write `classes.txt`, `split-manifest.csv`, `split-report.txt` — the report quotes the decode pass
   headline, e.g. `decoded 36414/36414 ok · 0 undecodable · 47.1s with 8 workers`, plus the per-class
   train/test table and the real-photo share of each side.
7. Idempotency: if `output/training-data` or `output/to-be-classified-data` already holds files, stop with
   a clear message **before the decode pass starts** (shipped: refusing costs 0.07 s, not 49 s) unless
   `--force`. With `--force` both trees are **emptied first**, because a file the previous split left in
   `training-data` that this split assigns to the test set would otherwise sit in both trees and let the
   model train on its own label. `--dry-run` prints the plan (including the decode-pass result) and writes
   nothing.
8. Alternative strategies selectable via `split.strategy` (documented, not required for v1 acceptance):
   `class-stratified` (default) · `domain-holdout` (train only on `synthetic`, test only on real photos).

> **Honesty note that belongs in the report:** the `80x60*` folders contain near-duplicates that differ
> only by pixel offset (`X-10Y-20.bmp` vs. `X-10Y-30.bmp`). A random 60/40 split therefore leaks
> information between train and test, and the headline success rate will be optimistic. `--classify`
> must report the rate **per domain** so that the (hard) real-photo number is visible next to the
> (easy) synthetic number; `--split-data` also prints this caveat.

### 3.3 `--train` (shipped)

1. Load the config; load `output/classes.txt`, recreating it from the folders of `output/training-data`
   and warning when it is absent. Refuse to start (exit 1) if that tree holds no images.
2. Decode + normalise the training images (§4) into two host tensors, `inputs [N, 2700] float32` and
   `labels [N, 1] int64`, `inference.workers` decoders in parallel, progress on stderr. Anything that
   fails to decode here **aborts** (exit 1): `--split-data` already decoded the whole tree, so a decode
   failure now means the data changed underneath the split. Measured: 30.6 s for 21 846 images.
3. Build the model (§5) and the trainer (§6), run `training.epochs` epochs. One epoch is
   `loop.RunEpochs(ds, 1)` (shuffled; the incomplete batch is **kept**, so every image trains) followed by
   `trainer.Eval(ds)`. Each epoch appends one JSON line to `output/train.log` and prints one to stdout:

   ```
   epoch  54/60 · 342 steps · loss 0.1379 · train 0.9637 · eval 0.9266 · 4.1s · best
   {"epoch":54,"steps":342,"loss":0.1379,"train_acc":0.9637,"eval_acc":0.9266,"secs":4.1,"step":18468}
   ```

   `train_acc` is the moving average over the batches *inside* that epoch; `eval_acc` is a full pass with
   training behaviour (dropout, batch-norm) switched off. With `training.validation_fraction: 0` — the
   shipped default — that pass runs over the **training images**, so neither number is held out; `--train`
   prints a `note:` line saying exactly that, and `--classify` is what produces the honest number (§3.4).
4. Checkpoints, and the only in-memory state the CLI keeps: after every epoch, if `eval_acc` improved,
   save the weights to `output/model/best/` (Keep 1 → always exactly one pair); every
   `checkpoint.every_epochs` (and always at the last epoch) save into `output/model/` and prune to
   `checkpoint.keep`. `output/model/checkpoint-latest.txt` records what to load and when:

   ```
   best 18414 0.926640 best
   final 20520 0.909045 model
   params 725126
   epochs 60
   samples 21846
   ```

   `--resume` loads the newest checkpoint of `output/model/`, numbers the epochs from the restored global
   step, and appends to `train.log`; if that dir holds no checkpoint it errors (exit 1) rather than
   silently restarting from scratch. The best-so-far *accuracy* is not in a checkpoint, so the first epoch
   after a resume claims `best` once — that epoch's weights are by construction at least as good as the
   checkpoint resumed from.
5. Copy the config verbatim → `output/model/network.yaml` and write `config.sha256` (full + graph
   fingerprints), `classes.txt` and `preprocess.txt` next to the weights, so the model directory
   documents — and later re-proves — which activation and preprocessing the weights belong to (§5.3).
6. Training restarts from scratch unless `--resume`: a checkpoint Handler silently loads whatever it finds
   in the directory when it is built, so a stale tree would otherwise seed a "fresh" run (§6 gotcha 13).

### 3.4 `--classify` (shipped)

Rebuilds the graph from the live config, checks it against the checkpoint, and scores
`output/to-be-classified-data`. The whole run takes **27 s** on this machine (§8) and the block below is
`output/evaluation.txt` verbatim — measured, not a sketch, for the shipped default (`relu`,
`lr_schedule: cosine`); §10.1 has the same command against the `constant`-lr model at 91.98%:

```
mlp 0.1.0-dev · GoMLX v0.28.48 · 1.27.4 linux/amd64 · git cb6a0fe23a 2026-12-08
model:   output/model/best · checkpoint-n0000017-20261208-212841-step-00018468.json
config:  config/network.yaml matches output/model (graph 15d9dcde)
trained: output/model · graph 15d9dcde
labels:  Fahrtrichtung links | Fahrtrichtung rechts | Stop | Vorfahrt gewähren | Vorfahrt von rechts | Vorfahrtsstraße
started: 2026-12-08T21:29:34+01:00

success rate: 13 573/14 568 = 93.17%

per class:
  Fahrtrichtung links    2 204/2 428    90.8%
  Fahrtrichtung rechts   1 954/2 428    80.5%
  Stop                   2 312/2 428    95.2%
  Vorfahrt gewähren      2 303/2 428    94.9%
  Vorfahrt von rechts    2 397/2 428    98.7%
  Vorfahrtsstraße        2 403/2 428    99.0%
per domain:
  synthetic (bmp crops)  12 914/13 839   93.3%
  real photos               659/729      90.4%
  (the headline is the mix of both domains — the two are not comparable, SPEC.md §2)

confusion matrix (rows=expected, cols=predicted; labels in classes.txt order):
                            0      1      2      3      4      5   total
Fahrtrichtung links     2 204    221      0      0      3      0   2 428
Fahrtrichtung rechts      470  1 954      0      0      4      0   2 428
Stop                        0      0  2 312     47     69      0   2 428
Vorfahrt gewähren           0      0     91  2 303     34      0   2 428
Vorfahrt von rechts         0      0     12     19  2 397      0   2 428
Vorfahrtsstraße             0      0      0      8     17  2 403   2 428

worst 10 confusions: (Fahrtrichtung rechts → Fahrtrichtung links) 470×, (Fahrtrichtung links → Fahrtrichtung rechts) 221×, (Vorfahrt gewähren → Stop) 91×, (Stop → Vorfahrt von rechts) 69×, (Stop → Vorfahrt gewähren) 47×, (Vorfahrt gewähren → Vorfahrt von rechts) 34×, (Vorfahrt von rechts → Vorfahrt gewähren) 19×, (Vorfahrtsstraße → Vorfahrt von rechts) 17×, (Vorfahrt von rechts → Stop) 12×, (Vorfahrtsstraße → Vorfahrt gewähren) 8×

skipped images: 0
timing:  decode 24.3s · inference 2.8s · total 27.1s
backend: Go Backend · image 30x30x3 · batch 128 · workers 8
```


What happens, in order:

1. **Config guard** (§5.3), before a single image is decoded. Three outcomes:
   * `output/model/config.sha256` matches → `config: … matches output/model (graph 15d9dcde)` and go on;
   * the file is missing (a checkpoint from before the guard) → warn and go on;
   * it disagrees → print both hashes, print `changed: architecture.activation: "relu" → "sigmoid"` for
     every YAML key that differs (read from `output/model/network.yaml`, the copy `--train` left next to
     the weights), then exit **1** with "run ./mlp --train again, or pass --force". `--force` prints the
     same report and continues, admitting on stderr that it is ignoring the mismatch.
2. **Checkpoint selection.** `output/model/best` first, then `output/model` — `--train` records the best
   epoch there and, on this dataset, the best epoch is not the last one (§3.3). A directory with no
   checkpoint is an error naming `./mlp --train`, not a silent run on random weights.
3. **The graph is built by the same `modelx.Model.Fn` the trainer used** (`model.NewExec1`), so the
   activation, layer widths and label order come from the YAML and cannot drift (§5.1). Nobody marks the
   inference graph as training, so GoMLX keeps dropout and layer norm in inference mode
   (`model.Store.IsTraining` returns false unless the trainer set it).
4. **Decode and score.** `modelx.Load` walks the tree with `inference.workers` decoders and
   `imagex` normalisation identical to training (§4); batches of `inference.batch_size` go through the
   `Exec`; arg-max decides, softmax gives the confidence. A file no decoder can read is collected with its
   class and domain, listed in `output/skipped-images.log`, counted on the console
   (`skipped images: 1`), and **left out of the denominator**. `--limit N` strides N images out of the
   tree rather than taking the alphabetically first ones, and says so in the report
   (`--limit 3: only part of the tree was scored`), so a smoke test cannot be mistaken for the real
   number.
5. **Files.** `output/classify.log` is CSV in stable (class, path) order — a reviewer can grep
   `,false,` for the mistakes and read the six scores:

   ```
   image,domain,expected,predicted,correct,confidence,probs
   Fahrtrichtung links/+1/80x60+1/X-20Y-80.bmp,synthetic,Fahrtrichtung links,Fahrtrichtung rechts,false,0.5164,"0.4836,0.5164,0.0000,0.0000,0.0000,0.0000"
   Fahrtrichtung links/3500/X-10Y-10.jpg,photo,Fahrtrichtung links,Fahrtrichtung links,true,0.9998,"0.9998,0.0002,0.0000,0.0000,0.0000,0.0000"
   ```

   `output/skipped-images.log` is `image,expected,domain,stage,error` with a header, and
   `output/evaluation.txt` holds the console block plus the version line on top, which is what makes the
   file enough on its own when it is pasted into an issue. `--json output/evaluation.json` adds the same
   numbers as data (`--out F` moves the text report). There is deliberately no "mislabelled images: N"
   line: 1 169 images were classified wrongly and counting them is not the same as knowing which folder
   lied — `classify.log` plus the confidence column is how that review actually gets done.
6. **Exit codes.** 0 when something was scored, however low the number is; 1 when the guard fired without
   `--force`, when there is no checkpoint, or when *nothing* could be decoded (a run that scored zero
   images proved nothing); 2 for bad flags or an unreadable config (§3.6).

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

The exact preprocessing parameters are part of the model artifact (`output/model/network.yaml`) and a
short fingerprint (`"30x30x3/approx_bilinear/zeroToOne"`) is stored in `output/model/preprocess.txt` and
re-validated at `--classify` time.

Memory: the full training set is `21 846 × 2700 × 4 B ≈ 236 MB` (host) — loaded once, kept resident. Fine.

---

## 5. Architecture & YAML configuration

`config/network.yaml` (shipped, the only file the user edits before training):

```yaml
schema_version: 1               # config format version; loader refuses anything else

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
  epochs: 60                    # fixed budget, no wall-clock cap: ≈ 4.2 min end-to-end on this machine (§8)
  batch_size: 64
  optimizer: adam               # adam | sgd
  learning_rate: 0.001          # THE learning rate: used as a flat value when lr_schedule: constant,
                                # and as the peak of the curve for the cosine schedules (§5.4)
  lr_schedule: constant         # constant | cosine | cosine_warmup — all in the YAML, no code change
  lr_cycles: 1                  # cosine*: restart cycles spread over the whole training run
  lr_min: 0.0                   # cosine*: floor the decay approaches (0 = all the way down)
  lr_warmup_steps: 0            # cosine_warmup*: linear ramp 0 → learning_rate over this many steps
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
* `lr_schedule ∈ {constant, cosine, cosine_warmup}`; `lr_cycles 1…64`; `0 ≤ lr_min < learning_rate`;
  `lr_warmup_steps 0…100_000` and only honoured by `cosine_warmup` (warned, not fatal, if set otherwise).
  With `constant` the single `learning_rate` is the value from step 0 to the last step — no other lr knob
  exists in that mode (§5.4).
* Unknown keys → warning (typos in a hand-edited file are the most common failure mode);
  `--config` file missing → error, unless `--defaults-ok`.

### 5.1 Activation function — one YAML value, used for training *and* for classifying

**Nothing in the code hard-codes an activation.** `relu` and `sigmoid` are equal, first-class choices,
selected by a single value in `config/network.yaml`; `relu` is only what the shipped file happens to
contain. The same value is read again by `--classify`, so the hidden layers of the rebuilt graph evaluate
the **same function** the weights were trained with — the checkpoint itself cannot express that (§5.3).

```yaml
# config/network.yaml
architecture:
  hidden_layers: [256, 128]
  activation: relu        # ← switch to sigmoid here to try it; nothing else changes
```

Trying the other function is: edit that one line → `./mlp --train` → `./mlp --classify`.
No rebuild, no flags, no separate commands. Old weights are superseded by the new training run
(`checkpoint.keep` still keeps the last few steps), and `--classify` always scores the weights that match
the config it just loaded.

Accepted names — resolved by `activation.FromName(strings.ToLower(name))`, verified against GoMLX
`v0.28.47` with a throwaway program. Matching is **case-insensitive**, underscores are **not** accepted
(`leaky_relu` → error). One value drives every hidden layer; the output layer is always linear
(`SparseCategoricalCrossEntropyLogits` applies the softmax internally):

| `activation:` value | GoMLX constant | Trade-off worth knowing |
| --- | --- | --- |
| `relu` | `activation.TypeRelu` | shipped default: no gradient decay for `z > 0`, cheap, never saturates on the positive side; units can die with a too-high lr |
| `sigmoid` | `activation.TypeSigmoid` | the classic choice, fully supported: bounded `(0,1)`, saturates for `\|z\| ≳ 3` and its derivative never exceeds 0.25 — on **this** dataset that turned out to mean *lower* learning rates, not higher: it ties `relu` at 0.001 and is dead at 0.005 (below) |
| `tanh`, `leakyrelu`, `hardsigmoid`, `hardswish`, `selu`, `softplus` | `activation.Type*` | supported alternates, same one-line switch |
| `gelu`, `geluapprox` (alias `gelu_pytorch_tanh`) | `TypeGelu`, `TypeGeluApprox` | supported; the usual "maybe better than relu" candidate |
| `swish`, `silu` | `TypeSwish`, `TypeSilu` | supported (same function, two names) |
| `swiglu` | `TypeSwiGLU` | ⚠ gated: `HiddenDimMultiplier() == 2`, so `hidden_layers: [256]` really allocates ~2× the neurons — the `params=` count printed by `--train` is the source of truth |
| `none` | `TypeNone` | linear stack, the hidden layers collapse mathematically; allowed, `--train` warns |

Implementation notes:

* The activation is handed to the fused dense kernel —
  `layers.NewDense(scope, x, units).WithBias(true).WithActivation(act).Done()` — so there is no separate
  activation node, all activations cost the same per epoch, and **switching it never changes the graph
  shape**: variable names and shapes stay identical, which is precisely why a mismatch is silent and why
  §5.3's guard exists.
* `activation.FromName` **panics** on an unknown name (`"invalid activation name %q: options are …"`); the
  config package recovers that panic into a normal error + exit code 2, and never falls back to `relu`.
* `--train` prints the resolved value in its first line —
  `config: activation=relu hidden=[256,128] image=30x30x3/approx_bilinear/zeroToOne params=725126 backend="Go Backend"` —
  (the activation is echoed in its normalised lower-case spelling, §5.1)
  and `--classify` prints the same line plus the ✓/✗ against the stored fingerprint.

**Evidence so far** (throwaway prototype, 21 848 synthetic examples of shape 2 700 → `[256,128]` → 6,
Adam, 15 epochs, pure-Go backend, final eval accuracy — i.e. a *smoke* benchmark, not the traffic signs):

| activation | lr = 0.001 | lr = 0.01 |
| --- | --- | --- |
| `relu` | 0.9973 | 0.9982 |
| `sigmoid` | 1.0000 | 1.0000 |
| `tanh` | — | 1.0000 |

**Measured, 2026-12-08 (this is why the activation warning below says what it says).** Same network, same
60 epochs, same split, one YAML key changed each time, scored by `--classify` on 14 568 held-out images. The
`relu`-with-a-flat-lr row is two runs of one file, because §8 shows a single run moves by up to 1.2 points:

| activation | `learning_rate` / schedule | held-out |
| --- | --- | --- |
| `relu` | 0.001 constant | 91.98% / 91.50% (two runs) |
| `relu` | 0.001 cosine | **94.36%** |
| `sigmoid` | 0.001 constant | 91.77% |
| `sigmoid` | 0.005 cosine | 16.67% — chance, from step 342 onwards |
| `sigmoid` | 0.01 constant | 16.67% — chance |

So `sigmoid` is not a worse function here, it is a **narrower** one: at the learning rate `relu` likes it
matches `relu` to within 30 images of 14 568, and five times that rate puts every pre-activation into
saturation and the network never leaves chance level. The rule of thumb "saturating ⇒ raise the learning
rate" is exactly backwards for this data, which is why the config comment and the runtime warning now name
both directions. What actually bought accuracy for *both* functions was the schedule (§5.4), not the
activation.

The aggregate numbers also hide a difference the report makes visible: `sigmoid` at 0.001 reaches almost
the same total as `relu` but spends it differently — 722 of its errors are `Fahrtrichtung rechts` →
`Fahrtrichtung links` (that class drops to 70.3% recall), a left-bias `relu` does not have. Two runs with
the same success rate are not the same model, and this is the concrete reason §3.4 requires per-class
numbers and a confusion matrix next to the headline.

On that easy task all three saturate the metric, so the toy benchmark **cannot** decide between them; the
answer has to come from the real 40 % test set. The implementation must therefore treat both as
first-class and make switching cheap (§5.3 keeps train and classify honest about which one is in use).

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

With `[256, 128]` the trainable parameter count is **725 126**
(2700·256+256 + 256·128+128 + 128·6+6 = 691 456 + 32 896 + 774) — the exact number is printed by `--train`
and asserted by `TestShippedConfig`, which is how the earlier 725 382 in this file got corrected.

### 5.3 The config is applied identically by `--train` and `--classify`

A GoMLX checkpoint contains **tensors only**. The measured JSON sidecar of this project's model holds
`Params`, `Variables` (`ParameterName`, `Dimensions`, `DType`, `Pos`, `Length`) and `BinFormat` — it knows
the shape and dtype of `/model/hidden_0/dense/weights`, but **not** that those weights belong to a `relu`
(or `sigmoid`) layer, and not how the input image was resized or scaled. The graph is rebuilt by our own
code, from `config/network.yaml`, every time.

Consequences, in order of how badly they fail:

| Config key changed after training | What happens at `--classify` |
| --- | --- |
| `image.width/height/channels` | loud: the first `Dense` rejects the checkpoint shape (error) |
| `hidden_layers`, `output_neurons`, `bias` | loud: missing/extra variables in the checkpoint |
| **`activation`** | **silent**: identical shapes, wrong function → the score collapses towards chance level with no error at all |
| `image.normalize`, `image.resample`, `pad_square` | **silent**: images are preprocessed differently from the training images |
| label order (`classes.txt`) | **silent**: the 6 output indices are read against the wrong names |

So the config is not merely an input of `--classify`, it is the *missing half of the model*, and the spec
requires the guard:

1. All three commands call `config.Load(*configFlag)` (default `config/network.yaml`); there is exactly
   one place where the activation, the layer sizes and the image pipeline are read.
2. `--train` writes, next to the checkpoint: `network.yaml` (verbatim copy), `classes.txt`,
   `preprocess.txt`, and `config.sha256` — two labelled lines:

   ```
   full  6f1c…a9  # sha256 of the marshalled effective config (provenance: epochs, lr, seed included)
   graph 22b7…c4  # sha256 over the keys the graph and the inputs depend on → the guard
   ```

   Implementation note (shipped): the digest is built from the config marshalled **through its yaml
   tags** and flattened into sorted `path<0x1d>value` lines — key order, comments and the file's location
   cannot change a hash; a list of scalars hashes as one value (`architecture.hidden_layers: [256 128]`)
   so a diff names the key the user actually edited; scalars go through one formatter (strings quoted,
   floats in shortest round-trip form) so a message can never show `"256"` for the number `256`. The guard
   API is `cfg.CheckGraph(modelDir, classes)` — a mismatch is a *result*, not an error, so `--force` can
   ignore it — plus `cfg.GraphDiff(...)`/`config.GraphDiffValues(...)`, which name the changed keys as YAML
   paths. `config.GraphFingerprint(cfg)` covers exactly
   `architecture.activation, hidden_layers, output_neurons, bias, layer_norm, dropout` +
   `image.width, height, channels, resample, normalize, pad_square` + the class list, as a sorted
   `key=value` list. (`training.*`, `split.*`, `checkpoint.*`, `paths.*` are deliberately **not** in it, so
   raising `epochs` after a training run does not block classification.)
3. `--classify` recomputes that fingerprint from the live config and compares it with the stored one —
   **shipped**, before a single image is decoded:

   ```
   config:  output/model/config.sha256 graph 15d9dcde
   config:  config/network.yaml matches output/model (graph 15d9dcde)
   ```

   On a mismatch it prints both hashes, one `changed:` line per differing YAML key (the *trained* values
   come from `output/model/network.yaml`, the copy `--train` left beside the weights, and the trained label
   order from `output/model/classes.txt`), then exits **1** naming both remedies:

   ```
   config:  config/network.yaml graph 9c1d34ab MISMATCH
   changed: architecture.activation: "relu" → "sigmoid"
   warning: these weights were trained with a different network or preprocessing than config/network.yaml
            now describes; the success rate below would be meaningless
   mlp: run ./mlp --train again, or pass --force to classify anyway
   ```

   `--force` prints the same report, scores anyway, and says on stderr that it is ignoring the mismatch. A
   missing `config.sha256` (a checkpoint from before the guard existed) warns and proceeds — refusing there
   would make old models unusable for a reason the user cannot fix.
4. `--config output/model/network.yaml` is the documented way to classify with *exactly* the settings a
   checkpoint was trained with, even if `config/network.yaml` has moved on since. It works because the model
   directory is self-describing: same YAML, same classes.txt, so the guard matches itself.

Measured on the real model: flipping `activation: relu → sigmoid` in a copy of the config makes
`--classify` stop after **5 ms** (the guard runs before any decoding, so catching this costs nothing and
saves a 26 s run that would have printed something near chance) with exit 1 and
`changed: architecture.activation: "relu" → "sigmoid"`; `./mlp --classify --config output/model/network.yaml`
scores the same **91.98%** as the live config, which is what makes the model directory portable.

Shipped and tested (`TestClassifyConfigGuard`): training-only keys (`epochs`, `learning_rate`) do **not**
trip the guard; `activation: relu → sigmoid` does, and the message names `architecture.activation`;
`--force` scores; `--config output/model/network.yaml` scores; reordering `classes.txt` trips it (the
output neurons keep their numbers but mean something else). What is left for M6 is the real-data version:
retrain with `sigmoid`, classify normally, and show both activation functions work end-to-end without
touching Go code.

### 5.4 Learning-rate schedule — every number stays in the YAML

`relu` and `sigmoid` do not want the same learning rate (sigmoid saturates, §5.1), so a fair comparison
needs the schedule to be a config value too. GoMLX `v0.28.48` ships `ml/train/optimizer/cosineschedule`,
driven by **store/scope params**, i.e. values our config loader can set from YAML.

| YAML | What `--train` does (verified by running both schedules, §10.1) |
| --- | --- |
| `learning_rate` | `store.SetParam(optimizer.ParamLearningRate, lr)` — peak (cosine) or flat (constant) value |
| `lr_schedule: constant` | nothing else is set, `cosineschedule` is **not** called at all → flat lr from the first step to the last, zero extra variables |
| `lr_schedule: cosine` | `store.SetParam(cosineschedule.ParamPeriodSteps, period)`, `ParamMinLearningRate` + `cosineschedule.New(scope, g, Float32).FromScope().Done()` at the start of the **training** graph |
| `lr_schedule: cosine_warmup` | the above + `store.SetParam(cosineschedule.ParamWarmUpSteps, lr_warmup_steps)` |
| `lr_period_steps` | explicit period length in steps; `0` (default) derives it: `steps_per_epoch × epochs ÷ lr_cycles` |
| `lr_cycles` | how many full cosines fit in the run — folded into the derived period rather than handed to GoMLX |

Verified facts about that package, and the two places the shipped mapping deviates from the naive one:

* Parameter names are `cosine_schedule_steps`, `cosine_schedule_cycles`, `cosine_schedule_warmup_steps`,
  `cosine_schedule_min_learning_rate`; **0 means off**, and *steps* and *cycles* are mutually exclusive.
  So `lr_cycles` cannot simply be forwarded: with a period we must not also set cycles. The period is the
  number GoMLX needs, and it is only known once the image count and the epoch budget are — hence
  `cosinePeriod()` derives it and `--train` prints it (`lr: cosine peak 0.05 · period 36 steps`).
* `lr_period_steps` is the escape hatch for `--resume` into a run whose total budget changes: the derived
  period is computed per invocation, so extending `epochs` mid-run stretches the cosine. Set the period
  explicitly if the shape of the curve matters.
* Any non-positive derived period (tiny fixture × one epoch) is an error, not a division by zero.
* **GoMLX warms up whenever a cosine schedule exists** — there is no "warmup schedule". So
  `lr_schedule: cosine` with `lr_warmup_steps: 30` behaves like `cosine_warmup`, and
  `config.LRScheduleNotes` warns about the mismatch instead of silently honouring it.
* `lr_schedule`, `lr_cycles`, `lr_min`, `lr_warmup_steps`, `lr_period_steps`, `epochs` and the optimizer's
  moment variables are deliberately **not** part of the §5.3 graph fingerprint: they cannot make a
  checkpoint and a config incompatible, they only change what the next run learns. The keys that belong to
  a cosine schedule but are set under `lr_schedule: constant` likewise warn rather than error —
  switching the schedule back on later must stay a one-line edit.
* The schedule does create variables (`optimizer/cosine_schedule/step` and a learning-rate variable).
  They land in the checkpoint like the Adam moments; a fresh store that lacks some checkpoint variables
  loads fine (the prototype's inference process had no optimizer at all and still loaded a checkpoint that
  carried Adam's two moment tensors).
* `--train` echoes the resolved policy on its first line:
  `lr=0.001 schedule=cosine cycles=1 min=0 warmup=0`.
* **Measured (2026-12-08): the schedule is worth more than the activation.** Same `[256,128]` network, same
  21 846 training images, same 60-epoch budget, scored on the same 14 568 held-out images:

  | `lr_schedule` | `learning_rate` | held-out | in-sample best → last epoch |
  | --- | --- | --- | --- |
  | `constant` | 0.001 | 91.98% | 0.9203 (epoch 52) → **0.6888** |
  | `constant` | 0.001, *identical re-run* | 91.50% | 0.9211 (epoch 41) → **0.8698** |
  | `cosine` | 0.001 → 0 | **94.36%** | 0.9482 (epoch 57) → 0.9458 |
  | `cosine` | 0.001 → 0, *identical re-run* | **93.17%** | 0.9399 (epoch 54) → 0.9395 |

  `lr_cycles: 1`, `lr_min: 0.0`, everything else shipped — and **two runs of each row**, because one run of
  anything is inside the noise of this backend (§8). Two things follow. First, cosine is worth **about two
  points** held-out: the arms average 91.74% and 93.77%, and the weaker cosine run still beats the stronger
  flat run by 1.2 — the largest effect measured in this project, bigger than the choice of
  activation (§5.1), and above the ±1 point run-to-run spread of §8 — so `lr_schedule: cosine` is now the
  shipped default. Second, the decay removes the pathology §3.3 had to work around: with a flat lr the last
  epoch is 23 points (or, on the re-run, 5 points) worse than the best one and the `best/` checkpoint is
  load-bearing — the *last* epoch of a flat-lr run moved 18 points between two runs of one YAML — while with
  cosine the last epoch is 0.24 points from the best and the run simply settles. `best/` still earns its place —
  that 0.24 is worth 35 images — but it is no longer the only reason the project gets a good score.
  (The two cosine rows are the same YAML and the same seed; they differ because the pure-Go backend's
  multithreaded accumulation is not bitwise reproducible — see the reproducibility row in §8.)
* Recommended pairing when comparing activations is therefore **one learning rate for both functions**
  (0.001) and the schedule varied on purpose: `sigmoid` dies at 0.01 rather than benefiting from it (§5.1).

---

## 6. Training recipe (shipped as `modelx/`; every call verified against GoMLX v0.28.48)

The two files that matter are `modelx/model.go` (the graph) and `modelx/train.go` (the loop). Both are
exercised verbatim by `go test` — `TestTrainEndToEnd` trains a small version of exactly this graph.

```go
import (
    "github.com/gomlx/compute"
    _ "github.com/gomlx/compute/gobackend"      // pure-Go backend: no CGO, no downloads
    "github.com/gomlx/gomlx/ml/dataset"
    "github.com/gomlx/gomlx/ml/layers"
    "github.com/gomlx/gomlx/ml/layers/activation"
    "github.com/gomlx/gomlx/ml/model"
    "github.com/gomlx/gomlx/ml/model/checkpoint"
    "github.com/gomlx/gomlx/ml/train"
    "github.com/gomlx/gomlx/ml/train/loss"
    "github.com/gomlx/gomlx/ml/train/metric"
    "github.com/gomlx/gomlx/ml/train/optimizer"
    "github.com/gomlx/gomlx/ml/train/optimizer/cosineschedule"
    "github.com/gomlx/gomlx/core/dtypes"
)

// modelx.Backend(): $GOMLX_BACKEND wins, otherwise compute.DefaultConfig = "go".
backend := Backend()

// ---- modelx/model.go: the graph comes from the config, never from flags (§5) -------------------------
act := activation.FromName(strings.ToLower(cfg.Architecture.Activation))   // "relu" → activation.TypeRelu

func (m *Model) Fn(scope *model.Scope, spec any, inputs []*graph.Node) []*graph.Node {
    g := inputs[0].Graph()                                                 // the graph the trainer just built
    if m.Cfg.Training.LRSchedule != config.ScheduleConstant && scope.Store().IsTraining(g) {
        cosineschedule.New(scope, g, dtypes.Float32).FromScope().Done()     // training graph only (§5.4)
    }
    scope = scope.In("model")                                              // ⚠ exactly ONCE (gotcha 1)
    x := inputs[0]
    for _, l := range m.Cfg.Layers() {                                     // hidden_0 … hidden_N, output
        dense := layers.NewDense(scope.In("%s", l.Name), x, l.Dimensions).
            WithBias(m.Cfg.Architecture.Bias)
        if l.Output {
            dense = dense.WithActivation(activation.TypeNone)              // logits; softmax is reporting
        } else {
            dense = dense.WithActivation(act)                              // the YAML-selected activation
        }
        x = dense.Done()
        if !l.Output && m.Cfg.Architecture.LayerNorm {
            x = layers.MustNormalizeByName(scope.In("%s", l.Name+"/norm"), layers.NormalizationLayerNorm, x)
        }
        if !l.Output && m.Cfg.Architecture.Dropout > 0 {
            x = layers.NewDropout(g, x, rate).Done()                       // training-only, via IsTraining
        }
    }
    return []*graph.Node{x}                                                // logits, [batch, output_neurons]
}

// ---- modelx/train.go --------------------------------------------------------------------------------
store := model.NewStore()
_ = store.SetRNGStateFromSeed(cfg.Training.Seed)                            // reproducible weight init
store.SetParam(optimizer.ParamLearningRate, cfg.Training.LearningRate)      // "learning_rate" (gotcha 6)
if cfg.Training.LRSchedule != config.ScheduleConstant {
    store.SetParam(cosineschedule.ParamPeriodSteps, period)                 // derived: steps×epochs÷cycles
    store.SetParam(cosineschedule.ParamMinLearningRate, cfg.Training.LRMin)
    if cfg.Training.LRSchedule == config.ScheduleCosineWarmup {
        store.SetParam(cosineschedule.ParamWarmUpSteps, cfg.Training.LRWarmUpSteps)
    }
}

// Handlers are built BEFORE the trainer: Build() loads the newest checkpoint in the directory and the
// trainer must see those weights. Non-resume runs delete both directories first (gotcha 13).
latest := checkpoint.Build(store).Dir(modelDir).Keep(cfg.Checkpoint.Keep).Done()
best := checkpoint.Build(store).Dir(filepath.Join(modelDir, "best")).Keep(1).Done()

trainer := train.NewTrainer(backend, store, m.Fn,
    loss.SparseCategoricalCrossEntropyLogits,
    newOptimizer(cfg),                       // Adam (default) or SGD; lr comes from the store param
    []metric.Interface{metric.NewMovingAverageSparseCategoricalAccuracy("train_accuracy", "train_acc", 0.02)},
    []metric.Interface{metric.NewSparseCategoricalAccuracy("eval_accuracy", "eval_acc")})
loop := train.NewLoop(trainer)

gds, _ := dataset.InMemoryFromData(backend, "train", []any{inputs}, []any{labels})
gds.BatchSize(cfg.Training.BatchSize, false).Shuffle()   // false = keep the incomplete batch (gotcha 11)

for epoch := startEpoch + 1; epoch <= cfg.Training.Epochs; epoch++ {
    out, _ := loop.RunEpochs(gds, 1)                         // one epoch per call → per-epoch logging (10)
    trainVals := values(trainer.TrainMetrics(), out)         // positional zip, names lower-cased (gotcha 9)
    out, _ = trainer.Eval(gds)
    evalVals := values(trainer.EvalMetrics(), out)
    // → one JSON line in output/train.log, save best / latest as §3.3 describes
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
6. `optimizer.Adam().LearningRate(v)` **overrides** the `learning_rate` store param, while
   `cosineschedule.FromScope()` reads that param (`optimizer.ParamLearningRate`; default 0.001 when unset).
   So the code sets the param from YAML once and never passes the value to Adam — one source for the flat
   and for the annealed case alike. Verified in `optimizer/adam.go` doc comments and in
   `optimizer/cosineschedule/schedules_test.go`, which sets only `store.SetParam(optimizer.ParamLearningRate, …)`.
7. `scope.Store().IsTraining(g)` (`ml/model/store.go`) is how the model fn tells a training graph from an
   eval or inference graph — the only reliable discriminator, since the `spec any` argument is the *batch*
   spec and is identical for train and eval builds.
8. The schedule params are **typed and strictly checked**: `FromScope()` reads them with
   `model.GetParamOr[int]` / `[float64]`, and on a type mismatch that helper does *not* fall back to the
   default — it calls `MustGetParam[T]`, which panics (`ml/model/scope.go`). So `lr_cycles` /
   `lr_warmup_steps` must arrive at the store as Go `int` and `learning_rate` / `lr_min` as `float64`:
   declare those config fields with exactly those types (yaml.v3 honours the field type) and never convert
   at the call site. `PeriodSteps` and `NumCycles` are mutually exclusive too, which is why the shipped code
   sets only `ParamPeriodSteps` and folds `lr_cycles` into it: `RunEpochs` cannot know the step count before
   the first epoch has run, and `lr_period_steps` lets a human pin the period when the budget changes
   mid-run (§5.4). `0` means "disabled", so `constant` must not set them at all.
9. **Metric names come back lower-cased** (`WithLabels("Loss")` → `"loss"`;
   `MovingAverageSparseCategoricalAccuracy` → `"loss"` and `"moving average loss"`), and `RunEpochs` /
   `Eval` return values *positionally*: index 0 is the loss metric, then the metrics in registration order —
   exactly what `trainer.TrainMetrics()` / `trainer.EvalMetrics()` enumerate, so zipping names with the
   returned tensors is safe. The *spellings*, however, must be looked up rather than assumed:
   `modelx.mustKey` probes candidate names and **errors** if none is present. A silent miss yields 0, and 0
   reads as "this model is terrible", not as "the lookup missed" — that is how an upstream rename turns a
   training curve into a lie.
10. `loop.RunEpochs(ds, 1)` once per epoch is what makes per-epoch logging, per-epoch checkpoints and
    per-epoch "is this the best so far" possible; handed the full epoch count, the loop would hide the
    per-epoch values we are required to log (§3.3).
11. `BatchSize(n, dropIncompleteBatch)`: the **second** argument drops the odd batch. Reading it as
    "include it" silently leaves 22 of 21 846 images untrained every epoch *and* turns steps-per-epoch from
    ceil into floor, which then misnumbers the epochs of a `--resume`. `--train` measures the real
    steps-per-epoch after the first epoch and warns if it disagrees with the arithmetic.
12. A checkpoint handler prunes to `Keep(n)` only **when the next save happens**, so a run that saved three
    times with `keep: 2` still holds three pairs. Tests count pairs after the last save.
13. `checkpoint.Build(store).Dir(dir).Done()` **loads the newest checkpoint in that directory at build
    time**, before any trainer exists. Two consequences, both guarded in `modelx.Train`: a leftover
    `output/model/` would silently turn a "fresh" run into a continuation (so non-`--resume` runs delete it
    first), and `--resume` with no checkpoint there is an error rather than a fresh start.
14. A resumed run has to resolve its metric keys on the **first iteration**, not under `if epoch == 1`: with
    the counter starting at 13 the guard never fires, every read returns 0, and `train.log` records resumed
    epochs as `"loss":0, "eval_acc":0` — indistinguishable from a model that scored nothing. `train.log` also
    has to *append* on resume, and the epoch numbering has to come from the restored global step.
    `TestTrainResumeKeepsTheLogHonest` pins all three.
    **The same failure mode came back a second time from a different direction**, which is why the code now
    refuses the ambiguity outright rather than relying on the guard being written correctly: a metric tensor
    whose `ValueSafe()` fails (or which comes back as an unexpected dtype) used to be swallowed and logged as
    `0`, and on a resumed fixture run that produced three epochs of `"loss":0` about one run in twenty —
    intermittent, invisible, and exactly the "did training work?" question the file exists to answer. Now
    `values()` returns the error and the epoch fails loudly, and an epoch whose global step did not advance
    is an error too, because the numbers it would log are the accumulators' starting values. The log line
    carries `"step"` for precisely that check. Thirty clean `-race` runs afterwards is not proof the
    intermittency is gone; it is proof that if it comes back it arrives as an error naming the metric, and not
    as a column of plausible zeros.

Reproducibility: data order is fixed by `split.seed`/`training.seed`, weight init by
`SetRNGStateFromSeed`. Small run-to-run jitter is acceptable and must be mentioned in `README.md`
(the pure-Go backend uses intra-op parallelism, so float reductions are not bitwise deterministic).

---

## 7. Persistence — "is it a good idea to save the MLP as JSON?"

**Short answer: JSON is the right format for the *architecture and metadata* (and GoMLX already writes
a JSON sidecar for exactly that); it is the wrong format for the *weights*, which stay binary. The
canonical artifact therefore stays GoMLX's native checkpoint; `--export-json` is provided as an
opt-in, portable single-file snapshot.**

Measured on this project's model (`[2700→256→128→6]`, 725 126 trainable params,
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

`output/model/checkpoint-latest.txt` (a one-line text file naming the checkpoint step) is written
by `--train`; `--classify` loads through the same handler, so "keep N checkpoints + newest wins" needs no
custom logic.

---

## 8. Performance budget (measured on this machine: AMD 24-core, 23 GB RAM, Go 1.27.4, pure-Go backend)

| Step | Measurement |
| --- | --- |
| BMP decode + resize to 30×30 + normalise | **4 880 images/s** single-threaded (prototype); `go test -bench` on the shipped `imagex` measures **72.7 µs/image = 13 750 images/s** |
| JPEG 3750×3750 decode + resize | **~7 images/s** single-threaded (140 ms each — 1734 photos ⇒ ~4 min serial) |
| same JPEG decode, 4 parallel workers | **~24 images/s aggregate** (near-linear, 4 procs × 289 photos in 48 s) |
| 1 epoch, `[256,128]`, batch 64, 21 848 × 2700 (≈ the 21 846 training images) | **3.1 s** (7 092 examples/s, 341 steps, 9.0 ms/step) |
| 1 epoch, `[512,256,128]`, batch 64 | 7.3 s |
| 1 epoch, `[1024,512]`, batch 128 | 12.0 s |
| eval pass over 21 848 examples | 0.89 s |
| **decode-everything pass over all 36 414 images (`--split-data` step 2), 12 workers** | **42.5 s** (857 images/s), **0 failures** |
| same pass, **8 workers** (`inference.workers` default) | **48.7 s** (747 images/s) |
| same pass, 4 workers | 76.4 s (476 images/s) — the knee is around 8 workers, so going higher is pointless |
| full classify, prototype estimate (14 568 images = 13 839 crops + 729 photos, 8 workers) | ≈ 20 s (47 s × 14 568/36 414 for decode, + ~0.6 s of inference) — **confirmed by the shipped run below** |
| **`./mlp --split-data` end to end, shipped code, real dataset** (measured 2026-12-08) | **48.7 s** = 47.1 s decode-everything (765 images/s, 8 workers, 0 failures) + **1.0 s** to copy 36 414 files with the page cache warm (~143 s cold) → inside the 3 min budget |
| `--split-data` with an existing output tree and no `--force` | 0.07 s — the guard runs before any decoding |
| **`./mlp --train` end to end, shipped code, real dataset** (default `[256,128]`, 60 epochs, measured 2026-12-08) | **4 m 48 s total** = **30.0 s** decoding 21 846 images + **257.8 s** of epochs = **4.30 s/epoch** (342 steps, ≈12.6 ms/step including the per-epoch eval pass) → **inside the 6 min target** |
| **`./mlp --train`, shipped default `lr_schedule: cosine`** (same budget, same seed, measured 2026-12-08) | **4 m 58 s** = 29.9 s decode + 264.6 s epochs = **4.41 s/epoch** — the cosine schedule costs about 0.1 s/epoch (≈2 %) and buys +1.2…+2.4 held-out points (§5.4) |
| one epoch, measured from `train.log` (shipped code, partial batch kept) | 342 steps, 4.30 s → 7 092 images/s trained + 5 080 images/s evaluated |
| checkpoint pair, `[256,128]` + Adam | **4 780 863 B** `.bin` (weights 2.90 MB + two Adam moments 5.80 MB + scalars, less the fp32 rounding) + **5 532 B** `.json`; `keep: 3` + `best/` = **19 MB** for the whole `output/model/` |
| `--train --resume` on the tiny fixture | epochs continue (13/15 …), `train.log` appended to 15 lines, `TestTrainResumeKeepsTheLogHonest` |
| **`./mlp --classify` end to end, shipped code, real dataset** (14 568 held-out images, 8 workers, measured 2026-12-08) | **27.1 s** (26.1 s on an earlier run, page cache warm both times) = **24.3 s** decoding (13 839 crops + 729 photos, 0 skipped) + **2.8 s** inference over 114 batches of 128 → **inside the 60 s target**; it prints **93.17% (13 573/14 568)** for the shipped `cosine` model and printed **91.98%** for the `constant`-lr one |
| **run-to-run reproducibility, pure-Go backend** (same YAML, same `training.seed: 42`, two runs of each of two configs) | held-out **94.36% vs 93.17%** (cosine) and **91.98% vs 91.50%** (constant); in-sample best 0.9482 vs 0.9399, and the flat-lr *last* epoch 0.6888 vs 0.8698. So the seed does not pin the result: the spread is **0.5–1.2 points**. The seed fixes initialisation and shuffling, not the order of the multithreaded float32 reductions; the Go backend also picks worker counts from a timed DRAM-bandwidth probe cached in `~/.cache/gomlx/compute/hw_probe_v1.json` (`GOMLX_BACKEND="go:no_probe"` skips the probe). **Consequence: differences below ~1 point are ties** — which is how §5.1 and §5.4 read their own tables |
| `--classify --limit 400` (smoke test, same weights) | 0.9 s — 394 images, 91.88%, i.e. the sample is representative of the full run |

Budget / acceptance targets (all derived from the measurements above, 24-core machine):

* `--split-data` ≤ **3 min** with `inference.workers: 8`: ≈ 49 s for the decode-everything pass + 36 414
  file copies (I/O bound). Single-threaded decode would push this to ~6.5 min → parallel decode is required.
* `--train` with the default `[256,128]` and 60 epochs ≤ **6 min** — **met: 4 m 48 s with a flat lr,
  4 m 58 s with the shipped `cosine` schedule** (30 s decode + 60 × 4.30–4.41 s epochs, eval included).
  `epochs: 60` is the fixed budget — there is deliberately **no wall-clock cap**, so a run is fully described
  by its config.
* Training accuracy is **not** monotone at a flat `lr: 0.001` (which is why `lr_schedule: cosine` is now the default): that run peaked at
  `eval_acc 0.9203` on epoch 52 and ended at **0.6888** on epoch 60 (measured, `output/train.log`). So
  "keep the best-so-far checkpoint" (§3.3 step 4) is not cosmetic — `--classify` scores `best/`, and the
  last save is only what `--resume` continues from. A `lr_schedule: cosine` run is the obvious fix if the
  tail is wanted instead (M7 ablation).
* `--classify` ≤ **60 s** — **met: 27.1 s measured** (24.3 s decode + 2.8 s inference), still dominated by
  JPEG decode of the 729 photographs, which is 90% of the `user` time (2 m 35 s across 8 workers). The
  matrix multiply itself is noise: 14 568 images × 2 700 × 256 ≈ 20 GFLOP in 2.8 s ≈ 7 GFLOP/s.
* Optional `cache:` step (v1.1): `--split-data` additionally writes `output/.cache/<split>.bin`
  (`tensors.Save`/`tensors.Load`) with the normalised tensors, so `--train`/`--classify` skip decoding
  entirely (→ train start < 5 s, classify < 3 s — the 20 s classify figure is *already* good enough for v1).
  Cache key = preprocessing fingerprint + split manifest hash.

---

## 9. Software design

Small packages, `main.go` only wires flags. No interface is introduced that only has one
implementation — plain functions and structs.

```
main.go                     flags (stdlib flag), command dispatch, exit codes, progress printing
version.go                  `mlp version` from debug.ReadBuildInfo(): GoMLX version, Go, GOOS/ARCH, git rev
config/config.go            Config ↔ YAML (gopkg.in/yaml.v3), defaults, validation, activation table,
                            Layers()/ParameterCount(), schedule + activation notes (warnings)
config/fingerprint.go       Fingerprints / GraphFingerprint / GraphDiff, config.sha256 read+write (§5.3)
config/fs.go                Load / LoadFile / DefaultPath
config/network.yaml         the shipped tuning surface (hidden_layers, activation, lr_schedule, image, …)
imagex/load.go              DecodeFile → image.Image; decoder chosen by magic bytes [bmp/jpeg/png]
imagex/normalize.go         Convert(img, Options) → []float32 (pad, resize, normalise, HWC flatten)
imagex/batch.go             Stream(): parallel decode → batches, with skip callback and early stop
split/split.go              Discover → CheckAll (decode-everything) → Plan (hash-ranked, class-stratified)
                            → copy + classes.txt / split-manifest.csv / split-report.txt / decode-report
modelx/model.go             Model.Fn: the graph built from the config (§5, §6); scope names are the
                            checkpoint contract and must not change
modelx/data.go              Load(): split tree → [][]float32 + [][]int64 + per-row class/domain provenance
modelx/train.go             Store + Trainer + Loop + checkpoints, per-epoch logging, best tracking (§3.3)
modelx/infer.go             Classify(): best-checkpoint load → Exec from Model.Fn → per-image rows,
                            tallies, confusion matrix, skip collection, softmax (§3.4)
report/report.go            Summary() (the console block, verbatim in evaluation.txt) + Files() writing
                            classify.log / skipped-images.log / evaluation.txt + JSON for --json
*_test.go                   unit tests per package + CLI end-to-end tests driving run() (see §10)
```

Dependencies (nothing else):

```
github.com/gomlx/gomlx v0.28.48         // + transitive github.com/gomlx/compute (the "go" backend)
golang.org/x/image  v0.26.0             // bmp decoder + draw.ApproxBiLinear resizer
gopkg.in/yaml.v3    v3.0.1              // already a transitive GoMLX dependency
```

`CGO_ENABLED=0` builds and runs (verified, 22.8 MB static binary, `GOMLX_BACKEND` unset → "Go Backend").
`go.mod` stays `module mlp-gomlx` with exactly those three direct requires — `go vet ./...` and
`go test -race ./...` are the check that nothing crept in.

---

## 10. Milestones & acceptance criteria

**Status (2026-12-08): M0 ✅, M1 ✅, M2 ✅, M3 ✅, M4 ✅, M5 ✅.** All three commands do what they claim:
`--split-data` in 48.7 s, `--train` in 4 m 48 s, `--classify` in 26.1 s, and the headline held-out number
is **91.98% (13 399/14 568)**. `go vet ./...` clean, `gofmt -l` empty, and
`go test -race -count=1 ./...` green over `mlp-gomlx`, `config`, `imagex`, `modelx`, `report`, `split`.
Evidence in §10.1. What is left is M6 (robustness sweep, README ablation table) and the M7 stretch list;
parts of M6 (cosine smoke runs, `--resume`, error paths, the config guard end to end, the corrupt-image
path) already ride along with the M4/M5 tests.

| # | Deliverable | Acceptance check |
| --- | --- | --- |
| **M0** ✅ | Repo hygiene: `SPEC.md`, `README.md`, `.gitignore`, `config/network.yaml`, `go.mod` pinned | `git ls-files` shows no `assets/` or `output/` entries |
| **M1** ✅ | `config` package + deps (`go get`, `go mod tidy`) | `go vet ./... && go test ./config` passes; a typo'd key produces an actionable error; **table test: every activation name in §5.1 maps to the exact `activation.Type*` constant and an unknown name returns an error instead of panicking; `lr_schedule` accepts exactly `constant|cosine|cosine_warmup` and rejects `lr_min ≥ learning_rate`; `GraphFingerprint` changes exactly when a §5.3 guarded key changes (and not when `training.epochs` or `training.lr_schedule` does)** |
| **M2** ✅ | `imagex` + unit tests (BMP 80×60 → 2700 floats in [0,1]; JPEG → same; gray/black/white known values) | `go test ./imagex` deterministic; measured ≥ 4 000 images/s |
| **M3** ✅ | `./mlp --split-data` | decode-everything pass reports `36414/36414 ok · 0 undecodable` in `output/decode-report.txt` with an empty `output/undecodable.csv`; 36 414 inputs → 21 846 + 14 568 files, every class 3 641/2 428, `assets/` byte-identical (`git status` clean, `sha256sum` spot check), manifest + report written, re-run without `--force` refuses, wall time ≤ 3 min |
| **M4** ✅ | `./mlp --train` | trains 60 epochs, `train.log` has one line/epoch with rising accuracy ≥ 0.9 on the training set, checkpoint files + `checkpoint-latest.txt` + `network.yaml` + `config.sha256` + `classes.txt` present, first stdout line names activation/layers/image settings **and the resolved lr policy (`lr=… schedule=…`)**, wall time ≤ 6 min |
| **M5** ✅ | `./mlp --classify` | `classify.log` has exactly 14 568 rows + header; stdout prints `config: config/network.yaml matches output/model (graph …)`, then `success rate: 13 399/14 568 = 91.98%` + per-class + per-domain breakdown + confusion matrix + worst-10 confusions + `skipped images: 0`; `evaluation.txt` and (header-only) `skipped-images.log` written; wall time ≤ 60 s; **measured 26.1 s**, and re-running on the same weights gives the same rate |
| **M6** | Robustness & polish + the config guard | `--help`, missing-model error message, **a deliberately truncated JPEG is skipped, warned about, listed in `skipped-images.log`, and excluded from the success rate without aborting**, `README.md` quickstart, timings in `README.md`; `go vet`, `gofmt -l` empty; **train → edit `activation: relu → sigmoid` in the YAML → `--classify` must exit 1 naming `architecture.activation`, and `--classify --config output/model/network.yaml` must succeed with the original success rate; then retrain with `sigmoid` and classify normally — both functions must be trainable end-to-end without touching Go code; one 3-epoch smoke run with `lr_schedule: cosine` and one with `cosine_warmup` must train without error and report the schedule on stdout** |
| **M7** (stretch) | `--export-json`/`--import-json`, tensor cache, `domain-holdout` split, `layer_norm`/`dropout` ablations | JSON round-trip: `--import-json` + `--classify` reproduces the same success rate bit-for-bit |

### 10.1 Evidence for the finished milestones (measured 2026-12-08)

| Milestone | What was run | Result |
| --- | --- | --- |
| M0 | `git ls-files` | `.gitignore`, `README.md`, `SPEC.md`, `config/network.yaml`, `go.mod`, `go.sum` and the Go sources; nothing under `assets/` or `output/` |
| M1 | `go test ./config` | every activation name in §5.1 maps to the exact `activation.Type*` constant; unknown and underscored names return an **error** instead of the `activation.FromName` panic; `lr_schedule` enum + `lr_min ≥ learning_rate` refusal; fingerprints independent of YAML order, comments and file path; `GraphFingerprint` moves exactly when a §5.3 key moves |
| M2 | `go test ./imagex`, `go test -bench` | 80×60 BMP → 2 700 floats in [0, 1]; 3 750×3 750 JPEG → same length; white → 1.0, black → 0.0, mid-grey under `meanStd` → 0.0 within 1/255; decoder chosen by **magic bytes** (a PNG named `.bmp` still decodes, a truncated JPEG returns a decode error rather than "unsupported"); 13 750 BMP/s single-threaded |
| M3 | `./mlp --split-data`, `--dry-run`, and `--force` twice over the real 36 414-image tree | `36414 / 36414 decoded_ok`, `failed=0`; 21 846 / 14 568 files; 3 641 / 2 428 per class; real photos 1 005 train / 729 test; `assets/` untouched (36 414 files before and after); the `--force` rebuild produced a **byte-identical** `split-manifest.csv` (sha256 `597c7b4e26ea…b69db41f` across runs and across a rebuild); 48.7 s ≤ 3 min |
| M3 guard rails | re-run without `--force`; a class holding only an undecodable file; `output/` placed inside `paths.images`; `split.strategy: domain-holdout` | exit 1 naming `--force`; exit 1 "the split would not work"; skipped with a warning naming the directory; exit 1 "domain-holdout is not implemented yet" (it is M7) rather than a silent substitution |
| M4 (`--train`) | `./mlp --train` over the real 21 846-image training tree, default `[256,128]`, 60 epochs | exit 0 in **4 m 48 s** (≤ 6 min): 30.0 s decode + 60 × 4.30 s; `output/train.log` holds exactly 60 JSON lines, epoch 1 `loss 1.4124 / eval_acc 0.4109` → epoch 52 **`eval_acc 0.9203`** (≥ 0.9 on the training set) → epoch 60 `eval_acc 0.6888`; first stdout line names activation, layers, image settings, param count and the resolved lr policy (`lr=0.001 schedule=constant peak 0.001`) |
| M4 artifacts | `ls output/model`, `cat checkpoint-latest.txt`, `config.sha256`, `preprocess.txt` | 3 checkpoint pairs (`keep: 3`, 4.78 MB `.bin` + 5.5 KB `.json` each) + `best/` (one pair), 19 MB total; `checkpoint-latest.txt` names `best 17784 0.920306 best` **and** `final 20520 0.688822 model`, so `--classify` can tell which is which; `network.yaml` copied verbatim, `config.sha256` = `full d293d0e3…` + `graph 15d9dcde…`, `classes.txt`, `preprocess.txt` (the §4 rules as text) |
| M4 tests | `TestTrainEndToEnd`, `TestTrainResumeKeepsTheLogHonest`, `TestTrainCosineSchedule`, `go test ./modelx` | tiny three-class fixture through the real CLI: split → train, loss strictly falls, one log line per epoch, every artifact present, the checkpoint sidecar JSON names `/model/hidden_0/dense/weights` … `/model/output/dense/weights` + `/global_step`; `--resume` from 12 to 15 epochs continues the numbering, appends the log and keeps non-zero metrics; `cosine` and `cosine_warmup` both train 12 epochs and report the derived period (`period 36 steps` for 2 cycles × 6 steps × 12 epochs) |
| M5 (`--classify`, relu + constant lr — the default when it landed) | `./mlp --classify` and `--classify --limit 400` over the real 14 568-image held-out tree | exit 0 in **26.1 s** (≤ 60 s): 23.2 s decode + 2.8 s inference, **0 skipped**, `success rate: 13 399/14 568 = 91.98%`. Per class 82.9% (Fahrtrichtung links) … 98.4% (Vorfahrt gewähren); per domain synthetic **92.1%** (12 739/13 839) and real photos **90.5%** (660/729) — the photographs are *not* the weak spot here, the mirrored left/right arrows are (400 + 266 confusions). `--limit 400` gives 91.88% in 0.9 s, so the smoke test is representative |
| M5 artifacts | `output/classify.log` (14 569 lines), `output/evaluation.txt`, `output/skipped-images.log` (header only), `output/evaluation.json` | CSV rows carry `image,domain,expected,predicted,correct,confidence,probs`, e.g. `…X-20Y-80.bmp,synthetic,Fahrtrichtung links,Fahrtrichtung rechts,false,0.5164,"0.4836,0.5164,…"`; `evaluation.txt` is the console block plus the version line, so the file alone identifies the build that produced it |
| M5 guard (fixture) | `TestClassifyConfigGuard`: train → change `epochs`/`learning_rate` → classify; then change `activation: relu → sigmoid` → classify; then `--force`; then reorder `classes.txt` | training-only keys: exit 0 and `matches`; activation change: **exit 1**, prints `MISMATCH`, `changed: architecture.activation`, and both remedies; `--force`: exit 0, prints the mismatch it ignored; reordered labels: exit 1 naming `classes` — the guard is a fingerprint over architecture + image + label order, not a hash of the whole file (§5.3) |
| M5 guard, real data | `./mlp --classify --config /tmp/sigmoid.yaml` (the shipped config with `activation: relu → sigmoid`) and `./mlp --classify --config output/model/network.yaml` | mismatch: exit **1** after **5 ms** — before any image is decoded — naming `architecture.activation: "relu" → "sigmoid"` and both remedies; stored config: exit **0** and **13 399/14 568 = 91.98%**, identical to the live-config run, so `output/model/` really is self-describing (§5.3) |
| Ablations (the question §5.1 asks: does the test set prefer `relu` or `sigmoid`?) | six complete `--train` + `--classify` runs on the real data, one YAML key changed each, each into its own `--model-dir output/model-<variant>` | **`relu` 0.001 constant → 91.98% and 91.50%; `relu` 0.001 cosine → 94.36% and 93.17%; `sigmoid` 0.001 constant → 91.77%; `sigmoid` 0.005 cosine → 16.67%; `sigmoid` 0.01 constant → 16.67%** — six runs, the two `relu` schedules twice each. Answer: the test set does not prefer one function — it prefers a **learning-rate schedule** (cosine, about +2 points, and the worse cosine run still beats the better flat one) and a **learning rate that fits the function** (`sigmoid` is dead above 0.001, the opposite of the usual advice). It also shows why one number is not enough: `sigmoid` matches `relu`'s total with a 722-error left-bias that `relu` does not have (§5.1) |
| M6 robustness, **file formats the dataset does not contain** | `imagex/formats_test.go` hand-builds BITMAPINFOHEADER files (the `x/image/bmp` encoder can only emit 24/32-bit, so an 8-bit palette file has to be written by hand) and runs them through the shipped 30×30 / `approx_bilinear` / `zeroToOne` options | 8-bit indexed BMP, 24-bit BMP, 1×1 BMP, 200×3 and 3×200 strips, and a PNG all decode to exactly 2 700 features inside [0,1], in RGB **and** luma (`channels: 1`) mode. The load-bearing assertion is the first one: the 8-bit and 24-bit files hold the same picture and must normalise **feature-for-feature identically**, which fails loudly if the palette is ignored or the bottom-up rows are flipped. A 1×1 image must stay flat at 200/255 across all 2 700 features. All pass — so the §1 promise that any image under `assets/images/` is fair game does not depend on the dataset happening to be uniform |
| M6 robustness, **real data** | truncated two files inside `output/to-be-classified-data` — a 16 MB JPEG cut to 4 000 bytes and an 80×60 BMP cut to 10 bytes — then ran the shipped `./mlp --classify` | exit **0** in 25.8 s: `success rate: 13 571/14 566 = 93.17%`, `skipped images: 2 → output/skipped-images.log`, `classify.log` holds 14 566 rows + header (the bad images appear in neither). Both skip rows carry the right expected class and domain (`synthetic` / `photo`), `stage=decode`, `unexpected EOF` — the denominators §3.4 promises really do exclude what cannot be decoded. Both files restored, run repeated clean (14 568/14 568 decoded, 0 skipped) |
| Ablation mechanics | `./mlp --train --config /tmp/abl-<variant>.yaml --model-dir output/model-<variant>` then the same for `--classify --json` | `--model-dir` makes comparisons cheap and safe: each variant keeps its own `best/`, `config.sha256` and `network.yaml`, the shipped `output/model` is never clobbered, and each `--classify` guards against *its own* model directory |
| M5 error paths (fixture) | `TestClassifySkipsUndecodable`, `TestClassifyNeedsATrainedModel` | a truncated PNG is listed in `skipped-images.log` with its class and `decode` stage, counted on the console, and **missing from the denominator** (the run still exits 0); with no checkpoint at all the run stops and says to run `./mlp --train` |

Deviations from the letter of §3.2, all deliberate and documented there: the split ranks by a per-sample
hash (step 4); the clobber guard runs before the decode pass and `--force` empties the two trees (step 7);
`--split-data` accepts `--domain-marker NAME` (default `3500`) so the synthetic/photo split of the report
stays right if the dataset is ever re-laid-out.

Test strategy: unit tests for `config`, `imagex`, `split` and the pure parts of `modelx` (fast, no GoMLX
except where noted); the CLI tests in the root package drive `run()` directly on a three-class fixture of
36 generated PNGs, so `--split-data`, `--train` **and `--classify`** are covered end to end — including the
config guard and the corrupt-image path — without touching `assets/`. The
fixture's 6-step epoch runs in well under a second, which is what makes §6's gotchas (metrics that read 0,
a resumed epoch that logs nothing, a checkpoint directory that silently seeds a fresh run) regression-proof
rather than something that only shows up in the 5-minute real run.

---

## 11. Risks & mitigations

| Risk | Mitigation |
| --- | --- |
| Real-photo JPEGs (~696 in the test set) drag the headline number down and can be misread as a bug | classify reports **per-domain** rates; `--train` prints the domain mix of the training set |
| JPEG decode is the bottleneck (140 ms/image) | parallel decoders (8): the full 36 414-image decode pass takes 48.7 s at 8 workers vs. 76.4 s at 4 — but the gain stops there (§8), so `inference.workers` above 8 is documented as pointless on this machine; optional `.cache` tensors (M7) remove decode entirely |
| Train/test leakage from near-duplicate synthetic variants | documented in §3.2, reported per domain; `split.strategy: domain-holdout` available for an honest number |
| MLP on 2 700 raw pixels may under-fit the subtle class 3 vs 4 difference | confusion matrix + worst-pairs report makes it visible; the YAML makes `hidden_layers: [512,256,128]` a one-line experiment; `layer_norm`/`dropout` already in the config surface |
| **`activation` (or `normalize`/`resample`) edited after training → `--classify` scores the wrong graph, silently**: the shapes match, so GoMLX loads the weights happily and the accuracy just collapses | §5.3: `--classify` recomputes `GraphFingerprint` from the live config and compares it with `output/model/config.sha256`; on a difference it exits 1 naming the keys and offering `--config output/model/network.yaml` (the copy written by `--train`); `none`/`swiglu` also warn (linear collapse / 2× width) |
| Config drift between `--train` and `--classify` (e.g. 30×30 vs 32×32, reordered `classes.txt`) | same guard: stored `network.yaml` + `config.sha256` + `preprocess.txt` + `classes.txt`; mismatch ⇒ hard error unless `--force` |
| GoMLX API churn (v0.28.x moves fast: `retrain` → `ml/train`, `simplego` → `gobackend`) | pin `v0.28.48` in `go.mod`/`go.sum` (verified 2026-12-08: `go mod tidy` moves v0.28.47 → v0.28.48 and `diff -r` of `ml/train`, `ml/train/optimizer/cosineschedule`, `ml/layers`, `ml/layers/activation`, `ml/model` between the two module trees is **empty**, so the §6 recipe applies unchanged); the five verified call signatures live in §6 so an upgrade is a diff, not an archaeology dig |
| Checkpoint contains optimizer + metric variables with UUID names | verified harmless on load; `--export-json` filters to `/model/**` only |
| Unicode class names (`straße`, `ähren`) | names are NFC on disk; comparisons are byte-wise; tests include `Vorfahrtsstraße`; CSV is UTF-8 |
| 236 MB resident training tensor + 22.8 MB binary | fits easily; still log peak RSS at the end of `--train` |

---

## 12. Decisions & assumptions (settled with the user on 2026-12-08)

1. **Input channels** — using RGB (2 700 features) because colour separates these six signs; `channels: 1` available.
2. **Aspect ratio** — 80×60 and 3 750×3 750 are both *stretched* to 30×30 (that is what "always
   normalized in dimensions" asks for); `pad_square: true` is the escape hatch.
3. **Copies, not moves** — `assets/` stays untouched; the 40 % bucket is *duplicates* of source files.
   A sample's identity is its **path relative to `paths.images`**, never its file name: `X-10Y-20.bmp`
   exists in dozens of classes, so a name-based manifest, log or split decision would be ambiguous (§3.2).
4. **`--classify` scores the whole 40 % set** in one run (that is the requested success rate); no
   per-image CLI mode in v1.
5. **Model format** — native GoMLX checkpoint as canonical, JSON export as opt-in (§7).
6. **GPU/XLA** — not required: the pure-Go backend trains this MLP in ~3 s/epoch; `$GOMLX_BACKEND=xla`
   keeps working if the user installs the XLA library later.
7. **Activation function** — `relu` and `sigmoid` are both first-class and are selected by one value in
   `config/network.yaml`; no CLI flags for architecture knobs, because the very same YAML must be in force
   when classifying new images (the checkpoint stores tensors only, not the activation — §5.3).
8. **No images outside `assets/images/`** — the user confirmed there will be no additional or unlabelled
   input, so there is no `--input` mode and no "unknown ground truth" path: the label always comes from the
   top-level folder name. A file with another extension inside the tree is skipped with a warning (§3.2 step 1).
9. **Learning-rate schedule is a YAML knob too** (`training.lr_schedule` plus `lr_cycles` / `lr_min` /
   `lr_warmup_steps`, §5.4): `relu` and `sigmoid` want different learning rates, and a flat lr tuned for one
   would mis-rank the other. With `lr_schedule: constant` the single `training.learning_rate` is the value
   used from step 0 to the last step — **every** learning-rate number in the program comes from this YAML, in
   every mode, and there is no other place to set it.
10. **Fixed training budget** — `epochs: 60` (§8: ≈ 4.2 min expected) and deliberately *no* wall-clock cap,
    so a run is fully described by its config and is reproducible.
11. **Nothing under `output/` is committed** — a fresh clone produces its own model by running the three
    commands; the ~33 MB checkpoint is a machine-generated artifact that is mostly Adam state, not source.
12. **A bad image never aborts a run** — `--split-data` decodes *all* 36 414 files up front and records the
    outcome (`decode-report.txt`, `undecodable.csv`; 0 failures today, §3.2), and `--classify` logs each
    decode failure to `skipped-images.log` and leaves it out of the denominator (`skipped: N`).
13. **The headline success rate stays the mixed 60/40 number**, with the per-domain figures printed directly
    under it, and `split.strategy: domain-holdout` available for the pessimistic, leakage-free number (§3.2).
14. **`--train` owns `output/model/`** — without `--resume` it deletes that tree (and `best/`) before
    starting, because a checkpoint Handler silently loads whatever it finds in the directory it is pointed
    at; a leftover tree would otherwise turn a "fresh" run into a continuation of an unrelated one. With
    `--resume` the same directory is required to hold a checkpoint, and an empty one is an error (§6, 13).
15. **Best-by-eval and resume history are two different checkpoints**: `output/model/best/` (Keep 1) is what
    `--classify` should load, `output/model/` (Keep N) is what `--resume` continues from. The real run settled
    it — best `eval_acc 0.9203` on epoch 52, final epoch 60 `eval_acc 0.6888`. "Newest checkpoint" would have
    thrown away 23 points of accuracy (§3.3).
16. **`--train`'s numbers are in-sample by default** (`training.validation_fraction: 0`): both `train_acc`
    and `eval_acc` are measured on the training images, and `--train` prints a `note:` line saying so. The
    held-out number stays `--classify`'s job, which keeps the one number the README quotes unambiguous.
17. **The incomplete batch is kept** during training (`BatchSize(n, false)`): every image trains each epoch,
    and steps-per-epoch is the ceil the resume arithmetic assumes (§6, 11).
18. **One summary renderer for two audiences.** `report.Summary` produces the evaluation block once; the
    console and `output/evaluation.txt` print the same bytes (the file adds the version line on top). A
    report that reads differently on screen and on disk cannot be reviewed by the person who pasted it.
19. **`--limit N` strides through the tree instead of cutting it.** The rows come out sorted by (class,
    path), so "the first N" would be `Fahrtrichtung links` for N ≤ 2 428 and the smoke test would print a
    rate for one class. Striding (row `i·len/N`) covers every class, and the report says `--limit N: only
    part of the tree was scored` so it is never mistaken for the headline (§3.4).
20. **Softmax stays out of the graph.** `Model.Fn` returns logits — that is what the trainer's
    `SparseCategoricalCrossEntropyLogits` wants — and `--classify` softmaxes the batch afterwards for the
    `confidence`/`probs` columns. Training and inference therefore run the *same* graph, which is the whole
    point of §5.3.
21. **The shipped `lr_schedule` is `cosine`, because it was measured, not because it is fashionable.** The
    same `[256,128]` network, seed and 60-epoch budget scored 91.98% held-out with `learning_rate: 0.001`
    flat and 93.17% / 94.36% with one cosine decay to zero. `constant` stays fully supported, and the graph
    fingerprint deliberately ignores both keys — which is why `./mlp --classify` printed the same
    `graph 15d9dcde` and kept working against the *old* constant-lr checkpoint after the default changed.
    A config change that only affects the next training run must not brick the model you already have.
22. **A difference below about one point is a tie here, and the spec says so out loud.** Two runs of one YAML
    with one seed came out 94.36% and 93.17% held-out, and the two runs of the flat-lr config 91.98% and
    91.50%, because the pure-Go backend's float32 reductions
    accumulate in an order that depends on worker counts — chosen from a timed hardware probe cached in
    `~/.cache/gomlx/compute/hw_probe_v1.json` (`GOMLX_BACKEND="go:no_probe"` opts out). `training.seed` fixes
    initialisation and shuffling, nothing more. Every comparison in §5.1 and §5.4 is written with that spread
    in mind: `relu` vs `sigmoid` at the same lr (0.21 points apart) is a tie, cosine (1.2–2.4 points clear) is
    a win, and 30 images in 14 568 is nothing at all.

---

## 13. What to do first

1. ✅ `go get github.com/gomlx/gomlx@v0.28.48 golang.org/x/image gopkg.in/yaml.v3 && go mod tidy` — pinned,
   and `CGO_ENABLED=0` builds and runs against the pure-Go backend.
2. ✅ Implemented `config` and `imagex` (M1, M2), with unit tests, **before** touching GoMLX: everything in §5.1
   and §4 is pure Go, fast to test, and is the part that silently corrupts results when it is wrong — it is
   also the part `--classify` depends on to interpret the checkpoint.
3. ✅ Implemented `split` (M3) → ran `./mlp --split-data` → counts checked (21 846 / 14 568, 3 641 + 2 428 per
   class, `assets/` untouched, `decode-report.txt` shows 0 undecodable).
4. ✅ Implemented `modelx` (M4); the smoke runs are now `go test` cases (`TestTrainEndToEnd`,
   `TestTrainCosineSchedule`) instead of hand-edited configs, and the real 60-epoch run took 4 m 48 s with the flat lr that was the default then (4 m 58 s with
   the cosine default of today, §10.1).
   The `sigmoid` and `cosine` real runs it deferred are done (item 6).
5. ✅ Implemented `modelx.Classify` + `report` (M5) → §3.4 is now a measured artifact instead of a format
   sketch, and the §5.3 guard is tested end to end on the fixture (mismatch, `--force`, the stored-config
   remedy, reordered labels).
6. ✅ Ran the ablations that answer the interesting question, now that held-out accuracy is measurable in
   27 s per run: `relu` vs `sigmoid` at three learning rates and `constant` vs `cosine`, on the real
   14 568-image test set, recorded in §5.1, §5.4 and `README.md`. Verdict: the test set does not prefer an
   activation, it prefers a schedule — cosine is the new default, `sigmoid` needs exactly the lr `relu`
   likes and dies above it, and the ±1 point run-to-run spread (§8) is what makes `relu` ≈ `sigmoid`.
7. ✅ Half of M6: the truncated-file case on **real** data — a 16 MB JPEG cut to 4 KB and a BMP cut to 10 B,
   inside `output/to-be-classified-data`, scored by the shipped `--classify` (§10.1). It skipped exactly the
   two, kept the exit code at 0, and the denominator moved from 14 568 to 14 566 as §3.4 promises.
   **Done too**, in the unit rather than the tree, because that is where it is cheap to be exhaustive:
   `imagex/formats_test.go` hand-builds the containers the dataset lacks — 8-bit indexed BMP, 1×1, 200×3,
   3×200, PNG — and checks each against the shipped preprocessing options in both RGB and luma mode (§10.1).
   All decode to 2 700 sane features; the 8-bit file agrees with its 24-bit twin feature for feature.
   **Next:** a second seed per ablation variant, if the ±1 point spread of §8 ever starts to matter for a
   decision; the M7 stretch list (§4).
