package imagex

import (
	"context"
	"errors"
	"fmt"
	"image"
	"image/color"
	"image/png"
	"math"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"sync"
	"testing"

	"golang.org/x/image/bmp"
)

// Default preprocessing, i.e. what config/network.yaml describes.
var opt = Options{Width: 30, Height: 30, Channels: 3, Resample: "approx_bilinear", Normalize: "zeroToOne"}

func small(w, h int, at func(x, y int) color.Color) image.Image {
	img := image.NewRGBA(image.Rect(0, 0, w, h))
	for y := 0; y < h; y++ {
		for x := 0; x < w; x++ {
			img.Set(x, y, at(x, y))
		}
	}
	return img
}

func TestFeatureLayoutIsRowMajorHWC(t *testing.T) {
	img := small(2, 2, func(x, y int) color.Color {
		switch {
		case x == 0 && y == 0:
			return color.RGBA{0, 0, 0, 255}
		case x == 1 && y == 0:
			return color.RGBA{255, 0, 0, 255}
		case x == 0 && y == 1:
			return color.RGBA{0, 255, 0, 255}
		default:
			return color.RGBA{255, 255, 255, 255}
		}
	})
	o := Options{Width: 2, Height: 2, Channels: 3, Resample: "approx_bilinear", Normalize: "zeroToOne"}
	got := Convert(img, o)
	if len(got) != 12 {
		t.Fatalf("len = %d, want 12 (2*2*3)", len(got))
	}
	want := []float32{
		0, 0, 0, // (0,0)
		1, 0, 0, // (1,0)
		0, 1, 0, // (0,1)
		1, 1, 1, // (1,1)
	}
	for i := range want {
		if math.Abs(float64(got[i]-want[i])) > 1e-3 {
			t.Fatalf("out[%d] = %v, want %v (full: %v)", i, got[i], want[i], got)
		}
	}
	if Features := o.Features(); Features != 12 {
		t.Errorf("Features() = %d", Features)
	}
}

func TestNormalizationModes(t *testing.T) {
	black := small(30, 30, func(x, y int) color.Color { return color.Gray{Y: 0} })
	white := small(30, 30, func(x, y int) color.Color { return color.Gray{Y: 255} })
	red := small(30, 30, func(x, y int) color.Color { return color.RGBA{255, 0, 0, 255} })

	zero := Options{Width: 30, Height: 30, Channels: 3, Resample: "approx_bilinear", Normalize: "zeroToOne"}
	for _, tc := range []struct {
		name string
		img  image.Image
		want float32
	}{
		{"black/zeroToOne", black, 0},
		{"white/zeroToOne", white, 1},
	} {
		got := Convert(tc.img, zero)
		if len(got) != 2700 {
			t.Fatalf("%s: len = %d, want 2700", tc.name, len(got))
		}
		for i, v := range got {
			if v < 0 || v > 1 {
				t.Fatalf("%s: out[%d] = %v, outside [0,1]", tc.name, i, v)
			}
			if math.Abs(float64(v-tc.want)) > 1e-3 {
				t.Fatalf("%s: out[%d] = %v, want %v", tc.name, i, v, tc.want)
			}
		}
	}

	ms := zero
	ms.Normalize = "meanStd"
	if got := Convert(black, ms); math.Abs(float64(got[0]+1)) > 1e-3 {
		t.Errorf("meanStd black = %v, want -1", got[0])
	}
	if got := Convert(white, ms); math.Abs(float64(got[0]-1)) > 1e-3 {
		t.Errorf("meanStd white = %v, want +1", got[0])
	}

	// channels: 1 must be Rec.601 luma, not a plain channel drop.
	gray := Options{Width: 30, Height: 30, Channels: 1, Resample: "approx_bilinear", Normalize: "zeroToOne"}
	if got := Convert(red, gray); math.Abs(float64(got[0]-0.299)) > 2e-3 {
		t.Errorf("luma(red) = %v, want 0.299", got[0])
	}
	if got := Convert(white, gray); math.Abs(float64(got[0]-1)) > 2e-3 {
		t.Errorf("luma(white) = %v, want 1.0 (the coefficients must sum to 1)", got[0])
	}
	if n := len(Convert(white, gray)); n != 900 {
		t.Errorf("len(luma) = %d, want 900", n)
	}
}

func TestConvertIsDeterministic(t *testing.T) {
	img := small(80, 60, func(x, y int) color.Color { return color.Gray{Y: uint8(x * 3)} })
	a, b := Convert(img, opt), Convert(img, opt)
	if !slices.Equal(a, b) {
		t.Error("Convert is not deterministic — reproducibility (§10) depends on it")
	}
	if len(a) != 2700 {
		t.Fatalf("len = %d, want 2700", len(a))
	}
}

func TestResizeStretchesWithoutPadding(t *testing.T) {
	img := small(80, 60, func(x, y int) color.Color { return color.Gray{Y: uint8(x * 3)} })
	o := Options{Width: 30, Height: 30, Channels: 3, Resample: "approx_bilinear", Normalize: "zeroToOne"}
	got := Convert(img, o)
	// The gradient runs left→right, so every column must differ and stay inside [0,1].
	for y := 0; y < 30; y++ {
		var prev float32 = -1
		for x := 0; x < 30; x++ {
			v := got[(y*30+x)*3]
			if v < 0 || v > 1 {
				t.Fatalf("out[%d,%d] = %v, outside [0,1]", x, y, v)
			}
			if x > 0 && v <= prev {
				t.Fatalf("row %d is not increasing (x=%d: %v <= %v) — resize dropped the axis?", y, x, v, prev)
			}
			prev = v
		}
	}
}

func TestPadSquareCentersOnWhite(t *testing.T) {
	// A 1×2 black bar padded to 2×2: left column black, right column white.
	bar := small(1, 2, func(x, y int) color.Color { return color.Gray{Y: 0} })
	o := Options{Width: 2, Height: 2, Channels: 1, Resample: "approx_bilinear", Normalize: "zeroToOne", PadSquare: true}
	got := Convert(bar, o)
	if len(got) != 4 {
		t.Fatalf("len = %d, want 4", len(got))
	}
	for i, v := range got {
		want := float32(0)
		if i%2 == 1 {
			want = 1 // padded half is white
		}
		if math.Abs(float64(v-want)) > 0.05 {
			t.Errorf("out[%d] = %v, want %v (pad_square must fill with white and centre the image)", i, v, want)
		}
	}
	// Without padding the same bar fills the whole frame.
	o.PadSquare = false
	for i, v := range Convert(bar, o) {
		if v > 0.05 {
			t.Errorf("out[%d] = %v, want ~0 — pad_square off must not add white", i, v)
		}
	}
}

func TestOptionsValidate(t *testing.T) {
	for _, tc := range []struct {
		name string
		mut  func(*Options)
	}{
		{"channels", func(o *Options) { o.Channels = 4 }},
		{"width", func(o *Options) { o.Width = 0 }},
		{"resample", func(o *Options) { o.Resample = "lanczos" }},
		{"normalize", func(o *Options) { o.Normalize = "zscore" }},
	} {
		bad := opt
		tc.mut(&bad)
		if err := bad.Validate(); err == nil || !strings.Contains(err.Error(), "image."+tc.name) {
			t.Errorf("%s: Validate() = %v, want an image.%s error", tc.name, err, tc.name)
		}
	}
	if err := opt.Validate(); err != nil {
		t.Errorf("default options must validate, got %v", err)
	}
}

// --- file level decoding -----------------------------------------------------------------------------

func writePNG(t *testing.T, path string, img image.Image) {
	t.Helper()
	f, err := os.Create(path)
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()
	if err := png.Encode(f, img); err != nil {
		t.Fatal(err)
	}
}

func TestLoadErrors(t *testing.T) {
	dir := t.TempDir()
	good := filepath.Join(dir, "ok.png")
	writePNG(t, good, small(4, 4, func(x, y int) color.Color { return color.Gray{Y: 128} }))

	if _, err := Load(filepath.Join(dir, "nope.png"), opt); !errors.Is(err, os.ErrNotExist) {
		t.Errorf("Load(missing) = %v, want os.ErrNotExist", err)
	}
	// An extension no decoder knows, with content no decoder recognises.
	weird := filepath.Join(dir, "sign.tiff")
	if err := os.WriteFile(weird, []byte("not an image at all"), 0o644); err != nil {
		t.Fatal(err)
	}
	if _, err := Load(weird, opt); !errors.Is(err, ErrUnsupportedExt) {
		t.Errorf("Load(unknown) = %v, want ErrUnsupportedExt", err)
	}
	// A mislabelled file is sniffed and still decodes — only the content matters.
	mislabelled := filepath.Join(dir, "sign.bmp")
	writePNG(t, mislabelled, small(4, 4, func(x, y int) color.Color { return color.Gray{Y: 128} }))
	if _, err := Load(mislabelled, opt); err != nil {
		t.Errorf("Load(png content named .bmp) = %v, want the sniffer to cope", err)
	}
	// The truncated-file case that --classify must survive (§3.4, M6).
	trunc := filepath.Join(dir, "trunc.jpg")
	if err := os.WriteFile(trunc, []byte("\xff\xd8\xff\xe0\x00\x10JFIF\x00\x01"), 0o644); err != nil {
		t.Fatal(err)
	}
	if _, err := Load(trunc, opt); err == nil {
		t.Error("Load(truncated jpeg) = nil, want a decode error")
	} else if errors.Is(err, ErrUnsupportedExt) {
		t.Errorf("Load(truncated jpeg) = %v: a supported extension must not be reported as unsupported", err)
	}
	// Garbage content in a supported extension is a decode error, and the magic-byte sniffing means a
	// .bmp whose content is neither BMP nor JPEG/PNG is still described as a decode failure.
	garbageBMP := filepath.Join(dir, "garbage.bmp")
	if err := os.WriteFile(garbageBMP, []byte("not an image"), 0o644); err != nil {
		t.Fatal(err)
	}
	if _, err := Load(garbageBMP, opt); err == nil || errors.Is(err, ErrUnsupportedExt) {
		t.Errorf("Load(garbage .bmp) = %v, want a plain decode error", err)
	}
	if _, err := Load(good, opt); err != nil {
		t.Errorf("Load(good) = %v", err)
	}
	if err := Check(good, opt); err != nil {
		t.Errorf("Check(good) = %v", err)
	}
	if !IsSupported(good) || IsSupported(weird) {
		t.Errorf("IsSupported(%s)=%v IsSupported(%s)=%v", good, IsSupported(good), weird, IsSupported(weird))
	}
}

// TestRealAssets runs against the actual dataset when it is checked out; a fresh clone without assets/
// still passes (the synthetic tests above cover the maths).
func TestRealAssets(t *testing.T) {
	root := filepath.Join("..", "assets", "images")
	if _, err := os.Stat(root); err != nil {
		t.Skip("assets/ not present (it is gitignored), skipping the real-data tests")
	}
	bmpPath := filepath.Join(root, "Stop", "0", "80x60", "X-60Y-50.bmp")
	vec, err := Load(bmpPath, opt)
	if err != nil {
		t.Fatalf("Load(%s) = %v", bmpPath, err)
	}
	if len(vec) != 2700 {
		t.Errorf("feature length = %d, want 2700", len(vec))
	}
	for i, v := range vec {
		if v < 0 || v > 1 {
			t.Fatalf("out[%d] = %v, outside [0,1]", i, v)
		}
	}
	// Cross-check one pixel against a raw decode, to prove the resize/flatten pipeline lines up.
	f, err := os.Open(bmpPath)
	if err != nil {
		t.Fatal(err)
	}
	src, err := bmp.Decode(f)
	f.Close()
	if err != nil {
		t.Fatal(err)
	}
	if got := Convert(src, opt); !slices.Equal(got, vec) {
		t.Error("Convert(raw decode) != Load(path): the two entry points disagree")
	}
	// Grayscale config must work on the same file (ablation lever).
	luma := opt
	luma.Channels = 1
	if v, err := Load(bmpPath, luma); err != nil || len(v) != 900 {
		t.Errorf("luma load = (%d, %v), want 900 floats", len(v), err)
	}
}

// --- streaming batches -------------------------------------------------------------------------------

func corpus(t *testing.T, n int, broken ...string) []Item {
	t.Helper()
	dir := t.TempDir()
	var items []Item
	for i := 0; i < n; i++ {
		p := filepath.Join(dir, fmt.Sprintf("img%03d.png", i))
		writePNG(t, p, small(8, 8, func(x, y int) color.Color { return color.Gray{Y: uint8(i * 8)} }))
		items = append(items, Item{Path: p, Meta: map[string]string{"n": p}})
	}
	for _, name := range broken {
		p := filepath.Join(dir, name)
		if err := os.WriteFile(p, []byte("not an image"), 0o644); err != nil {
			t.Fatal(err)
		}
		items = append(items, Item{Path: p, Meta: map[string]string{"n": name}})
	}
	return items
}

func TestStreamBatchesAndSkips(t *testing.T) {
	items := corpus(t, 9, "broken.tiff")
	var (
		mu      sync.Mutex
		skipped []Skipped
	)
	optS := StreamOptions{
		Options:   Options{Width: 4, Height: 4, Channels: 3, Resample: "approx_bilinear", Normalize: "zeroToOne"},
		BatchSize: 4,
		Workers:   3,
		OnSkip: func(s Skipped) {
			mu.Lock()
			skipped = append(skipped, s)
			mu.Unlock()
		},
	}
	var (
		total   int
		sizes   []int
		badRows int
	)
	err := Stream(context.Background(), items, optS, func(b *Batch) bool {
		if len(b.X) != len(b.Items) {
			t.Errorf("batch X/Items length mismatch: %d vs %d", len(b.X), len(b.Items))
		}
		sizes = append(sizes, len(b.Items))
		total += len(b.Items)
		for _, row := range b.X {
			if len(row) != 48 {
				badRows++
			}
		}
		return true
	})
	if err != nil {
		t.Fatalf("Stream: %v", err)
	}
	if total != 9 {
		t.Errorf("decoded %d items, want 9 (the broken file must be skipped, not fatal)", total)
	}
	if len(skipped) != 1 || !errors.Is(skipped[0].Err, ErrUnsupportedExt) {
		t.Errorf("skipped = %v, want exactly the unsupported-extension item", skipped)
	}
	if badRows != 0 {
		t.Errorf("%d rows have the wrong width", badRows)
	}
	slices.Sort(sizes)
	if !slices.Equal(sizes, []int{1, 4, 4}) {
		t.Errorf("batch sizes = %v, want [1 4 4]: the unreadable file sits in the last chunk of two", sizes)
	}
}

func TestStreamEarlyStopAndCancel(t *testing.T) {
	items := corpus(t, 40)
	o := Options{Width: 8, Height: 8, Channels: 1, Resample: "approx_bilinear", Normalize: "zeroToOne"}

	// --classify --limit N: stop after the first batch and return cleanly.
	seen := 0
	if err := Stream(context.Background(), items, StreamOptions{Options: o, BatchSize: 5, Workers: 4},
		func(b *Batch) bool { seen += len(b.Items); return seen < 5 }); err != nil {
		t.Errorf("early stop returned %v", err)
	}
	if seen < 5 || seen > 8 {
		t.Errorf("delivered %d items after early stop, want roughly one batch", seen)
	}

	// Ctrl-C path: a cancelled context must not hang.
	ctx, cancel := context.WithCancel(context.Background())
	got := 0
	err := Stream(ctx, items, StreamOptions{Options: o, BatchSize: 2, Workers: 4}, func(b *Batch) bool {
		got++
		if got == 1 {
			cancel()
		}
		return true
	})
	if err != nil && !errors.Is(err, context.Canceled) {
		t.Errorf("cancelled Stream = %v, want nil or context.Canceled", err)
	}

	// Empty input must be a no-op, not a hang.
	if err := Stream(context.Background(), nil, StreamOptions{Options: o, BatchSize: 4, Workers: 3},
		func(*Batch) bool { t.Error("yield called for empty input"); return true }); err != nil {
		t.Errorf("Stream(nil) = %v", err)
	}
	// A broken options set is a hard error (it would corrupt every feature vector).
	if err := Stream(context.Background(), items, StreamOptions{Options: Options{Width: 0}, BatchSize: 1, Workers: 1},
		func(*Batch) bool { return true }); err == nil {
		t.Error("Stream with invalid options should fail")
	}
}

// TestStreamManySmallBatches stresses the queue with more chunks than workers, which is the shape
// --classify actually uses (14 568 images / 128 per batch / 8 workers).
func TestStreamManySmallBatches(t *testing.T) {
	items := corpus(t, 200)
	var total int
	o := Options{Width: 4, Height: 4, Channels: 3, Resample: "approx_bilinear", Normalize: "zeroToOne"}
	if err := Stream(context.Background(), items, StreamOptions{Options: o, BatchSize: 7, Workers: 8, QueueDepth: 2},
		func(b *Batch) bool { total += len(b.Items); return true }); err != nil {
		t.Fatal(err)
	}
	if total != 200 {
		t.Errorf("decoded %d, want 200", total)
	}
}

// --- benchmarks (SPEC.md §8: ≥ 4 000 BMP images/s single-threaded) ------------------------------------

func BenchmarkDecodeBMP(b *testing.B) {
	path := filepath.Join("..", "assets", "images", "Stop", "0", "80x60", "X-60Y-50.bmp")
	if _, err := os.Stat(path); err != nil {
		b.Skip("no assets/")
	}
	for b.Loop() {
		if _, err := Load(path, opt); err != nil {
			b.Fatal(err)
		}
	}
}

func BenchmarkDecodeJPEG(b *testing.B) {
	path := filepath.Join("..", "assets", "images", "Stop", "3500", "X0Y0.jpg")
	if _, err := os.Stat(path); err != nil {
		b.Skip("no assets/")
	}
	for b.Loop() {
		if _, err := Load(path, opt); err != nil {
			b.Fatal(err)
		}
	}
}
