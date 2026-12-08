package imagex

import (
	"fmt"
	"image"
	"image/color"

	"golang.org/x/image/draw"

	"mlp-gomlx/config"
)

// Options is the preprocessing contract of SPEC.md §4. Build it with OptionsFrom(config.Image) so the
// values always come from config/network.yaml.
type Options struct {
	Width     int
	Height    int
	Channels  int // 1 = Rec.601 luma, 3 = RGB
	Resample  string
	Normalize string
	PadSquare bool
}

// Features is the length of one feature vector: width × height × channels (2 700 by default).
func (o Options) Features() int { return o.Width * o.Height * o.Channels }

// Validate is defensive: Convert is also reachable from tests and from a config that skipped validation.
func (o Options) Validate() error {
	switch {
	case o.Width < 1 || o.Height < 1:
		return fmt.Errorf("image.width/height must be >= 1, got %dx%d", o.Width, o.Height)
	case o.Channels != 1 && o.Channels != 3:
		return fmt.Errorf("image.channels must be 1 or 3, got %d", o.Channels)
	}
	if !config.InList(o.Resample, config.Resamplers) {
		return fmt.Errorf("image.resample must be one of %v, got %q", config.Resamplers, o.Resample)
	}
	if !config.InList(o.Normalize, config.Normalizers) {
		return fmt.Errorf("image.normalize must be one of %v, got %q", config.Normalizers, o.Normalize)
	}
	return nil
}

// Interpolator maps the config name onto a golang.org/x/image/draw interpolator.
//
// approx_bilinear is the shipped default and by far the fastest; catmull_rom is sharper but ~3× slower on
// the 3 750×3 750 photos. Both are deterministic, which is what matters for the reproducibility promise.
func Interpolator(name string) draw.Interpolator {
	switch name {
	case config.ResampleCatmullRom:
		return draw.CatmullRom
	default: // config.ResampleApproxBilinear, validated elsewhere
		return draw.ApproxBiLinear
	}
}

// white is the pad colour: the synthetic crops sit on white (or light grey) backgrounds, so padding an
// odd aspect ratio with white adds no signal the network has to learn to ignore.
var white = color.RGBA{255, 255, 255, 255}

// Convert resizes src to the configured size and returns the flat, normalised feature vector.
//
// Steps, in the fixed order of §4: optionally pad to square with white → resample to width×height →
// per-channel normalisation ([0,1] for zeroToOne, [-1,1] for meanStd) → row-major H×W×C flatten.
func Convert(src image.Image, opt Options) []float32 {
	if err := opt.Validate(); err != nil {
		panic(err) // programmer error: options always come from a validated config
	}
	if opt.PadSquare {
		src = padToSquare(src)
	}
	dst := image.NewRGBA(image.Rect(0, 0, opt.Width, opt.Height))
	Interpolator(opt.Resample).Scale(dst, dst.Bounds(), src, src.Bounds(), draw.Src, nil)
	// image.RGBA carries premultiplied alpha. Every input in this dataset is opaque, where premultiplied
	// and plain values are identical, so no un-premultiplication is applied (and a translucent future
	// source would be composited over black rather than over white).

	out := make([]float32, opt.Features())
	norm := normalizer(opt.Normalize)
	i := 0
	for y := 0; y < opt.Height; y++ {
		for x := 0; x < opt.Width; x++ {
			r, g, b, _ := dst.At(x, y).RGBA() // 16 bit per channel
			rv, gv, bv := float32(r>>8), float32(g>>8), float32(b>>8)
			switch opt.Channels {
			case 1:
				// Rec.601 luma, in the same normalised units as the RGB path.
				out[i] = 0.299*norm(rv) + 0.587*norm(gv) + 0.114*norm(bv)
				i++
			default:
				out[i] = norm(rv)
				out[i+1] = norm(gv)
				out[i+2] = norm(bv)
				i += 3
			}
		}
	}
	return out
}

// normalizer returns the uint8 → float32 mapping of §4.
//
//	zeroToOne: v/255      meanStd: v/127.5 - 1
func normalizer(mode string) func(float32) float32 {
	if mode == config.NormalizeMeanStd {
		return func(v float32) float32 { return v/127.5 - 1 }
	}
	return func(v float32) float32 { return v / 255 }
}

// padToSquare centres src on a white square canvas whose side is the longer edge of src.
func padToSquare(src image.Image) image.Image {
	b := src.Bounds()
	w, h := b.Dx(), b.Dy()
	if w == h {
		return src
	}
	side := w
	if h > side {
		side = h
	}
	canvas := image.NewRGBA(image.Rect(0, 0, side, side))
	draw.Draw(canvas, canvas.Bounds(), image.NewUniform(white), image.Point{}, draw.Src)
	dxDy := image.Point{(side - w) / 2, (side - h) / 2}
	draw.Draw(canvas, image.Rect(dxDy.X, dxDy.Y, dxDy.X+w, dxDy.Y+h), src, b.Min, draw.Over)
	return canvas
}
