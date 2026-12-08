// Package imagex turns the files under assets/images/ into the flat float32 vectors the MLP eats.
//
// The one rule of this package (SPEC.md §4): --train and --classify call exactly these functions, so a
// picture cannot possibly be read differently by the two commands. A GoMLX checkpoint stores weights
// only — the resize, the channel count and the [0,1] normalisation live here and in config/network.yaml.
//
// Layout of a feature vector: row-major H×W×C, i.e. for the shipped 30×30×3 config
//
//	out[(y*W + x)*C + c]   with c in {R, G, B}   → 2 700 floats, all in [0, 1] (or [-1, 1] for meanStd).
package imagex

import (
	"bytes"
	"errors"
	"fmt"
	"image"
	_ "image/jpeg" // register the JPEG decoder (1 734 of the 36 414 inputs)
	_ "image/png"  // register the PNG decoder for future data refreshes
	"io"
	"os"
	"path/filepath"
	"strings"

	"golang.org/x/image/bmp"

	"mlp-gomlx/config"
)

// ErrUnsupportedExt is returned for files whose extension no decoder is registered for. It is wrapped, so
// errors.Is works.
var ErrUnsupportedExt = errors.New("unsupported image extension")

// Extensions lists the file extensions the program accepts (SPEC.md §3.2 step 1). Everything else found
// under a class folder is reported as a warning and ignored.
var Extensions = []string{".bmp", ".jpg", ".jpeg", ".png"}

// IsSupported reports whether path has an accepted extension.
func IsSupported(path string) bool {
	ext := strings.ToLower(filepath.Ext(path))
	return config.InList(ext, Extensions)
}

// Decode reads one image file. .bmp goes through golang.org/x/image/bmp (the Go standard library dropped
// BMP long ago); everything else is sniffed by image.Decode, which picks the registered JPEG or PNG
// decoder from the magic bytes. A mislabelled extension is therefore still decoded — only a genuinely
// unknown format fails.
//
// EXIF orientation is deliberately not honoured: every photo in the dataset carries orientation 1 (checked
// on a sample of 400), and honouring it here while --train/--classify share this very function keeps the
// two commands consistent even if future data does carry rotation.
func Decode(path string) (image.Image, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	defer f.Close()
	return DecodeReader(f, filepath.Ext(path), path)
}

// DecodeReader is Decode against any reader. ext is only used to classify an error as ErrUnsupportedExt —
// the decoder itself is chosen from the magic bytes, so a PNG saved as .bmp (or the other way round) still
// decodes, which matters because 34 680 of these files are BMP and 1 734 are JPEG.
func DecodeReader(r io.Reader, ext, pathForMsg string) (image.Image, error) {
	var head [8]byte
	if _, err := io.ReadFull(r, head[:]); err != nil && !errors.Is(err, io.ErrUnexpectedEOF) && err != io.EOF {
		return nil, fmt.Errorf("read %s: %w", pathForMsg, err)
	}
	src := io.MultiReader(bytes.NewReader(head[:]), r)

	img, err := decode(src, bytes.HasPrefix(head[:], []byte("BM")), pathForMsg)
	if err != nil {
		if !config.InList(strings.ToLower(ext), Extensions) {
			return nil, fmt.Errorf("%w: %s (%s): %v", ErrUnsupportedExt, pathForMsg, ext, err)
		}
		return nil, err
	}
	return img, nil
}

// decode dispatches on the magic bytes: "BM" is a Windows BMP, which the standard library never learned to
// read, so golang.org/x/image/bmp handles it; everything else goes to image.Decode (JPEG, PNG).
func decode(src io.Reader, isBMP bool, pathForMsg string) (image.Image, error) {
	if isBMP {
		img, err := bmp.Decode(src)
		if err != nil {
			return nil, fmt.Errorf("BMP decode %s: %w", pathForMsg, err)
		}
		return img, nil
	}
	img, _, err := image.Decode(src)
	if err != nil {
		return nil, fmt.Errorf("image decode %s: %w", pathForMsg, err)
	}
	return img, nil
}

// Load decodes path and returns its feature vector (length opt.Features()).
func Load(path string, opt Options) ([]float32, error) {
	img, err := Decode(path)
	if err != nil {
		return nil, err
	}
	return Convert(img, opt), nil
}

// Check decodes and resizes path, throwing the result away. --split-data runs this over all 36 414 images
// to prove the tree is readable before it copies anything (§3.2 step 2).
func Check(path string, opt Options) error {
	_, err := Load(path, opt)
	return err
}

// OptionsFrom mirrors the image section of the config into the preprocessing options.
func OptionsFrom(c config.Image) Options {
	return Options{
		Width:     c.Width,
		Height:    c.Height,
		Channels:  c.Channels,
		Resample:  c.Resample,
		Normalize: c.Normalize,
		PadSquare: c.PadSquare,
	}
}
