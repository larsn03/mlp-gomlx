package imagex

import (
	"bytes"
	"encoding/binary"
	"image"
	"image/png"
	"os"
	"path/filepath"

	"mlp-gomlx/config"
	"testing"
)

// The dataset is 34 680 24-bit BMPs and 1 734 baseline JPEGs, and nothing else — which is exactly why the
// decoders need coverage for the shapes it does *not* contain. An 8-bit indexed BMP or a 3×200 strip is a
// plausible thing for someone to drop into assets/images/ later, and a decoder that quietly returns garbage
// for one of those is worse than one that fails: the image would train and score without ever being wrong.
//
// These two writers hand-build BITMAPINFOHEADER files rather than using x/image/bmp's encoder, because that
// encoder only emits 24/32-bit and the interesting case here is the 8-bit palette file it cannot make.

// bmpIndexed writes a BI_RGB 8-bit BMP with a 256-entry grey palette, bottom-up rows padded to 4 bytes.
func bmpIndexed(w, h int, val func(x, y int) int) []byte {
	rowLen := (w + 3) / 4 * 4
	dataLen := rowLen * h
	headerLen := 14 + 40 + 256*4
	var b bytes.Buffer
	b.Write([]byte("BM"))
	binary.Write(&b, binary.LittleEndian, uint32(headerLen+dataLen))
	binary.Write(&b, binary.LittleEndian, uint32(0))
	binary.Write(&b, binary.LittleEndian, uint32(headerLen))
	binary.Write(&b, binary.LittleEndian, uint32(40))
	binary.Write(&b, binary.LittleEndian, int32(w))
	binary.Write(&b, binary.LittleEndian, int32(h))
	binary.Write(&b, binary.LittleEndian, uint16(1))
	binary.Write(&b, binary.LittleEndian, uint16(8))
	binary.Write(&b, binary.LittleEndian, uint32(0)) // BI_RGB, not BI_BITFIELDS
	binary.Write(&b, binary.LittleEndian, uint32(dataLen))
	binary.Write(&b, binary.LittleEndian, int32(2835))
	binary.Write(&b, binary.LittleEndian, int32(2835))
	binary.Write(&b, binary.LittleEndian, uint32(256))
	binary.Write(&b, binary.LittleEndian, uint32(0))
	for i := 0; i < 256; i++ {
		b.WriteByte(byte(i))
		b.WriteByte(byte(i))
		b.WriteByte(byte(i))
		b.WriteByte(0)
	}
	for y := h - 1; y >= 0; y-- {
		for x := 0; x < w; x++ {
			b.WriteByte(byte(val(x, y)))
		}
		b.Write(make([]byte, rowLen-w))
	}
	return b.Bytes()
}

// bmpRGB24 writes the BI_RGB 24-bit layout every synthetic crop in assets/images/ uses.
func bmpRGB24(w, h int, val func(x, y int) int) []byte {
	rowLen := (w*3 + 3) / 4 * 4
	headerLen := 14 + 40
	var b bytes.Buffer
	b.Write([]byte("BM"))
	binary.Write(&b, binary.LittleEndian, uint32(headerLen+rowLen*h))
	binary.Write(&b, binary.LittleEndian, uint32(0))
	binary.Write(&b, binary.LittleEndian, uint32(headerLen))
	binary.Write(&b, binary.LittleEndian, uint32(40))
	binary.Write(&b, binary.LittleEndian, int32(w))
	binary.Write(&b, binary.LittleEndian, int32(h))
	binary.Write(&b, binary.LittleEndian, uint16(1))
	binary.Write(&b, binary.LittleEndian, uint16(24))
	binary.Write(&b, binary.LittleEndian, uint32(0))
	binary.Write(&b, binary.LittleEndian, uint32(rowLen*h))
	binary.Write(&b, binary.LittleEndian, int32(2835))
	binary.Write(&b, binary.LittleEndian, int32(2835))
	binary.Write(&b, binary.LittleEndian, uint32(0))
	binary.Write(&b, binary.LittleEndian, uint32(0))
	for y := h - 1; y >= 0; y-- {
		for x := 0; x < w; x++ {
			v := byte(val(x, y))
			b.WriteByte(v) // B
			b.WriteByte(v) // G
			b.WriteByte(v) // R — grey, so channel order cannot be the thing that breaks
		}
		b.Write(make([]byte, rowLen-w*3))
	}
	return b.Bytes()
}

func writeFile(t *testing.T, dir, name string, data []byte) string {
	t.Helper()
	p := filepath.Join(dir, name)
	if err := os.WriteFile(p, data, 0o644); err != nil {
		t.Fatal(err)
	}
	return p
}

// TestExoticFormats is the "what happens when someone adds a file type the dataset does not have" test.
// The shipped preprocessing options are the ones under test, because that combination (30×30, stretch not
// pad, /255) is what every number in SPEC.md rests on.
func TestExoticFormats(t *testing.T) {
	dir := t.TempDir()
	rgb := Options{Width: 30, Height: 30, Channels: 3, Resample: config.ResampleApproxBilinear, Normalize: config.NormalizeZeroToOne}
	luma := rgb
	luma.Channels = 1

	ramp := func(x, y int) int { return (x + y*3) % 256 }

	t.Run("8-bit indexed BMP reads as the palette says", func(t *testing.T) {
		got, err := Load(writeFile(t, dir, "idx.bmp", bmpIndexed(80, 60, ramp)), rgb)
		if err != nil {
			t.Fatalf("Load(8-bit BMP) = %v", err)
		}
		if len(got) != rgb.Features() {
			t.Fatalf("features = %d, want %d", len(got), rgb.Features())
		}
		// The same picture as a 24-bit file must normalise to the same numbers: if the palette were being
		// ignored or the rows were still bottom-up, one of these two files would differ.
		want, err := Load(writeFile(t, dir, "rgb.bmp", bmpRGB24(80, 60, ramp)), rgb)
		if err != nil {
			t.Fatal(err)
		}
		for i := range want {
			if got[i] != want[i] {
				t.Fatalf("feature %d = %v, want %v — 8-bit and 24-bit disagree", i, got[i], want[i])
			}
		}
	})

	t.Run("1×1 BMP stretches to the whole feature vector", func(t *testing.T) {
		got, err := Load(writeFile(t, dir, "dot.bmp", bmpRGB24(1, 1, func(x, y int) int { return 200 })), rgb)
		if err != nil {
			t.Fatalf("Load(1×1 BMP) = %v", err)
		}
		// zeroToOne on a flat 200 image stays flat however the resampler stretches it.
		if want := float32(200) / 255; got[0] != want {
			t.Fatalf("first feature = %v, want %v", got[0], want)
		}
		for i, v := range got {
			if v != got[0] {
				t.Fatalf("feature %d = %v, want flat %v", i, v, got[0])
			}
		}
	})

	t.Run("extreme aspect ratios survive the stretch", func(t *testing.T) {
		for _, tc := range []struct {
			name string
			data []byte
		}{{"wide.bmp", bmpRGB24(200, 3, ramp)}, {"tall.bmp", bmpRGB24(3, 200, ramp)}} {
			got, err := Load(writeFile(t, dir, tc.name, tc.data), rgb)
			if err != nil {
				t.Fatalf("Load(%s) = %v", tc.name, err)
			}
			if len(got) != rgb.Features() {
				t.Fatalf("%s features = %d, want %d", tc.name, len(got), rgb.Features())
			}
			for i, v := range got {
				if v < 0 || v > 1 {
					t.Fatalf("%s feature %d = %v, want the [0,1] zeroToOne range", tc.name, i, v)
				}
			}
		}
	})

	t.Run("PNG and the luma config", func(t *testing.T) {
		var buf bytes.Buffer
		img := image.NewNRGBA(image.Rect(0, 0, 9, 7))
		for i := range img.Pix {
			img.Pix[i] = byte(i * 7)
		}
		if err := png.Encode(&buf, img); err != nil {
			t.Fatal(err)
		}
		p := writeFile(t, dir, "plain.png", buf.Bytes())
		if got, err := Load(p, rgb); err != nil {
			t.Fatalf("Load(PNG) = %v", err)
		} else if len(got) != rgb.Features() {
			t.Fatalf("PNG features = %d, want %d", len(got), rgb.Features())
		}
		// Channels: 1 is an ablation lever (§5.1), so the exotic containers have to feed it too.
		if got, err := Load(p, luma); err != nil {
			t.Fatalf("Load(PNG, luma) = %v", err)
		} else if len(got) != luma.Features() {
			t.Fatalf("luma features = %d, want %d", len(got), luma.Features())
		}
		for _, ext := range []string{"idx.bmp", "wide.bmp"} {
			if _, err := Load(filepath.Join(dir, ext), luma); err != nil {
				t.Errorf("Load(%s, luma) = %v", ext, err)
			}
		}
	})
}
