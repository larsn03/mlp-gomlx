package imagex

import (
	"context"
	"fmt"
	"sync"
)

// Item is one image plus whatever the caller needs to carry along with it (label, domain, relative path).
// The imagex package knows nothing about classes; --train and --classify fill Meta in.
type Item struct {
	Path string
	Meta map[string]string
}

// Skipped is one image that could not be read, with the reason. §3.4: these are logged and left out of the
// success-rate denominator; they never abort a run.
type Skipped struct {
	Item Item
	Err  error
}

// Batch is one decoded minibatch. X[i] belongs to Items[i]; both slices are reused conceptually and must
// not be retained after the yield callback returns (copy what you need).
type Batch struct {
	X     [][]float32
	Items []Item
}

// StreamOptions configures Stream.
type StreamOptions struct {
	Options   Options
	BatchSize int
	Workers   int

	// OnSkip is called for every unreadable image. It may be called from several goroutines at once, so
	// the caller must serialise it (the CLI wraps its writer in a mutex).
	OnSkip func(Skipped)

	// QueueDepth caps how many decoded batches may be in flight. Default: Workers+1, which keeps memory
	// at ~(Workers+2) × BatchSize × 2 700 floats — ~4 MB at 128×8.
	QueueDepth int
}

// Stream decodes items in batches of BatchSize with Workers goroutines and hands each finished batch to
// yield, stopping early when yield returns false or ctx is cancelled.
//
// JPEG decoding of a 3 750×3 750 photo costs ~140 ms, i.e. ~7 images/s single-threaded, while the MLP
// itself classifies 7 000+/s — without parallel decoders the GPU-equivalent of this program would idle
// (SPEC.md §8: 4 workers = 476 images/s, 8 = 747, 12 = 857 for the whole tree). Batches therefore arrive
// in completion order; callers sort their output afterwards (classify.log is written in class/path order).
func Stream(ctx context.Context, items []Item, opt StreamOptions, yield func(*Batch) bool) error {
	if opt.BatchSize < 1 {
		opt.BatchSize = 1
	}
	if opt.Workers < 1 {
		opt.Workers = 1
	}
	if opt.QueueDepth < 1 {
		opt.QueueDepth = opt.Workers + 1
	}
	if err := opt.Options.Validate(); err != nil {
		return err
	}

	chunks := make([][]Item, 0, (len(items)+opt.BatchSize-1)/opt.BatchSize)
	for start := 0; start < len(items); start += opt.BatchSize {
		end := min(start+opt.BatchSize, len(items))
		chunks = append(chunks, items[start:end])
	}

	var (
		quit    = make(chan struct{})
		jobs    = make(chan int)
		results = make(chan *Batch, opt.QueueDepth)
		wg      sync.WaitGroup
		once    sync.Once
	)
	stop := func() { once.Do(func() { close(quit) }) }

	for w := 0; w < opt.Workers; w++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for idx := range jobs {
				chunk := chunks[idx]
				batch := &Batch{X: make([][]float32, 0, len(chunk)), Items: make([]Item, 0, len(chunk))}
				for _, it := range chunk {
					vec, err := Load(it.Path, opt.Options)
					if err != nil {
						// A broken image is not fatal: log it and carry on (§3.4).
						if opt.OnSkip != nil {
							opt.OnSkip(Skipped{Item: it, Err: err})
						}
						continue
					}
					batch.X = append(batch.X, vec)
					batch.Items = append(batch.Items, it)
				}
				if len(batch.Items) == 0 {
					continue
				}
				select {
				case results <- batch:
				case <-quit:
					return
				}
			}
		}()
	}

	// Close results once every worker is done sending, so the consumer's range terminates normally.
	closed := make(chan struct{})
	go func() {
		wg.Wait()
		close(results)
		close(closed)
	}()

	// Feed the workers.
	feedDone := make(chan struct{})
	go func() {
		defer close(feedDone)
		defer close(jobs)
		for i := range chunks {
			select {
			case jobs <- i:
			case <-quit:
				return
			case <-ctx.Done():
				return
			}
		}
	}()

	// Deliver.
consumer:
	for {
		select {
		case batch, ok := <-results:
			if !ok {
				break consumer
			}
			if !yield(batch) {
				stop()
				break consumer
			}
		case <-ctx.Done():
			stop()
			break consumer
		}
	}
	// Let the workers finish: closing quit unblocks any sender, closing jobs ends every range.
	stop()
	<-feedDone
	<-closed
	// Drop batches that were produced after the consumer left; they would otherwise hold memory.
	for range results {
	}
	return ctx.Err()
}

// String is for debug logging.
func (b *Batch) String() string { return fmt.Sprintf("batch(%d items)", len(b.Items)) }
