package config

import (
	"errors"
	"fmt"
	"os"
)

// writeAtomically writes through a temporary file in the same directory and renames it into place. The
// files written here (config.sha256, classes.txt) are the inputs of the next command, so a crash must not
// leave a half-written one behind.
func writeAtomically(p string, data []byte, mode os.FileMode) error {
	tmp := p + ".tmp"
	if err := os.WriteFile(tmp, data, mode); err != nil {
		return err
	}
	return os.Rename(tmp, p)
}

// readOrMissing reads a file. A missing file is returned as-is (os.ErrNotExist) so callers can tell
// "nothing trained yet" apart from "the install is broken"; every other failure is wrapped.
func readOrMissing(p string) ([]byte, error) {
	data, err := os.ReadFile(p)
	if err != nil {
		if errors.Is(err, os.ErrNotExist) {
			return nil, err
		}
		return nil, fmt.Errorf("config: cannot read %s: %w", p, err)
	}
	return data, nil
}
