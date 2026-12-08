package main

import (
	"fmt"
	"runtime"
	"runtime/debug"
	"strings"
)

// Version is the release marker; `go build -ldflags "-X main.Version=v1.2"` overrides it.
var Version = "0.1.0-dev"

// versionLine prints what actually ran, because "it worked on my machine" is not a reproduction.
//
// The GoMLX version is read from the binary's own module info rather than hard-coded, so the line cannot
// drift from the go.mod pin (SPEC.md §2: the API surface was verified against v0.28.47/48).
func versionLine() string {
	var gomlx, revision, buildDate string
	if info, ok := debug.ReadBuildInfo(); ok {
		for _, dep := range info.Deps {
			if dep.Path == "github.com/gomlx/gomlx" {
				gomlx = dep.Version
			}
		}
		for _, s := range info.Settings {
			switch s.Key {
			case "vcs.revision":
				revision = short(s.Value)
			case "vcs.time":
				buildDate = short(s.Value)
			}
		}
	}
	if gomlx == "" {
		gomlx = "(unknown)"
	}
	parts := []string{fmt.Sprintf("mlp %s", Version), "GoMLX " + gomlx,
		fmt.Sprintf("%s %s/%s", strings.TrimPrefix(runtime.Version(), "go"), runtime.GOOS, runtime.GOARCH)}
	if revision != "" {
		parts = append(parts, "git "+revision)
		if buildDate != "" {
			parts[len(parts)-1] += " " + buildDate
		}
	}
	return strings.Join(parts, " · ")
}

func short(s string) string {
	if len(s) > 10 {
		return s[:10]
	}
	return s
}
