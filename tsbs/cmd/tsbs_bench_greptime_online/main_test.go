package main

import (
	"encoding/gob"
	"io"
	"os"
	"path/filepath"
	"testing"
	"time"

	"github.com/timescale/tsbs/pkg/query"
)

func TestParseRatio(t *testing.T) {
	r, w, err := parseRatio("2:11")
	if err != nil {
		t.Fatalf("parseRatio returned error: %v", err)
	}
	if r != 2 || w != 11 {
		t.Fatalf("unexpected ratio: got %d:%d", r, w)
	}

	for _, raw := range []string{"", "1", "a:1", "1:0", "0:1"} {
		if _, _, err := parseRatio(raw); err == nil {
			t.Fatalf("expected error for ratio %q", raw)
		}
	}
}

func TestSafeTag(t *testing.T) {
	for _, tag := range []string{"run1", "cpu-gpu", "a.b_c-1"} {
		if !isSafeTag(tag) {
			t.Fatalf("expected tag %q to be safe", tag)
		}
	}
	for _, tag := range []string{"", "a/b", "a b", "../x"} {
		if isSafeTag(tag) {
			t.Fatalf("expected tag %q to be unsafe", tag)
		}
	}
}

func TestScheduleRatio(t *testing.T) {
	ratioReads, ratioWrites := uint64(1), uint64(3)
	var got []byte

	for i := uint64(0); i < 8; i++ {
		if shouldScheduleReadSlot(i, ratioReads, ratioWrites) {
			got = append(got, 'R')
		} else {
			got = append(got, 'W')
		}
	}

	if string(got) != "WWWRWWWR" {
		t.Fatalf("unexpected schedule: %s", got)
	}
}

func TestLoadQueriesSortedAndReuse(t *testing.T) {
	dir := t.TempDir()
	dataFile := filepath.Join(dir, "data.lp")
	writeQueryFile(t, filepath.Join(dir, "data-b.dat"), 2)
	writeQueryFile(t, filepath.Join(dir, "data-a.dat"), 1)
	writeQueryFile(t, filepath.Join(dir, "other-c.dat"), 1)
	if err := os.WriteFile(filepath.Join(dir, "ignored.txt"), []byte("ignored"), 0644); err != nil {
		t.Fatal(err)
	}

	catalog, err := loadQueries(dir, dataFile)
	if err != nil {
		t.Fatalf("loadQueries returned error: %v", err)
	}
	if len(catalog.sets) != 2 {
		t.Fatalf("unexpected query set count: %d", len(catalog.sets))
	}
	if catalog.sets[0].queryType != "data-a" || catalog.sets[1].queryType != "data-b" {
		t.Fatalf("query sets are not sorted by file name: %#v", catalog.sets)
	}

	first := catalog.nextQuery()
	second := catalog.nextQuery()
	third := catalog.nextQuery()
	if first.queryType != "data-a" || second.queryType != "data-b" || third.queryType != "data-a" {
		t.Fatalf("unexpected round-robin order: %s, %s, %s", first.queryType, second.queryType, third.queryType)
	}
	if catalog.sets[0].reuse != 1 {
		t.Fatalf("expected a.dat to be reused once, got %d", catalog.sets[0].reuse)
	}
}

func TestBatchReaderFixedBatchSize(t *testing.T) {
	path := filepath.Join(t.TempDir(), "data.lp")
	data := "m f=1 1\nm f=2 2\nm f=3 3\n"
	if err := os.WriteFile(path, []byte(data), 0644); err != nil {
		t.Fatal(err)
	}

	reader, file, err := newBatchReader(path)
	if err != nil {
		t.Fatalf("newBatchReader returned error: %v", err)
	}
	defer file.Close()

	batch, err := reader.next(2)
	if err != nil {
		t.Fatalf("next returned error: %v", err)
	}
	if batch.rows != 2 {
		t.Fatalf("unexpected rows: %d", batch.rows)
	}

	if _, err := reader.next(2); err != io.ErrUnexpectedEOF {
		t.Fatalf("expected short final batch to return io.ErrUnexpectedEOF, got %v", err)
	}
}

func TestShouldContinueFormalBenchmark(t *testing.T) {
	now := time.Unix(100, 0)
	deadline := now.Add(time.Minute)

	if !shouldContinueFormalBenchmark(now, deadline, false) {
		t.Fatalf("expected duration mode to continue before deadline")
	}
	if shouldContinueFormalBenchmark(deadline, deadline, false) {
		t.Fatalf("expected duration mode to stop at deadline")
	}
	if !shouldContinueFormalBenchmark(deadline.Add(time.Hour), deadline, true) {
		t.Fatalf("expected ingest-all mode to ignore deadline")
	}
}

func TestValidateConfigAllowsZeroDurationWithIngestAll(t *testing.T) {
	dir := t.TempDir()
	dataFile := filepath.Join(dir, "data.lp")
	if err := os.WriteFile(dataFile, []byte("m f=1 1\n"), 0644); err != nil {
		t.Fatal(err)
	}

	cfg := config{
		dataFile:    dataFile,
		queryDir:    dir,
		tag:         "ingest-all",
		batchSize:   1,
		workers:     1,
		warmup:      10 * time.Minute,
		duration:    0,
		reporting:   time.Second,
		ingestAll:   true,
		ratioReads:  1,
		ratioWrites: 1,
	}
	if err := validateConfig(cfg); err != nil {
		t.Fatalf("validateConfig returned error: %v", err)
	}
}

func writeQueryFile(t *testing.T, path string, n int) {
	t.Helper()
	f, err := os.Create(path)
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()

	enc := gob.NewEncoder(f)
	for i := 0; i < n; i++ {
		q := query.HTTP{
			HumanLabel: []byte(filepath.Base(path)),
			Method:     []byte("POST"),
			Path:       []byte("/v1/sql?sql=select+1"),
			RawQuery:   []byte("select 1"),
		}
		if err := enc.Encode(&q); err != nil {
			t.Fatal(err)
		}
	}
}
