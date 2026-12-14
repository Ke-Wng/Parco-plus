package main

import (
	"net/url"
	"strings"
	"testing"
	"time"

	"github.com/timescale/tsbs/pkg/query"
)

func TestRecentQuery(t *testing.T) {
	end := time.Date(2026, 1, 2, 1, 0, 0, 123, time.UTC)
	for _, sql := range []string{
		`SELECT "name", max("greptime_timestamp") FROM "readings" GROUP BY "name"`,
		`SELECT avg("velocity") FROM "readings" WHERE "greptime_timestamp" >= '2026-01-01T00:00:00Z' AND "greptime_timestamp" < '2026-01-02T00:00:00Z' AND "fleet" = 'West'`,
	} {
		original := query.HTTP{RawQuery: []byte(sql), Path: []byte("/v1/sql?sql=" + url.QueryEscape(sql))}
		got := recentQuery(original, end, 30*time.Minute)
		parsed, err := url.Parse(string(got.Path))
		if err != nil || parsed.Query().Get("sql") != string(got.RawQuery) {
			t.Fatalf("request URL does not match executed SQL: %v", err)
		}
		for _, want := range []string{"2026-01-02T00:30:00.000000123Z", "2026-01-02T01:00:00.000000123Z"} {
			if !strings.Contains(string(got.RawQuery), want) {
				t.Fatalf("window bound missing: %s", got.RawQuery)
			}
		}
		if strings.Contains(string(got.RawQuery), "2026-01-01") || string(original.RawQuery) != sql {
			t.Fatalf("old predicate retained or shared query mutated: %s", got.RawQuery)
		}
	}
}
