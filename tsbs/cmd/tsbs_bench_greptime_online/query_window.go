package main

import (
	"fmt"
	"net/url"
	"regexp"
	"strings"
	"time"

	"github.com/timescale/tsbs/pkg/query"
)

var historicalTimePredicate = regexp.MustCompile(`"greptime_timestamp"\s*(?:<=|>=|<|>|=)\s*'[^']+'`)

// Window the source relation so every aggregate and latest-value query sees hot data.
func recentQuery(q query.HTTP, end time.Time, window time.Duration) query.HTTP {
	sql := historicalTimePredicate.ReplaceAllString(string(q.RawQuery), "TRUE")
	source := fmt.Sprintf(`FROM (SELECT * FROM "readings" WHERE "greptime_timestamp" > '%s' AND "greptime_timestamp" <= '%s') AS "readings"`, end.Add(-window).UTC().Format(time.RFC3339Nano), end.UTC().Format(time.RFC3339Nano))
	sql = strings.Replace(sql, `FROM "readings"`, source, 1)
	q = cloneHTTPQuery(q)
	q.RawQuery = []byte(sql)
	path, err := url.Parse(string(q.Path))
	if err != nil {
		panic(err)
	}
	values := path.Query()
	values.Set("sql", sql)
	path.RawQuery = values.Encode()
	q.Path = []byte(path.String())
	return q
}
