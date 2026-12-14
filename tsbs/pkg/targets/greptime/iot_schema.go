// Package greptime provides shared helpers used by GreptimeDB-targeted TSBS
// commands. It currently exposes the IoT schema with explicit INVERTED INDEX
// declarations on the tag columns the IoT queries filter on most heavily.
package greptime

import (
	"encoding/base64"
	"fmt"
	"io/ioutil"
	"net/http"
	"net/url"
	"strings"
)

// IoTTables is the fixed list of IoT measurements emitted by
// `tsbs_generate_data --use-case=iot --format=influx`.
var IoTTables = []string{"readings", "diagnostics"}

// IoTTags is the InfluxDB tag set shared by both IoT measurements.
// Order mirrors the line-protocol emission order so that the resulting
// PRIMARY KEY matches what GreptimeDB would build via auto-create.
var IoTTags = []string{"name", "fleet", "driver", "model", "device_version"}

// IoTInvertedIndexTags lists the subset of tag columns that receive
// INVERTED INDEX. Selection is driven by tsbs IoT query analysis:
// `name` is the primary point-lookup column, `fleet` is the most
// frequent equality filter.
var IoTInvertedIndexTags = map[string]bool{
	"name":  true,
	"fleet": true,
}

// IoTCreateTableSQL renders the CREATE TABLE statement for a single IoT
// measurement. Field columns are intentionally omitted: GreptimeDB's
// influx-LP write path adds them on first ingest via ALTER TABLE.
//
// TIMESTAMP(9) matches the default LP precision (Precision::Nanosecond).
func IoTCreateTableSQL(table string) string {
	cols := []string{`"greptime_timestamp" TIMESTAMP(9) NOT NULL`}
	for _, tag := range IoTTags {
		col := fmt.Sprintf(`"%s" STRING NULL`, tag)
		if IoTInvertedIndexTags[tag] {
			col += " INVERTED INDEX"
		}
		cols = append(cols, col)
	}
	cols = append(cols, `TIME INDEX ("greptime_timestamp")`)
	pk := make([]string, len(IoTTags))
	for i, tag := range IoTTags {
		pk[i] = fmt.Sprintf(`"%s"`, tag)
	}
	cols = append(cols, fmt.Sprintf("PRIMARY KEY (%s)", strings.Join(pk, ", ")))
	return fmt.Sprintf("CREATE TABLE IF NOT EXISTS \"%s\" (\n  %s\n)",
		table, strings.Join(cols, ",\n  "))
}

// CreateIoTTables issues CREATE TABLE IF NOT EXISTS for every measurement in
// IoTTables against the GreptimeDB at daemonURL. Idempotent: callers may run
// it after a `create database` to ensure the tables exist before ingest
// begins. Empty username/password skips Basic auth.
func CreateIoTTables(daemonURL, dbName, username, password string) error {
	client := &http.Client{}
	for _, table := range IoTTables {
		if err := executeSQL(client, daemonURL, dbName, username, password, IoTCreateTableSQL(table)); err != nil {
			return fmt.Errorf("create table %s: %w", table, err)
		}
	}
	return nil
}

func executeSQL(client *http.Client, daemonURL, dbName, username, password, sql string) error {
	u := fmt.Sprintf("%s/v1/sql?db=%s&sql=%s",
		daemonURL, url.QueryEscape(dbName), url.QueryEscape(sql))
	req, err := http.NewRequest("GET", u, nil)
	if err != nil {
		return err
	}
	if username != "" || password != "" {
		encoded := base64.StdEncoding.EncodeToString([]byte(username + ":" + password))
		req.Header.Set("Authorization", "Basic "+encoded)
	}
	resp, err := client.Do(req)
	if err != nil {
		return err
	}
	defer resp.Body.Close()
	body, _ := ioutil.ReadAll(resp.Body)
	if resp.StatusCode != http.StatusOK {
		return fmt.Errorf("status=%d body=%s", resp.StatusCode, string(body))
	}
	return nil
}
