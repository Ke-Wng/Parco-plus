package main

import (
	"bufio"
	"bytes"
	"compress/gzip"
	"encoding/base64"
	"encoding/csv"
	"encoding/gob"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"io/ioutil"
	"net/http"
	"net/url"
	"os"
	"path/filepath"
	"sort"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
	"time"

	"github.com/timescale/tsbs/pkg/query"
	"github.com/timescale/tsbs/pkg/targets/greptime"
)

type config struct {
	url                string
	dbName             string
	dataFile           string
	queryDir           string
	resultsDir         string
	tag                string
	runID              string
	consistency        string
	username           string
	password           string
	batchSize          int
	workers            int
	warmup             time.Duration
	duration           time.Duration
	reporting          time.Duration
	ingestAll          bool
	ratioReads         uint64
	ratioWrites        uint64
	gzip               bool
	doCreateDB         bool
	precreateIoTTables bool
	strictFormalWindow bool
	queryWindow        time.Duration
	queryWindowStart   string
}

type lpBatch struct {
	body    []byte
	rows    int
	metrics int
	bytes   int
}

type batchReader struct {
	scanner    *bufio.Scanner
	gzipReader *gzip.Reader
	mu         sync.Mutex
}

func newBatchReader(path string) (*batchReader, *os.File, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, nil, err
	}
	var input io.Reader = f
	var gzipReader *gzip.Reader
	if strings.HasSuffix(strings.ToLower(path), ".gz") {
		gzipReader, err = gzip.NewReader(f)
		if err != nil {
			f.Close()
			return nil, nil, fmt.Errorf("open gzip input %s: %w", path, err)
		}
		input = gzipReader
	}
	scanner := bufio.NewScanner(input)
	scanner.Buffer(make([]byte, 1024*1024), 64*1024*1024)
	return &batchReader{scanner: scanner, gzipReader: gzipReader}, f, nil
}

func (r *batchReader) close() error {
	if r.gzipReader != nil {
		return r.gzipReader.Close()
	}
	return nil
}

func (r *batchReader) next(batchSize int) (*lpBatch, error) {
	r.mu.Lock()
	defer r.mu.Unlock()

	var buf bytes.Buffer
	rows := 0
	metrics := 0
	for rows < batchSize {
		if !r.scanner.Scan() {
			if err := r.scanner.Err(); err != nil {
				return nil, err
			}
			if rows == 0 {
				return nil, io.EOF
			}
			return nil, io.ErrUnexpectedEOF
		}
		line := append([]byte(nil), r.scanner.Bytes()...)
		metrics += countLineProtocolMetrics(line)
		buf.Write(line)
		buf.WriteByte('\n')
		rows++
	}

	body := append([]byte(nil), buf.Bytes()...)
	return &lpBatch{body: body, rows: rows, metrics: metrics, bytes: len(body)}, nil
}

func countLineProtocolMetrics(line []byte) int {
	parts := bytes.SplitN(line, []byte(" "), 3)
	if len(parts) != 3 || len(parts[1]) == 0 {
		return 0
	}
	return bytes.Count(parts[1], []byte(",")) + 1
}

type queryItem struct {
	queryType string
	file      string
	index     int
	q         query.HTTP
}

type querySet struct {
	queryType string
	file      string
	items     []queryItem
	next      int
	reuse     uint64
}

func (s *querySet) nextQuery() queryItem {
	if s.next >= len(s.items) {
		s.next = 0
		s.reuse++
	}
	item := s.items[s.next]
	item.index = s.next
	s.next++
	return item
}

type queryCatalog struct {
	sets []querySet
	next int
}

func (c *queryCatalog) nextQuery() queryItem {
	item, _ := c.nextQueryWithReuse()
	return item
}

func (c *queryCatalog) nextQueryWithReuse() (queryItem, uint64) {
	set := &c.sets[c.next]
	item := set.nextQuery()
	reuse := set.reuse
	c.next++
	if c.next >= len(c.sets) {
		c.next = 0
	}
	return item, reuse
}

func loadQueries(dir string, dataFile string) (*queryCatalog, error) {
	entries, err := ioutil.ReadDir(dir)
	if err != nil {
		return nil, err
	}

	prefix := filepath.Base(dataFile)
	for ext := filepath.Ext(prefix); ext != ""; ext = filepath.Ext(prefix) {
		prefix = strings.TrimSuffix(prefix, ext)
	}
	var files []string
	for _, entry := range entries {
		if entry.IsDir() || filepath.Ext(entry.Name()) != ".dat" {
			continue
		}
		if !strings.HasPrefix(entry.Name(), prefix) {
			continue
		}
		files = append(files, filepath.Join(dir, entry.Name()))
	}
	sort.Strings(files)
	if len(files) == 0 {
		return nil, fmt.Errorf("no .dat files with prefix %q found in query dir: %s", prefix, dir)
	}

	catalog := &queryCatalog{}
	for _, path := range files {
		items, err := loadQueryFile(path)
		if err != nil {
			return nil, err
		}
		if len(items) == 0 {
			return nil, fmt.Errorf("query file is empty: %s", path)
		}

		queryType := strings.TrimSuffix(filepath.Base(path), filepath.Ext(path))
		for i := range items {
			items[i].queryType = queryType
			items[i].file = path
			items[i].index = i
		}
		catalog.sets = append(catalog.sets, querySet{
			queryType: queryType,
			file:      path,
			items:     items,
		})
	}
	return catalog, nil
}

func loadQueryFile(path string) ([]queryItem, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	defer f.Close()

	decoder := gob.NewDecoder(bufio.NewReaderSize(f, 4<<20))
	var items []queryItem
	for {
		var q query.HTTP
		if err := decoder.Decode(&q); err != nil {
			if errors.Is(err, io.EOF) {
				break
			}
			return nil, fmt.Errorf("decode query file %s: %w", path, err)
		}
		items = append(items, queryItem{q: cloneHTTPQuery(q)})
	}
	return items, nil
}

func cloneHTTPQuery(q query.HTTP) query.HTTP {
	return query.HTTP{
		HumanLabel:       append([]byte(nil), q.HumanLabel...),
		HumanDescription: append([]byte(nil), q.HumanDescription...),
		Method:           append([]byte(nil), q.Method...),
		Path:             append([]byte(nil), q.Path...),
		Body:             append([]byte(nil), q.Body...),
		RawQuery:         append([]byte(nil), q.RawQuery...),
		StartTimestamp:   q.StartTimestamp,
		EndTimestamp:     q.EndTimestamp,
	}
}

type jobKind int

const (
	jobKindWrite jobKind = iota
	jobKindRead
)

type benchmarkJob struct {
	kind        jobKind
	id          uint64
	phase       string
	scheduledAt time.Time
	batch       *lpBatch
	item        queryItem
	reuseCount  uint64
}

type writeResult struct {
	requestID   uint64
	phase       string
	scheduledAt time.Time
	startAt     time.Time
	endAt       time.Time
	latencyMS   float64
	statusCode  int
	err         string
	rows        int
	metrics     int
	bytes       int
}

type queryResult struct {
	requestID   uint64
	queryType   string
	queryFile   string
	queryIndex  int
	reuseCount  uint64
	scheduledAt time.Time
	startAt     time.Time
	endAt       time.Time
	latencyMS   float64
	statusCode  int
	err         string
	rawQuery    string
}

type latencySummary struct {
	Count int     `json:"count"`
	Min   float64 `json:"min_ms"`
	P50   float64 `json:"p50_ms"`
	P95   float64 `json:"p95_ms"`
	P99   float64 `json:"p99_ms"`
	Max   float64 `json:"max_ms"`
}

type queryTypeSummary struct {
	Count       int            `json:"count"`
	ReuseCount  uint64         `json:"reuse_count"`
	Latency     latencySummary `json:"latency"`
	ErrorCount  int            `json:"error_count"`
	QueryFile   string         `json:"query_file"`
	LoadedCount int            `json:"loaded_count"`
}

type summary struct {
	RunID                  string                      `json:"run_id"`
	Tag                    string                      `json:"tag"`
	DataFile               string                      `json:"data_file"`
	QueryDir               string                      `json:"query_dir"`
	QueryFiles             []string                    `json:"query_files"`
	URL                    string                      `json:"url"`
	DBName                 string                      `json:"db_name"`
	BatchSize              int                         `json:"batch_size"`
	Workers                int                         `json:"workers"`
	ReportingSeconds       float64                     `json:"reporting_seconds"`
	WarmupSeconds          float64                     `json:"warmup_seconds"`
	DurationSeconds        float64                     `json:"duration_seconds"`
	IngestAll              bool                        `json:"ingest_all"`
	ReadWriteRatioTarget   string                      `json:"read_write_ratio_target"`
	ReadWriteRatioActual   float64                     `json:"read_write_ratio_actual"`
	StartTime              string                      `json:"start_time"`
	EndTime                string                      `json:"end_time"`
	EndReason              string                      `json:"end_reason"`
	DataExhausted          bool                        `json:"data_exhausted"`
	WarmupWriteRequests    int                         `json:"warmup_write_requests"`
	WarmupRows             int                         `json:"warmup_rows"`
	WarmupMetrics          int                         `json:"warmup_metrics"`
	FormalWriteRequests    int                         `json:"formal_write_requests"`
	FormalRows             int                         `json:"formal_rows"`
	FormalMetrics          int                         `json:"formal_metrics"`
	FormalReadRequests     int                         `json:"formal_read_requests"`
	ScheduledReadRequests  uint64                      `json:"scheduled_read_requests"`
	ScheduledWriteRequests uint64                      `json:"scheduled_write_requests"`
	FormalStartTime        string                      `json:"formal_start_time,omitempty"`
	FormalEndTime          string                      `json:"formal_end_time,omitempty"`
	DrainEndTime           string                      `json:"drain_end_time,omitempty"`
	WriteErrors            int                         `json:"write_errors"`
	ReadErrors             int                         `json:"read_errors"`
	FormalReadLatency      latencySummary              `json:"formal_read_latency"`
	QueryTypes             map[string]queryTypeSummary `json:"query_types"`
	Outputs                map[string]string           `json:"outputs"`
}

type recorder struct {
	writeCSV       *csv.Writer
	writeDetailCSV *csv.Writer
	queryCSV       *csv.Writer
	log            *os.File
	stop           chan struct{}
	done           chan struct{}

	mu                 sync.Mutex
	formalReadLats     []float64
	queryTypeLats      map[string][]float64
	queryTypeErrors    map[string]int
	currentWrite       writeInterval
	writeErrors        int
	readErrors         int
	warmupWrites       int
	formalWrites       int
	formalReads        int
	warmupRows         int
	formalRows         int
	warmupMetrics      int
	formalMetrics      int
	warmupBytes        int
	formalBytes        int
	strictFormalWindow bool
	formalStart        time.Time
	formalEnd          time.Time
}

type writeInterval struct {
	phase    string
	start    time.Time
	requests int
	rows     int
	metrics  int
	bytes    int
	errors   int
	lats     []float64
}

type benchmarkOutcome struct {
	endReason       string
	dataExhausted   bool
	scheduledReads  uint64
	scheduledWrites uint64
	formalStart     time.Time
	formalEnd       time.Time
	drainEnd        time.Time
}

func newRecorder(writeFile, writeDetailFile, queryFile, logFile string, reportingPeriod time.Duration, strictFormalWindow bool) (*recorder, func() error, error) {
	wf, err := os.Create(writeFile)
	if err != nil {
		return nil, nil, err
	}
	wdf, err := os.Create(writeDetailFile)
	if err != nil {
		wf.Close()
		return nil, nil, err
	}
	qf, err := os.Create(queryFile)
	if err != nil {
		wf.Close()
		wdf.Close()
		return nil, nil, err
	}
	lf, err := os.Create(logFile)
	if err != nil {
		wf.Close()
		wdf.Close()
		qf.Close()
		return nil, nil, err
	}

	r := &recorder{
		writeCSV:           csv.NewWriter(wf),
		writeDetailCSV:     csv.NewWriter(wdf),
		queryCSV:           csv.NewWriter(qf),
		log:                lf,
		stop:               make(chan struct{}),
		done:               make(chan struct{}),
		queryTypeLats:      make(map[string][]float64),
		queryTypeErrors:    make(map[string]int),
		strictFormalWindow: strictFormalWindow,
	}
	r.writeCSV.Write([]string{"phase", "duration_sec", "request_total", "request_per_sec", "row_total", "rows_per_sec", "metric_total", "metrics_per_sec", "byte_total", "bytes_per_sec", "errors", "latency_min_ms", "latency_p50_ms", "latency_p95_ms", "latency_p99_ms", "latency_max_ms"})
	r.writeDetailCSV.Write([]string{"request_id", "phase", "scheduled_at", "start_at", "end_at", "latency_ms", "status_code", "rows", "metrics", "bytes", "error"})
	r.queryCSV.Write([]string{"request_id", "phase", "query_type", "query_file", "query_index", "reuse_count", "scheduled_at", "start_at", "end_at", "latency_ms", "status_code", "error", "raw_query"})
	go r.reportWrites(reportingPeriod)

	closeFn := func() error {
		close(r.stop)
		<-r.done
		r.writeCSV.Flush()
		r.writeDetailCSV.Flush()
		r.queryCSV.Flush()
		err1 := r.writeCSV.Error()
		err2 := r.writeDetailCSV.Error()
		err3 := r.queryCSV.Error()
		err4 := wf.Close()
		err5 := wdf.Close()
		err6 := qf.Close()
		err7 := lf.Close()
		for _, err := range []error{err1, err2, err3, err4, err5, err6, err7} {
			if err != nil {
				return err
			}
		}
		return nil
	}
	return r, closeFn, nil
}

func (r *recorder) recordWrite(res writeResult) {
	r.mu.Lock()
	defer r.mu.Unlock()
	r.writeDetailCSV.Write([]string{
		strconv.FormatUint(res.requestID, 10), res.phase,
		formatTime(res.scheduledAt), formatTime(res.startAt), formatTime(res.endAt),
		formatFloat(res.latencyMS), strconv.Itoa(res.statusCode), strconv.Itoa(res.rows),
		strconv.Itoa(res.metrics), strconv.Itoa(res.bytes), res.err,
	})

	inFormalWindow := !r.strictFormalWindow || (!res.endAt.Before(r.formalStart) && !res.endAt.After(r.formalEnd))
	if res.phase == "formal" && r.strictFormalWindow && !inFormalWindow {
		return
	}
	if res.err != "" {
		if res.phase == "formal" || !r.strictFormalWindow {
			r.writeErrors++
		}
		if r.strictFormalWindow {
			return
		}
	}

	if res.phase == "warmup" {
		r.warmupWrites++
		r.warmupRows += res.rows
		r.warmupMetrics += res.metrics
		r.warmupBytes += res.bytes
	} else if !r.strictFormalWindow || (!res.endAt.Before(r.formalStart) && !res.endAt.After(r.formalEnd)) {
		r.formalWrites++
		r.formalRows += res.rows
		r.formalMetrics += res.metrics
		r.formalBytes += res.bytes
	}
	if r.currentWrite.requests > 0 && r.currentWrite.phase != res.phase {
		r.flushWriteIntervalLocked(res.endAt)
	}
	if r.currentWrite.requests == 0 {
		r.currentWrite.phase = res.phase
		r.currentWrite.start = res.endAt
	}
	r.currentWrite.requests++
	r.currentWrite.rows += res.rows
	r.currentWrite.metrics += res.metrics
	r.currentWrite.bytes += res.bytes
	r.currentWrite.lats = append(r.currentWrite.lats, res.latencyMS)
	if res.err != "" {
		r.currentWrite.errors++
	}
}

func (r *recorder) reportWrites(period time.Duration) {
	defer close(r.done)
	if period <= 0 {
		<-r.stop
		r.mu.Lock()
		r.flushWriteIntervalLocked(time.Now())
		r.mu.Unlock()
		return
	}

	ticker := time.NewTicker(period)
	defer ticker.Stop()
	for {
		select {
		case now := <-ticker.C:
			r.mu.Lock()
			r.flushWriteIntervalLocked(now)
			r.mu.Unlock()
		case <-r.stop:
			r.mu.Lock()
			r.flushWriteIntervalLocked(time.Now())
			r.mu.Unlock()
			return
		}
	}
}

func (r *recorder) flushWriteIntervalLocked(end time.Time) {
	interval := r.currentWrite
	if interval.requests == 0 {
		return
	}
	if !end.After(interval.start) {
		end = interval.start.Add(time.Nanosecond)
	}
	duration := end.Sub(interval.start).Seconds()
	lat := summarize(interval.lats)
	totalRequests := r.warmupWrites + r.formalWrites
	totalRows := r.warmupRows + r.formalRows
	totalMetrics := r.warmupMetrics + r.formalMetrics
	totalBytes := r.warmupBytes + r.formalBytes
	r.writeCSV.Write([]string{
		interval.phase,
		formatFloat(duration),
		strconv.Itoa(totalRequests),
		formatFloat(float64(interval.requests) / duration),
		strconv.Itoa(totalRows),
		formatFloat(float64(interval.rows) / duration),
		strconv.Itoa(totalMetrics),
		formatFloat(float64(interval.metrics) / duration),
		strconv.Itoa(totalBytes),
		formatFloat(float64(interval.bytes) / duration),
		strconv.Itoa(interval.errors),
		formatFloat(lat.Min),
		formatFloat(lat.P50),
		formatFloat(lat.P95),
		formatFloat(lat.P99),
		formatFloat(lat.Max),
	})
	r.writeCSV.Flush()
	r.currentWrite = writeInterval{}
}

func (r *recorder) recordQuery(res queryResult) {
	r.mu.Lock()
	defer r.mu.Unlock()
	inFormalWindow := !r.strictFormalWindow || (!res.endAt.Before(r.formalStart) && !res.endAt.After(r.formalEnd))
	r.queryCSV.Write([]string{
		strconv.FormatUint(res.requestID, 10), "formal", res.queryType, res.queryFile,
		strconv.Itoa(res.queryIndex), strconv.FormatUint(res.reuseCount, 10),
		formatTime(res.scheduledAt), formatTime(res.startAt), formatTime(res.endAt),
		formatFloat(res.latencyMS), strconv.Itoa(res.statusCode), res.err, res.rawQuery,
	})
	if !inFormalWindow {
		return
	}
	if res.err != "" {
		r.readErrors++
		r.queryTypeErrors[res.queryType]++
		if r.strictFormalWindow {
			return
		}
	}

	r.formalReads++
	r.formalReadLats = append(r.formalReadLats, res.latencyMS)
	r.queryTypeLats[res.queryType] = append(r.queryTypeLats[res.queryType], res.latencyMS)
}

func (r *recorder) setFormalWindow(start, end time.Time) {
	r.mu.Lock()
	defer r.mu.Unlock()
	r.formalStart = start
	r.formalEnd = end
}

func (r *recorder) snapshot(catalog *queryCatalog) (warmupWrites, warmupRows, warmupMetrics, formalWrites, formalRows, formalMetrics, formalReads, writeErrors, readErrors int, formalReadLats []float64, typeSummary map[string]queryTypeSummary) {
	r.mu.Lock()
	defer r.mu.Unlock()

	typeSummary = make(map[string]queryTypeSummary)
	for _, set := range catalog.sets {
		lats := append([]float64(nil), r.queryTypeLats[set.queryType]...)
		typeSummary[set.queryType] = queryTypeSummary{
			Count:       len(lats),
			ReuseCount:  set.reuse,
			Latency:     summarize(lats),
			ErrorCount:  r.queryTypeErrors[set.queryType],
			QueryFile:   set.file,
			LoadedCount: len(set.items),
		}
	}
	return r.warmupWrites, r.warmupRows, r.warmupMetrics, r.formalWrites, r.formalRows, r.formalMetrics, r.formalReads,
		r.writeErrors, r.readErrors,
		append([]float64(nil), r.formalReadLats...),
		typeSummary
}

type writeClient struct {
	latestDataTime atomic.Int64
	trackDataTime  bool
	client         *http.Client
	url            string
	authHeader     string
	gzip           bool
}

func newWriteClient(cfg config) *writeClient {
	u := cfg.url + "/v1/influxdb/write?consistency=" + url.QueryEscape(cfg.consistency) + "&db=" + url.QueryEscape(cfg.dbName)
	c := &writeClient{
		client: &http.Client{Transport: &http.Transport{MaxIdleConnsPerHost: 1024}},
		url:    u,
		gzip:   cfg.gzip,
	}
	if cfg.queryWindow > 0 {
		c.trackDataTime = true
		initial, _ := time.Parse(time.RFC3339, cfg.queryWindowStart)
		c.latestDataTime.Store(initial.UnixNano())
	}
	if cfg.username != "" || cfg.password != "" {
		encoded := base64.StdEncoding.EncodeToString([]byte(cfg.username + ":" + cfg.password))
		c.authHeader = "Basic " + encoded
	}
	return c
}

func (c *writeClient) write(batch *lpBatch) (int, error) {
	body := batch.body
	var reader io.Reader = bytes.NewReader(body)
	if c.gzip {
		var buf bytes.Buffer
		zw := gzip.NewWriter(&buf)
		if _, err := zw.Write(body); err != nil {
			return 0, err
		}
		if err := zw.Close(); err != nil {
			return 0, err
		}
		reader = &buf
	}

	req, err := http.NewRequest("POST", c.url, reader)
	if err != nil {
		return 0, err
	}
	req.Header.Set("Content-Type", "text/plain")
	if c.gzip {
		req.Header.Set("Content-Encoding", "gzip")
	}
	if c.authHeader != "" {
		req.Header.Set("Authorization", c.authHeader)
	}

	resp, err := c.client.Do(req)
	if err != nil {
		return 0, err
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusNoContent {
		body, _ := ioutil.ReadAll(resp.Body)
		return resp.StatusCode, fmt.Errorf("write failed: status=%d body=%s", resp.StatusCode, string(body))
	}
	io.Copy(ioutil.Discard, resp.Body)
	if c.trackDataTime {
		last := bytes.TrimSpace(batch.body)
		timestamp, err := strconv.ParseInt(string(last[bytes.LastIndexByte(last, ' ')+1:]), 10, 64)
		if err != nil {
			return resp.StatusCode, fmt.Errorf("invalid replay timestamp: %w", err)
		}
		for old := c.latestDataTime.Load(); timestamp > old; old = c.latestDataTime.Load() {
			if c.latestDataTime.CompareAndSwap(old, timestamp) {
				break
			}
		}
	}
	return resp.StatusCode, nil
}

type queryClient struct {
	latestDataTime *atomic.Int64
	window         time.Duration
	client         *http.Client
	base           string
	dbName         string
}

func newQueryClient(cfg config) *queryClient {
	return &queryClient{
		client: &http.Client{Transport: &http.Transport{MaxIdleConnsPerHost: 1024}},
		base:   cfg.url,
		dbName: cfg.dbName,
	}
}

func (c *queryClient) do(q query.HTTP) (int, error) {
	fullURL := c.base + string(q.Path) + "&db=" + url.QueryEscape(c.dbName)
	req, err := http.NewRequest(string(q.Method), fullURL, nil)
	if err != nil {
		return 0, err
	}
	req.Header.Set("Content-Type", "application/x-www-form-urlencoded")
	resp, err := c.client.Do(req)
	if err != nil {
		return 0, err
	}
	defer resp.Body.Close()
	body, _ := ioutil.ReadAll(resp.Body)
	if resp.StatusCode != http.StatusOK {
		return resp.StatusCode, fmt.Errorf("query failed: status=%d body=%s", resp.StatusCode, string(body))
	}
	var result struct {
		Code  *uint32 `json:"code"`
		Error string  `json:"error"`
	}
	if err := json.Unmarshal(body, &result); err != nil {
		return resp.StatusCode, fmt.Errorf("query returned invalid JSON: %w", err)
	}
	if result.Code != nil && *result.Code != 0 {
		return resp.StatusCode, fmt.Errorf("query failed: code=%d error=%s", *result.Code, result.Error)
	}
	if result.Error != "" {
		return resp.StatusCode, fmt.Errorf("query failed: %s", result.Error)
	}

	return resp.StatusCode, nil
}

func mixedWorker(writeClient *writeClient, queryClient *queryClient, jobs <-chan benchmarkJob, rec *recorder, wg *sync.WaitGroup) {
	defer wg.Done()
	for job := range jobs {
		switch job.kind {
		case jobKindWrite:
			start := time.Now()
			status, err := writeClient.write(job.batch)
			end := time.Now()
			errMsg := ""
			if err != nil {
				errMsg = err.Error()
			}
			rec.recordWrite(writeResult{
				requestID:   job.id,
				phase:       job.phase,
				scheduledAt: job.scheduledAt,
				startAt:     start,
				endAt:       end,
				latencyMS:   float64(end.Sub(start).Nanoseconds()) / 1e6,
				statusCode:  status,
				err:         errMsg,
				rows:        job.batch.rows,
				metrics:     job.batch.metrics,
				bytes:       job.batch.bytes,
			})
		case jobKindRead:
			if queryClient.window > 0 {
				job.item.q = recentQuery(job.item.q, time.Unix(0, queryClient.latestDataTime.Load()), queryClient.window)
			}
			start := time.Now()
			status, err := queryClient.do(job.item.q)
			end := time.Now()
			errMsg := ""
			if err != nil {
				errMsg = err.Error()
			}
			rec.recordQuery(queryResult{
				requestID:   job.id,
				queryType:   job.item.queryType,
				queryFile:   job.item.file,
				queryIndex:  job.item.index,
				reuseCount:  job.reuseCount,
				scheduledAt: job.scheduledAt,
				startAt:     start,
				endAt:       end,
				latencyMS:   float64(end.Sub(start).Nanoseconds()) / 1e6,
				statusCode:  status,
				err:         errMsg,
				rawQuery:    string(job.item.q.RawQuery),
			})
		}
	}
}

func main() {
	cfg := parseFlags()
	if err := validateConfig(cfg); err != nil {
		fatalf("%v", err)
	}

	runID := cfg.runID
	if runID == "" {
		runID = cfg.tag + "-online-v2-" + strings.TrimSuffix(filepath.Base(cfg.dataFile), filepath.Ext(cfg.dataFile)) + "-" + time.Now().UTC().Format("20060102T150405Z")
	}
	if err := os.MkdirAll(cfg.resultsDir, 0755); err != nil {
		fatalf("create results dir: %v", err)
	}
	writeFile := filepath.Join(cfg.resultsDir, runID+"-write.csv")
	writeDetailFile := filepath.Join(cfg.resultsDir, runID+"-write-detail.csv")
	queryFile := filepath.Join(cfg.resultsDir, runID+"-query.csv")
	summaryFile := filepath.Join(cfg.resultsDir, runID+"-summary.json")
	logFile := filepath.Join(cfg.resultsDir, runID+".log")
	resourceFile := filepath.Join(cfg.resultsDir, runID+"-resource.csv")

	rec, closeRecorder, err := newRecorder(writeFile, writeDetailFile, queryFile, logFile, cfg.reporting, cfg.strictFormalWindow)
	if err != nil {
		fatalf("create result files: %v", err)
	}
	defer func() {
		if err := closeRecorder(); err != nil {
			fmt.Fprintf(os.Stderr, "close result files: %v\n", err)
		}
	}()

	catalog, err := loadQueries(cfg.queryDir, cfg.dataFile)
	if err != nil {
		fatalf("load queries: %v", err)
	}

	batches, dataFile, err := newBatchReader(cfg.dataFile)
	if err != nil {
		fatalf("open data file: %v", err)
	}
	defer dataFile.Close()
	defer batches.close()

	if cfg.doCreateDB {
		if err := recreateDB(cfg); err != nil {
			fatalf("recreate database: %v", err)
		}
	}
	if cfg.precreateIoTTables {
		if err := greptime.CreateIoTTables(cfg.url, cfg.dbName, cfg.username, cfg.password); err != nil {
			fatalf("create IoT tables: %v", err)
		}
	}

	startTime := time.Now()
	outcome := runBenchmark(cfg, batches, catalog, rec)
	endTime := time.Now()

	writeSummary(cfg, runID, summaryFile, writeFile, writeDetailFile, queryFile, logFile, resourceFile, catalog, rec, startTime, endTime, outcome)
	fmt.Printf("Benchmark finished.\n  summary: %s\n  write_csv: %s\n  query_csv: %s\n  log: %s\n", summaryFile, writeFile, queryFile, logFile)
}

func runBenchmark(cfg config, batches *batchReader, catalog *queryCatalog, rec *recorder) benchmarkOutcome {
	writeClient := newWriteClient(cfg)
	queryClient := newQueryClient(cfg)
	queryClient.window = cfg.queryWindow
	queryClient.latestDataTime = &writeClient.latestDataTime

	var writeID uint64
	var readID uint64
	jobs, workersWG := startWorkers(writeClient, queryClient, cfg.workers, rec)
	warmupDeadline := time.Now().Add(cfg.warmup)
	dataExhausted := false
	for time.Now().Before(warmupDeadline) {
		batch, err := batches.next(cfg.batchSize)
		if err != nil {
			if errors.Is(err, io.EOF) || errors.Is(err, io.ErrUnexpectedEOF) {
				dataExhausted = true
				break
			}
			fatalf("read warmup batch: %v", err)
		}
		id := atomic.AddUint64(&writeID, 1)
		jobs <- benchmarkJob{kind: jobKindWrite, id: id, phase: "warmup", scheduledAt: time.Now(), batch: batch}
	}

	if dataExhausted {
		close(jobs)
		workersWG.Wait()
		return benchmarkOutcome{endReason: "data_exhausted_during_warmup", dataExhausted: true, drainEnd: time.Now()}
	}

	var scheduledReads, scheduledWrites uint64
	var requestSlot uint64
	formalStart := time.Now()
	formalDeadline := formalStart.Add(cfg.duration)
	rec.setFormalWindow(formalStart, formalDeadline)
	endReason := "duration_reached"

	for shouldContinueFormalBenchmark(time.Now(), formalDeadline, cfg.ingestAll) {
		if shouldScheduleReadSlot(requestSlot, cfg.ratioReads, cfg.ratioWrites) {
			item, reuse := catalog.nextQueryWithReuse()
			jobs <- benchmarkJob{
				kind:        jobKindRead,
				id:          atomic.AddUint64(&readID, 1),
				phase:       "formal",
				scheduledAt: time.Now(),
				item:        item,
				reuseCount:  reuse,
			}
			scheduledReads++
		} else {
			batch, err := batches.next(cfg.batchSize)
			if err != nil {
				if errors.Is(err, io.EOF) || errors.Is(err, io.ErrUnexpectedEOF) {
					dataExhausted = true
					endReason = "data_exhausted"
					formalDeadline = time.Now()
					rec.setFormalWindow(formalStart, formalDeadline)
					break
				}
				fatalf("read formal batch: %v", err)
			}
			if !cfg.ingestAll && !time.Now().Before(formalDeadline) {
				break
			}
			jobs <- benchmarkJob{kind: jobKindWrite, id: atomic.AddUint64(&writeID, 1), phase: "formal", scheduledAt: time.Now(), batch: batch}
			scheduledWrites++
		}
		requestSlot++
	}

	close(jobs)
	workersWG.Wait()

	return benchmarkOutcome{
		endReason:       endReason,
		dataExhausted:   dataExhausted,
		scheduledReads:  scheduledReads,
		scheduledWrites: scheduledWrites,
		formalStart:     formalStart,
		formalEnd:       formalDeadline,
		drainEnd:        time.Now(),
	}
}

func startWorkers(writeClient *writeClient, queryClient *queryClient, workers int, rec *recorder) (chan benchmarkJob, *sync.WaitGroup) {
	jobs := make(chan benchmarkJob, workers)
	var wg sync.WaitGroup
	for i := 0; i < workers; i++ {
		wg.Add(1)
		go mixedWorker(writeClient, queryClient, jobs, rec, &wg)
	}
	return jobs, &wg
}

func shouldScheduleReadSlot(slot, ratioReads, ratioWrites uint64) bool {
	total := ratioReads + ratioWrites
	if ratioReads == 0 || total == 0 {
		return false
	}
	return slot%total >= ratioWrites
}

func recreateDB(cfg config) error {
	client := &http.Client{}
	if status, body, err := executeSQL(client, cfg, "drop database "+cfg.dbName); err != nil {
		return err
	} else if status != http.StatusOK && !strings.Contains(body, "Failed to find schema") {
		return fmt.Errorf("drop database %s failed: status=%d body=%s", cfg.dbName, status, body)
	}

	if status, body, err := executeSQL(client, cfg, "create database "+cfg.dbName); err != nil {
		return err
	} else if status != http.StatusOK {
		return fmt.Errorf("create database %s failed: status=%d body=%s", cfg.dbName, status, body)
	}
	time.Sleep(time.Second)
	return nil
}

func executeSQL(client *http.Client, cfg config, sql string) (int, string, error) {
	u := cfg.url + "/v1/sql?sql=" + url.QueryEscape(sql)
	req, err := http.NewRequest("GET", u, nil)
	if err != nil {
		return 0, "", err
	}
	if cfg.username != "" || cfg.password != "" {
		encoded := base64.StdEncoding.EncodeToString([]byte(cfg.username + ":" + cfg.password))
		req.Header.Set("Authorization", "Basic "+encoded)
	}
	resp, err := client.Do(req)
	if err != nil {
		return 0, "", err
	}
	defer resp.Body.Close()
	body, _ := ioutil.ReadAll(resp.Body)
	return resp.StatusCode, string(body), nil
}

func writeSummary(cfg config, runID, summaryFile, writeFile, writeDetailFile, queryFile, logFile, resourceFile string, catalog *queryCatalog, rec *recorder, startTime, endTime time.Time, outcome benchmarkOutcome) {
	warmupWrites, warmupRows, warmupMetrics, formalWrites, formalRows, formalMetrics, formalReads, writeErrors, readErrors, formalReadLats, queryTypes := rec.snapshot(catalog)
	var queryFiles []string
	for _, set := range catalog.sets {
		queryFiles = append(queryFiles, set.file)
	}

	actualRatio := 0.0
	if formalWrites > 0 {
		actualRatio = float64(formalReads) / float64(formalWrites)
	}
	s := summary{
		RunID:                  runID,
		Tag:                    cfg.tag,
		DataFile:               cfg.dataFile,
		QueryDir:               cfg.queryDir,
		QueryFiles:             queryFiles,
		URL:                    cfg.url,
		DBName:                 cfg.dbName,
		BatchSize:              cfg.batchSize,
		Workers:                cfg.workers,
		ReportingSeconds:       cfg.reporting.Seconds(),
		WarmupSeconds:          cfg.warmup.Seconds(),
		DurationSeconds:        cfg.duration.Seconds(),
		IngestAll:              cfg.ingestAll,
		ReadWriteRatioTarget:   fmt.Sprintf("%d:%d", cfg.ratioReads, cfg.ratioWrites),
		ReadWriteRatioActual:   actualRatio,
		StartTime:              startTime.UTC().Format(time.RFC3339Nano),
		EndTime:                endTime.UTC().Format(time.RFC3339Nano),
		EndReason:              outcome.endReason,
		DataExhausted:          outcome.dataExhausted,
		WarmupWriteRequests:    warmupWrites,
		WarmupRows:             warmupRows,
		WarmupMetrics:          warmupMetrics,
		FormalWriteRequests:    formalWrites,
		FormalRows:             formalRows,
		FormalMetrics:          formalMetrics,
		FormalReadRequests:     formalReads,
		ScheduledReadRequests:  outcome.scheduledReads,
		ScheduledWriteRequests: outcome.scheduledWrites,
		FormalStartTime:        optionalFormatTime(outcome.formalStart),
		FormalEndTime:          optionalFormatTime(outcome.formalEnd),
		DrainEndTime:           optionalFormatTime(outcome.drainEnd),
		WriteErrors:            writeErrors,
		ReadErrors:             readErrors,
		FormalReadLatency:      summarize(formalReadLats),
		QueryTypes:             queryTypes,
		Outputs: map[string]string{
			"summary":          summaryFile,
			"write_csv":        writeFile,
			"write_detail_csv": writeDetailFile,
			"query_csv":        queryFile,
			"log":              logFile,
			"resource_csv":     resourceFile,
		},
	}
	data, err := json.MarshalIndent(s, "", "  ")
	if err != nil {
		fatalf("marshal summary: %v", err)
	}
	if err := ioutil.WriteFile(summaryFile, data, 0644); err != nil {
		fatalf("write summary: %v", err)
	}
}

func optionalFormatTime(value time.Time) string {
	if value.IsZero() {
		return ""
	}
	return formatTime(value)
}

func summarize(values []float64) latencySummary {
	if len(values) == 0 {
		return latencySummary{}
	}
	cp := append([]float64(nil), values...)
	sort.Float64s(cp)
	return latencySummary{
		Count: len(cp),
		Min:   cp[0],
		P50:   percentile(cp, 0.50),
		P95:   percentile(cp, 0.95),
		P99:   percentile(cp, 0.99),
		Max:   cp[len(cp)-1],
	}
}

func percentile(sorted []float64, p float64) float64 {
	if len(sorted) == 0 {
		return 0
	}
	idx := int(p*float64(len(sorted)-1) + 0.5)
	if idx < 0 {
		idx = 0
	}
	if idx >= len(sorted) {
		idx = len(sorted) - 1
	}
	return sorted[idx]
}

func parseFlags() config {
	var cfg config
	var ratio string
	flag.StringVar(&cfg.url, "url", "http://localhost:4000", "GreptimeDB HTTP URL")
	flag.StringVar(&cfg.dbName, "db-name", "benchmark", "GreptimeDB database name")
	flag.StringVar(&cfg.dataFile, "file", "", "line protocol data file")
	flag.StringVar(&cfg.queryDir, "query-dir", "bench-data", "directory containing TSBS .dat query files")
	flag.StringVar(&cfg.resultsDir, "results-dir", "bench-data/results", "results directory")
	flag.StringVar(&cfg.tag, "tag", "", "run label; output files are prefixed with this value")
	flag.StringVar(&cfg.runID, "run-id", "", "run id used as output file prefix; default is generated from tag, data file and timestamp")
	flag.StringVar(&cfg.consistency, "consistency", "all", "write consistency")
	flag.StringVar(&cfg.username, "user", "", "username for basic auth")
	flag.StringVar(&cfg.password, "password", "", "password for basic auth")
	flag.IntVar(&cfg.batchSize, "batch-size", 3000, "rows per write request")
	flag.IntVar(&cfg.workers, "workers", 1, "number of concurrent workers consuming the mixed request queue")
	flag.DurationVar(&cfg.warmup, "warmup", 10*time.Minute, "write-only warmup duration")
	flag.DurationVar(&cfg.duration, "duration", 10*time.Minute, "formal benchmark duration")
	flag.DurationVar(&cfg.reporting, "reporting-period", 10*time.Second, "write reporting period; 0 writes one final aggregate row")
	flag.BoolVar(&cfg.ingestAll, "ingest-all", false, "run a 10-minute warmup, then continue mixed reads/writes until the input data file is fully ingested")
	flag.StringVar(&ratio, "read-write-ratio", "1:9", "read request to write request ratio, e.g. 1:9")
	flag.BoolVar(&cfg.gzip, "gzip", false, "gzip write requests")
	flag.BoolVar(&cfg.doCreateDB, "do-create-db", true, "drop and create database before running")
	flag.BoolVar(&cfg.precreateIoTTables, "precreate-iot-tables", true,
		"create IoT readings/diagnostics tables with INVERTED INDEX on name+fleet before running")
	flag.BoolVar(&cfg.strictFormalWindow, "strict-formal-window", false,
		"count only successful requests completed inside the formal interval; keep all completions in detail records")
	flag.DurationVar(&cfg.queryWindow, "query-window", 0, "Query latest data-time window; 0 preserves original TSBS queries")
	flag.StringVar(&cfg.queryWindowStart, "query-window-start", "", "Initial confirmed data time (RFC3339) for windowed queries")
	flag.Parse()

	if cfg.ingestAll {
		cfg.warmup = 10 * time.Minute
	}

	reads, writes, err := parseRatio(ratio)
	if err != nil {
		fatalf("%v", err)
	}
	cfg.ratioReads = reads
	cfg.ratioWrites = writes
	return cfg
}

func validateConfig(cfg config) error {
	if cfg.queryWindow < 0 {
		return fmt.Errorf("query-window must be non-negative")
	}
	if cfg.queryWindow > 0 {
		if _, err := time.Parse(time.RFC3339, cfg.queryWindowStart); err != nil {
			return fmt.Errorf("query-window-start: %w", err)
		}
	}
	if cfg.dataFile == "" {
		return fmt.Errorf("missing --file")
	}
	if cfg.tag == "" {
		return fmt.Errorf("missing --tag")
	}
	if !isSafeTag(cfg.tag) {
		return fmt.Errorf("--tag may only contain letters, digits, '.', '_' and '-'")
	}
	if cfg.runID != "" && !isSafeTag(cfg.runID) {
		return fmt.Errorf("--run-id may only contain letters, digits, '.', '_' and '-'")
	}
	if cfg.batchSize <= 0 {
		return fmt.Errorf("--batch-size must be positive")
	}
	if cfg.workers <= 0 {
		return fmt.Errorf("--workers must be positive")
	}
	if cfg.warmup < 0 {
		return fmt.Errorf("--warmup must be non-negative")
	}
	if cfg.duration <= 0 && !cfg.ingestAll {
		return fmt.Errorf("--duration must be positive")
	}
	if cfg.reporting < 0 {
		return fmt.Errorf("--reporting-period must be non-negative")
	}
	if _, err := os.Stat(cfg.dataFile); err != nil {
		return fmt.Errorf("invalid --file: %w", err)
	}
	info, err := os.Stat(cfg.queryDir)
	if err != nil {
		return fmt.Errorf("invalid --query-dir: %w", err)
	}
	if !info.IsDir() {
		return fmt.Errorf("--query-dir is not a directory: %s", cfg.queryDir)
	}
	return nil
}

func shouldContinueFormalBenchmark(now, deadline time.Time, ingestAll bool) bool {
	if ingestAll {
		return true
	}
	return now.Before(deadline)
}

func isSafeTag(tag string) bool {
	if tag == "" {
		return false
	}
	for _, r := range tag {
		if r >= 'a' && r <= 'z' || r >= 'A' && r <= 'Z' || r >= '0' && r <= '9' || r == '.' || r == '_' || r == '-' {
			continue
		}
		return false
	}
	return true
}

func parseRatio(raw string) (uint64, uint64, error) {
	parts := strings.Split(raw, ":")
	if len(parts) != 2 {
		return 0, 0, fmt.Errorf("--read-write-ratio must be R:W")
	}
	r, err := strconv.ParseUint(parts[0], 10, 64)
	if err != nil || r == 0 {
		return 0, 0, fmt.Errorf("invalid read side of --read-write-ratio: %s", parts[0])
	}
	w, err := strconv.ParseUint(parts[1], 10, 64)
	if err != nil || w == 0 {
		return 0, 0, fmt.Errorf("invalid write side of --read-write-ratio: %s", parts[1])
	}
	return r, w, nil
}

func formatTime(t time.Time) string {
	return t.UTC().Format(time.RFC3339Nano)
}

func formatFloat(v float64) string {
	return strconv.FormatFloat(v, 'f', 3, 64)
}

func fatalf(format string, args ...interface{}) {
	fmt.Fprintf(os.Stderr, "error: "+format+"\n", args...)
	os.Exit(1)
}
