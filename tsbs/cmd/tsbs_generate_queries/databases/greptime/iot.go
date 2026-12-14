package greptime

import (
	"fmt"
	"strings"
	"time"

	"github.com/timescale/tsbs/cmd/tsbs_generate_queries/databases"
	"github.com/timescale/tsbs/cmd/tsbs_generate_queries/uses/iot"
	"github.com/timescale/tsbs/pkg/query"
)

// IoT produces GreptimeDB-specific queries for all the iot query types.
type IoT struct {
	*iot.Core
	*BaseGenerator
}

// NewIoT makes an IoT object ready to generate Queries.
func NewIoT(start, end time.Time, scale int, g *BaseGenerator) *IoT {
	c, err := iot.NewCore(start, end, scale)
	databases.PanicIfErr(err)
	return &IoT{
		Core:          c,
		BaseGenerator: g,
	}
}

func (i *IoT) getTrucksWhereWithNames(names []string) string {
	nameClauses := []string{}
	for _, s := range names {
		nameClauses = append(nameClauses, fmt.Sprintf("\"name\" = '%s'", s))
	}

	combinedHostnameClause := strings.Join(nameClauses, " or ")
	return "(" + combinedHostnameClause + ")"
}

func (i *IoT) getTruckWhereString(nTrucks int) string {
	names, err := i.GetRandomTrucks(nTrucks)
	if err != nil {
		panic(err.Error())
	}
	return i.getTrucksWhereWithNames(names)
}

// LastLocByTruck finds the truck location for nTrucks.
func (i *IoT) LastLocByTruck(qi query.Query, nTrucks int) {
	sql := fmt.Sprintf(`SELECT "name", "driver",
		last_value("latitude" ORDER BY "greptime_timestamp") AS "latitude",
		last_value("longitude" ORDER BY "greptime_timestamp") AS "longitude"
		FROM "readings"
		WHERE %s
		GROUP BY "name", "driver"
		LIMIT %d`,
		i.getTruckWhereString(nTrucks),
		nTrucks)

	humanLabel := "GreptimeDB last location by specific truck"
	humanDesc := fmt.Sprintf("%s: random %4d trucks", humanLabel, nTrucks)

	i.fillInQuery(qi, humanLabel, humanDesc, sql)
}

// LastLocPerTruck finds all the truck locations along with truck and driver names.
func (i *IoT) LastLocPerTruck(qi query.Query) {
	sql := fmt.Sprintf(`SELECT "name", "driver",
		last_value("latitude" ORDER BY "greptime_timestamp") AS "latitude",
		last_value("longitude" ORDER BY "greptime_timestamp") AS "longitude"
		FROM "readings"
		WHERE "fleet"='%s'
		GROUP BY "name","driver"`,
		i.GetRandomFleet())

	humanLabel := "GreptimeDB last location per truck"
	humanDesc := humanLabel

	i.fillInQuery(qi, humanLabel, humanDesc, sql)
}

// TrucksWithLowFuel finds all trucks with low fuel (less than 10%).
func (i *IoT) TrucksWithLowFuel(qi query.Query) {
	sql := fmt.Sprintf(`SELECT "name",
		last_value("driver" ORDER BY "greptime_timestamp") AS "driver",
		last_value("fuel_state" ORDER BY "greptime_timestamp") AS "fuel_state"
		FROM "diagnostics"
		WHERE "fuel_state" <= 0.1 AND "fleet" = '%s'
		GROUP BY "name"`,
		i.GetRandomFleet())

	humanLabel := "GreptimeDB trucks with low fuel"
	humanDesc := fmt.Sprintf("%s: under 10 percent", humanLabel)

	i.fillInQuery(qi, humanLabel, humanDesc, sql)
}

// TrucksWithHighLoad finds all trucks that have load over 90%.
func (i *IoT) TrucksWithHighLoad(qi query.Query) {
	sql := fmt.Sprintf(`SELECT "name",
		last_value("driver" ORDER BY "greptime_timestamp") AS "driver",
		last_value("current_load" ORDER BY "greptime_timestamp") AS "current_load",
		last_value("load_capacity" ORDER BY "greptime_timestamp") AS "load_capacity"
		FROM "diagnostics"
		WHERE "fleet" = '%s' AND "current_load" >= 0.9 * "load_capacity"
		GROUP BY "name"`,
		i.GetRandomFleet())

	humanLabel := "GreptimeDB trucks with high load"
	humanDesc := fmt.Sprintf("%s: over 90 percent", humanLabel)

	i.fillInQuery(qi, humanLabel, humanDesc, sql)
}

// StationaryTrucks finds all trucks that have low average velocity in a time window.
func (i *IoT) StationaryTrucks(qi query.Query) {
	interval := i.Interval.MustRandWindow(iot.StationaryDuration)
	sql := fmt.Sprintf(`SELECT "name", "driver"
		FROM "readings"
		WHERE "greptime_timestamp" > '%s' AND "greptime_timestamp" <= '%s' AND "fleet" = '%s'
		GROUP BY "name","driver"
		HAVING avg("velocity") < 1`,
		interval.Start().Format(time.RFC3339),
		interval.End().Format(time.RFC3339),
		i.GetRandomFleet())

	humanLabel := "GreptimeDB stationary trucks"
	humanDesc := fmt.Sprintf("%s: with low avg velocity in last 10 minutes", humanLabel)

	i.fillInQuery(qi, humanLabel, humanDesc, sql)
}

// TrucksWithLongDrivingSessions finds all trucks that have not stopped at least 20 mins in the last 4 hours.
func (i *IoT) TrucksWithLongDrivingSessions(qi query.Query) {
	interval := i.Interval.MustRandWindow(iot.LongDrivingSessionDuration)
	sql := fmt.Sprintf(`SELECT "name", "driver"
		FROM "readings"
		WHERE "fleet" = '%s' AND "greptime_timestamp" > '%s' AND "greptime_timestamp" <= '%s'
		GROUP BY "name","driver"
		HAVING avg("velocity") > 1`,
		i.GetRandomFleet(),
		interval.Start().Format(time.RFC3339),
		interval.End().Format(time.RFC3339))

	humanLabel := "GreptimeDB trucks with longer driving sessions"
	humanDesc := fmt.Sprintf("%s: stopped less than 20 mins in 4 hour period", humanLabel)

	i.fillInQuery(qi, humanLabel, humanDesc, sql)
}

// TrucksWithLongDailySessions finds all trucks that have driven more than 10 hours in the last 24 hours.
func (i *IoT) TrucksWithLongDailySessions(qi query.Query) {
	interval := i.Interval.MustRandWindow(iot.DailyDrivingDuration)
	sql := fmt.Sprintf(`SELECT "name", "driver"
		FROM "readings"
		WHERE "fleet" = '%s' AND "greptime_timestamp" > '%s' AND "greptime_timestamp" <= '%s'
		GROUP BY "name","driver"
		HAVING avg("velocity") > 1`,
		i.GetRandomFleet(),
		interval.Start().Format(time.RFC3339),
		interval.End().Format(time.RFC3339))

	humanLabel := "GreptimeDB trucks with longer daily sessions"
	humanDesc := fmt.Sprintf("%s: drove more than 10 hours in the last 24 hours", humanLabel)

	i.fillInQuery(qi, humanLabel, humanDesc, sql)
}

// AvgVsProjectedFuelConsumption calculates average and projected fuel consumption per fleet.
func (i *IoT) AvgVsProjectedFuelConsumption(qi query.Query) {
	sql := `SELECT "fleet",
		avg("fuel_consumption") AS "mean_fuel_consumption",
		avg("nominal_fuel_consumption") AS "nominal_fuel_consumption"
		FROM "readings"
		WHERE "velocity" > 1
		GROUP BY "fleet"`

	humanLabel := "GreptimeDB average vs projected fuel consumption per fleet"
	humanDesc := humanLabel

	i.fillInQuery(qi, humanLabel, humanDesc, sql)
}

// AvgDailyDrivingDuration finds the average driving duration per driver.
func (i *IoT) AvgDailyDrivingDuration(qi query.Query) {
	start := i.Interval.Start().Format(time.RFC3339)
	end := i.Interval.End().Format(time.RFC3339)
	sql := fmt.Sprintf(`SELECT date_trunc('day', "greptime_timestamp") AS "day",
		"fleet", "name", "driver", count(*) / 6.0 AS "hours_driven"
		FROM "readings"
		WHERE "greptime_timestamp" > '%s' AND "greptime_timestamp" < '%s' AND "velocity" > 1
		GROUP BY date_trunc('day', "greptime_timestamp"), "fleet", "name", "driver"`,
		start,
		end)

	humanLabel := "GreptimeDB average driver driving duration per day"
	humanDesc := humanLabel

	i.fillInQuery(qi, humanLabel, humanDesc, sql)
}

// AvgDailyDrivingSession finds the average driving session without stopping per driver per day.
func (i *IoT) AvgDailyDrivingSession(qi query.Query) {
	start := i.Interval.Start().Format(time.RFC3339)
	end := i.Interval.End().Format(time.RFC3339)
	sql := fmt.Sprintf(`SELECT date_trunc('day', "greptime_timestamp") AS "day",
		"name", avg("velocity") AS "avg_velocity"
		FROM "readings"
		WHERE "name" != '' AND "greptime_timestamp" > '%s' AND "greptime_timestamp" < '%s'
		GROUP BY date_trunc('day', "greptime_timestamp"), "name"`,
		start,
		end)

	humanLabel := "GreptimeDB average driver driving session without stopping per day"
	humanDesc := humanLabel

	i.fillInQuery(qi, humanLabel, humanDesc, sql)
}

// AvgLoad finds the average load per truck model per fleet.
func (i *IoT) AvgLoad(qi query.Query) {
	sql := `SELECT "fleet", "model",
		avg("current_load" / "load_capacity") AS "mean_load_percentage"
		FROM "diagnostics"
		GROUP BY "fleet", "model"`

	humanLabel := "GreptimeDB average load per truck model per fleet"
	humanDesc := humanLabel

	i.fillInQuery(qi, humanLabel, humanDesc, sql)
}

// DailyTruckActivity returns the number of hours trucks has been active (not out-of-commission) per day per fleet per model.
func (i *IoT) DailyTruckActivity(qi query.Query) {
	start := i.Interval.Start().Format(time.RFC3339)
	end := i.Interval.End().Format(time.RFC3339)
	sql := fmt.Sprintf(`SELECT date_trunc('day', "greptime_timestamp") AS "day",
		"model", "fleet", count(*) / 144.0 AS "active_hours"
		FROM "diagnostics"
		WHERE "greptime_timestamp" >= '%s' AND "greptime_timestamp" < '%s' AND "status" < 1
		GROUP BY date_trunc('day', "greptime_timestamp"), "model", "fleet"`,
		start,
		end)

	humanLabel := "GreptimeDB daily truck activity per fleet per model"
	humanDesc := humanLabel

	i.fillInQuery(qi, humanLabel, humanDesc, sql)
}

// TruckBreakdownFrequency calculates the amount of times a truck model broke down in the last period.
func (i *IoT) TruckBreakdownFrequency(qi query.Query) {
	start := i.Interval.Start().Format(time.RFC3339)
	end := i.Interval.End().Format(time.RFC3339)
	sql := fmt.Sprintf(`SELECT "model", count(*) AS "breakdowns"
		FROM "diagnostics"
		WHERE "greptime_timestamp" >= '%s' AND "greptime_timestamp" < '%s' AND "status" = 0
		GROUP BY "model"`,
		start,
		end)

	humanLabel := "GreptimeDB truck breakdown frequency per model"
	humanDesc := humanLabel

	i.fillInQuery(qi, humanLabel, humanDesc, sql)
}
