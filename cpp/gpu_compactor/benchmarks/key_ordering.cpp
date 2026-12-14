#include "merge_and_dedup.hpp"

#include <arrow/api.h>
#include <arrow/c/bridge.h>
#include <cudf/concatenate.hpp>
#include <cudf/copying.hpp>
#include <cudf/dictionary/dictionary_column_view.hpp>
#include <cudf/dictionary/encode.hpp>
#include <cudf/hashing.hpp>
#include <cudf/interop.hpp>
#include <cudf/io/parquet.hpp>
#include <cudf/merge.hpp>
#include <cudf/sorting.hpp>
#include <cudf/stream_compaction.hpp>
#include <cudf/utilities/default_stream.hpp>
#include <cudf/utilities/error.hpp>
#include <nlohmann/json.hpp>
#include <openssl/evp.h>
#include <rmm/mr/statistics_resource_adaptor.hpp>

#include <algorithm>
#include <chrono>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>

using json = nlohmann::json;
using Clock = std::chrono::steady_clock;

namespace {

struct ResourceGuard {
  rmm::mr::device_memory_resource *previous;
  ~ResourceGuard() { rmm::mr::set_current_device_resource(previous); }
};

std::shared_ptr<arrow::RecordBatch> host_batch(cudf::table_view table);

// Own binary PK storage as a STRING without changing its bytes, as the native
// cuDF baseline does at its binary/string boundary. No UTF-8 decoding is
// applied.
std::unique_ptr<cudf::column> string_pk(cudf::column_view pk) {
  if (pk.type().id() == cudf::type_id::DICTIONARY32) {
    auto decoded = cudf::dictionary::decode(cudf::dictionary_column_view(pk));
    return string_pk(decoded->view());
  }
  auto batch = host_batch(cudf::table_view{{pk}});
  auto array = batch->column(0);
  if (array->type_id() == arrow::Type::BINARY) {
    auto data = array->data()->Copy();
    data->type = arrow::utf8();
    array = arrow::MakeArray(data);
  } else if (array->type_id() == arrow::Type::LIST) {
    auto list = std::static_pointer_cast<arrow::ListArray>(array);
    auto data = arrow::ArrayData::Make(arrow::utf8(), list->length(),
                                       {list->data()->buffers[0],
                                        list->data()->buffers[1],
                                        list->values()->data()->buffers[1]},
                                       list->null_count(), list->offset());
    array = arrow::MakeArray(data);
  }
  if (array->type_id() != arrow::Type::STRING)
    throw std::runtime_error("unsupported PK representation");
  ArrowArray c_array{};
  ArrowSchema c_schema{};
  auto status = arrow::ExportArray(*array, &c_array, &c_schema);
  if (!status.ok())
    throw std::runtime_error(status.ToString());
  auto result = cudf::from_arrow_column(&c_schema, &c_array);
  c_array.release(&c_array);
  c_schema.release(&c_schema);
  return result;
}

std::shared_ptr<arrow::RecordBatch> host_batch(cudf::table_view table) {
  auto schema = cudf::to_arrow_schema(
      table, std::vector<cudf::column_metadata>(table.num_columns()));
  auto array = cudf::to_arrow_host(table);
  return arrow::ImportRecordBatch(&array->array, schema.get()).ValueOrDie();
}

json fingerprint(cudf::table_view table, std::string const &reference,
                 std::string const &write_reference) {
  // The ordered hash covers every column of every row. Exact chunk comparison
  // additionally checks the complete Arrow values against the reference method.
  auto digest = std::unique_ptr<EVP_MD_CTX, decltype(&EVP_MD_CTX_free)>(
      EVP_MD_CTX_new(), EVP_MD_CTX_free);
  EVP_DigestInit_ex(digest.get(), EVP_sha256(), nullptr);
  auto hashes = cudf::hashing::xxhash_64(table);
  std::vector<uint64_t> host_hashes(table.num_rows());
  CUDF_CUDA_TRY(cudaMemcpy(host_hashes.data(), hashes->view().data<uint64_t>(),
                           host_hashes.size() * sizeof(uint64_t),
                           cudaMemcpyDeviceToHost));
  EVP_DigestUpdate(digest.get(), host_hashes.data(),
                   host_hashes.size() * sizeof(uint64_t));
  unsigned char bytes[EVP_MAX_MD_SIZE];
  unsigned length = 0;
  EVP_DigestFinal_ex(digest.get(), bytes, &length);
  std::ostringstream hex;
  for (unsigned i = 0; i < length; ++i)
    hex << std::hex << std::setw(2) << std::setfill('0') << unsigned(bytes[i]);

  std::unique_ptr<cudf::table> expected;
  if (!reference.empty()) {
    expected = cudf::io::read_parquet(cudf::io::parquet_reader_options::builder(
                                          cudf::io::source_info{reference}))
                   .tbl;
    if (expected->num_rows() != table.num_rows())
      throw std::runtime_error("reference row count mismatch");
    for (cudf::size_type start = 0; start < table.num_rows(); start += 250000) {
      auto end = std::min(start + 250000, table.num_rows());
      auto actual_chunk = cudf::table(cudf::slice(table, {start, end}).front());
      auto expected_chunk =
          cudf::table(cudf::slice(expected->view(), {start, end}).front());
      auto actual = host_batch(actual_chunk.view());
      auto other = host_batch(expected_chunk.view());
      if (!actual->Equals(*other))
        throw std::runtime_error("row-wise content mismatch");
    }
  }
  if (!write_reference.empty()) {
    auto options = cudf::io::parquet_writer_options::builder(
                       cudf::io::sink_info{write_reference}, table)
                       .build();
    cudf::io::write_parquet(options);
  }
  return {{"output_rows", table.num_rows()},
          {"content_sha256", hex.str()},
          {"hash_definition",
           "SHA256 of ordered cuDF xxhash64 row hashes over all columns"},
          {"row_wise_equal", reference.empty() ? json(nullptr) : json(true)}};
}

double median(std::vector<double> values) {
  std::sort(values.begin(), values.end());
  auto const middle = values.size() / 2;
  return values.size() % 2 ? values[middle]
                           : (values[middle - 1] + values[middle]) / 2;
}

} // namespace

int main(int argc, char **argv) {
  json record;
  std::string output;
  try {
    // Optional leading flags select in-process warmups and timed repetitions.
    int warmups = 0, repetitions = 1;
    while (argc > 1 && std::string(argv[1]).rfind("--", 0) == 0) {
      if (argc < 3)
        throw std::runtime_error(std::string("missing value for ") + argv[1]);
      std::string flag = argv[1];
      std::size_t consumed = 0;
      int value = std::stoi(argv[2], &consumed);
      if (consumed != std::string(argv[2]).size())
        throw std::runtime_error("invalid integer for " + flag);
      if (flag == "--warmups" && value >= 0)
        warmups = value;
      else if (flag == "--repetitions" && value >= 1)
        repetitions = value;
      else
        throw std::runtime_error("invalid option: " + flag);
      argc -= 2;
      argv += 2;
    }
    if (argc < 7)
      throw std::runtime_error(
          "usage: benchmark [--warmups N] [--repetitions N] METHOD JSON "
          "REFERENCE WRITE_REFERENCE SST...");
    std::string method = argv[1];
    output = argv[2];
    std::string reference = argv[3], write_reference = argv[4];
    if (reference == "-")
      reference.clear();
    if (write_reference == "-")
      write_reference.clear();
    record = {{"method", method},
              {"status", "loading"},
              {"repetitions", repetitions},
              {"warmups", warmups}};
    std::ofstream(output) << record.dump(2) << '\n';
    auto upstream = rmm::mr::get_current_device_resource();
    rmm::mr::statistics_resource_adaptor<rmm::mr::device_memory_resource> stats(
        upstream);
    ResourceGuard guard{upstream};
    rmm::mr::set_current_device_resource(&stats);
    std::vector<std::unique_ptr<cudf::table>> tables;
    std::vector<cudf::table_view> inputs;
    std::vector<std::string> names;
    int64_t rows = 0;
    for (int i = 5; i < argc; ++i) {
      auto read = cudf::io::read_parquet(
          cudf::io::parquet_reader_options::builder(
              cudf::io::source_info{std::string(argv[i])})
              .use_arrow_schema(true));
      if (names.empty())
        for (auto const &col : read.metadata.schema_info)
          names.push_back(col.name);
      auto columns = read.tbl->release();
      auto pk = std::find(names.begin(), names.end(), "__primary_key") -
                names.begin();
      columns.at(pk) = string_pk(columns.at(pk)->view());
      tables.push_back(std::make_unique<cudf::table>(std::move(columns)));
      inputs.push_back(tables.back()->view());
      rows += inputs.back().num_rows();
    }
    auto column = [&](std::string const &name) {
      auto it = std::find(names.begin(), names.end(), name);
      if (it == names.end())
        throw std::runtime_error("missing column: " + name);
      return static_cast<cudf::size_type>(it - names.begin());
    };
    auto pk = column("__primary_key"), ts = column("greptime_timestamp");
    auto seq = column("__sequence"), op = column("__op_type");
    std::vector<cudf::size_type> keys{pk, ts, seq, op};
    std::vector<cudf::order> order{
        cudf::order::ASCENDING, cudf::order::ASCENDING, cudf::order::DESCENDING,
        cudf::order::DESCENDING};
    std::vector<cudf::null_order> nulls(4, cudf::null_order::AFTER);
    for (auto const &input : inputs)
      if (!cudf::is_sorted(input.select(keys), order, nulls))
        throw std::runtime_error("input is not sorted");
    auto stream = cudf::get_default_stream();
    stream.synchronize();
    record.update({{"status", "computing"},
                   {"input_rows", rows},
                   {"fan_in", inputs.size()}});
    std::ofstream(output) << record.dump(2) << '\n';
    auto input_bytes = stats.get_bytes_counter().value;
    record["input_resident_bytes"] = input_bytes;
    std::unique_ptr<cudf::table> result;
    try {
      // Every run starts from the same resident inputs; only the last output is
      // kept for validation, and earlier outputs are freed before the next run.
      std::vector<double> times;
      std::vector<json> stages;
      int64_t extra_peak = 0;
      for (int run = 0; run < warmups + repetitions; ++run) {
        result.reset();
        stream.synchronize();
        stats.push_counters();
        gpu_compactor::merge_and_dedup_profile profile;
        auto begin = Clock::now();
        if (method == "parco-plus") {
          auto merged = gpu_compactor::merge_and_dedup_compaction_tables(
              inputs, pk, ts, seq, op, gpu_compactor::merge_backend::custom,
              &profile);
          if (profile.execution_path != 2)
            throw std::runtime_error("packed merge path was not selected");
          result = std::move(merged.table);
        } else {
          std::unique_ptr<cudf::table> ordered;
          if (method == "cudf-sort") {
            auto combined = cudf::concatenate(inputs);
            ordered = cudf::sort_by_key(
                combined->view(), combined->view().select(keys), order, nulls);
          } else if (method == "cudf-merge") {
            ordered = cudf::merge(inputs, keys, order, nulls);
          } else
            throw std::runtime_error("unknown method");
          result = cudf::unique(ordered->view(), {pk, ts},
                                cudf::duplicate_keep_option::KEEP_FIRST,
                                cudf::null_equality::EQUAL);
        }
        stream.synchronize();
        auto elapsed =
            std::chrono::duration<double, std::milli>(Clock::now() - begin)
                .count();
        auto peak = stats.get_bytes_counter().peak;
        stats.pop_counters();
        if (run < warmups)
          continue;
        times.push_back(elapsed);
        extra_peak = std::max(extra_peak, peak);
        if (method == "parco-plus")
          stages.push_back(
              {{"dictionary", profile.synchronized_dict_ms},
               {"merge", profile.synchronized_merge_ms},
               {"dedup", profile.synchronized_dedup_ms},
               {"materialize", profile.synchronized_materialize_ms}});
      }
      record["compute_ms"] = median(times);
      record["compute_ms_runs"] = times;
      record["compute_extra_peak_bytes"] = extra_peak;
      record["compute_peak_bytes"] = input_bytes + extra_peak;
      if (method == "parco-plus") {
        json medians;
        for (auto const &name :
             {"dictionary", "merge", "dedup", "materialize"}) {
          std::vector<double> values;
          for (auto const &run : stages)
            values.push_back(run[name].get<double>());
          medians[name] = median(values);
        }
        record["stages_ms"] = medians;
        record["stages_ms_runs"] = stages;
      }
      // Computation outputs must be freed before the adaptor leaves scope.
      rmm::mr::set_current_device_resource(upstream);
      tables.clear();
      inputs.clear();
      record["status"] = "validating";
      std::ofstream(output) << record.dump(2) << '\n';
      record.update(fingerprint(result->view(), reference, write_reference));
      record["status"] = "ok";
      result.reset();
    } catch (...) {
      result.reset();
      rmm::mr::set_current_device_resource(upstream);
      throw;
    }
    std::ofstream(output) << record.dump(2) << '\n';
    return 0;
  } catch (std::exception const &error) {
    record["failed_stage"] = record.value("status", "startup");
    record["status"] =
        dynamic_cast<rmm::bad_alloc const *>(&error) ? "oom" : "error";
    record["error"] = error.what();
    if (!output.empty())
      std::ofstream(output) << record.dump(2) << '\n';
    std::cerr << error.what() << '\n';
    return 1;
  }
}
