#include "gpu_compactor_internal.hpp"

#include <arrow/api.h>
#include <arrow/c/abi.h>
#include <arrow/c/bridge.h>
#include <cudf/binaryop.hpp>
#include <cudf/copying.hpp>
#include <cudf/dictionary/dictionary_column_view.hpp>
#include <cudf/dictionary/encode.hpp>
#include <cudf/interop.hpp>
#include <cudf/stream_compaction.hpp>

#include <iostream>
#include <limits>
#include <optional>
#include <stdexcept>

using namespace gpu_compactor;

namespace {

void require(bool condition, char const* message) {
  if (!condition) {
    throw std::runtime_error(message);
  }
}

void check(arrow::Status const& status) {
  if (!status.ok()) {
    throw std::runtime_error(status.ToString());
  }
}

std::string tag(std::string const& value) {
  std::string result = "\1\1";
  result += value;
  result.append(8 - value.size(), '\0');
  result += static_cast<char>(value.size());
  return result;
}

std::string key(std::string const& host) {
  return tag(host) + (host == "b" ? std::string(1, '\0') : tag("east"));
}

struct Row {
  std::string pk;
  int64_t time;
  uint64_t sequence;
  uint8_t op;
  std::optional<int64_t> value;
};

std::unique_ptr<cudf::table> table(std::vector<Row> const& rows) {
  arrow::StringBuilder pk;
  arrow::Int64Builder time, value;
  arrow::UInt64Builder sequence;
  arrow::UInt8Builder op;
  arrow::BooleanBuilder flag;
  arrow::Int16Builder small;
  arrow::FloatBuilder fraction;
  arrow::Decimal128Builder wide(arrow::decimal128(38, 0));
  for (auto const& row : rows) {
    check(pk.Append(row.pk));
    check(time.Append(row.time));
    check(sequence.Append(row.sequence));
    check(op.Append(row.op));
    if (row.value) {
      check(value.Append(*row.value));
      check(flag.Append(*row.value > 0));
      check(small.Append(static_cast<int16_t>(*row.value)));
      check(fraction.Append(static_cast<float>(*row.value)));
      check(wide.Append(arrow::Decimal128(*row.value)));
    } else {
      check(value.AppendNull());
      check(flag.AppendNull());
      check(small.AppendNull());
      check(fraction.AppendNull());
      check(wide.AppendNull());
    }
  }
  auto batch = arrow::RecordBatch::Make(
      arrow::schema({arrow::field("pk", arrow::utf8()), arrow::field("time", arrow::int64()),
                     arrow::field("sequence", arrow::uint64()), arrow::field("op", arrow::uint8()),
                     arrow::field("value", arrow::int64()), arrow::field("flag", arrow::boolean()),
                     arrow::field("small", arrow::int16()), arrow::field("fraction", arrow::float32()),
                     arrow::field("wide", arrow::decimal128(38, 0))}),
      rows.size(),
      {pk.Finish().ValueOrDie(), time.Finish().ValueOrDie(), sequence.Finish().ValueOrDie(),
       op.Finish().ValueOrDie(), value.Finish().ValueOrDie(), flag.Finish().ValueOrDie(),
       small.Finish().ValueOrDie(), fraction.Finish().ValueOrDie(), wide.Finish().ValueOrDie()});
  ArrowArray array{};
  ArrowSchema schema{};
  check(arrow::ExportRecordBatch(*batch, &array, &schema));
  auto result = cudf::from_arrow(&schema, &array);
  array.release(&array);
  schema.release(&schema);
  return result;
}

std::shared_ptr<arrow::RecordBatch> host(cudf::table_view input) {
  // Compare PK values, not the implementation's signed/unsigned dictionary indices.
  std::unique_ptr<cudf::column> decoded;
  if (input.column(0).type().id() == cudf::type_id::DICTIONARY32) {
    decoded = cudf::dictionary::decode(cudf::dictionary_column_view(input.column(0)));
    std::vector<cudf::column_view> columns(input.begin(), input.end());
    columns[0] = decoded->view();
    input = cudf::table_view(columns);
  }
  std::vector<cudf::column_metadata> names(input.num_columns());
  auto schema = cudf::to_arrow_schema(input, names);
  auto array = cudf::to_arrow_host(input);
  return arrow::ImportRecordBatch(&array->array, schema.get()).ValueOrDie();
}

detail::GpuTagInvertedResultState postings(merge_and_dedup_result& result) {
  // Match production's deletion mask on both the output and retained IDs.
  auto deleted = detail::make_u8_scalar(cudf::data_type{cudf::type_id::UINT8}, 0);
  auto mask = cudf::binary_operation(result.table->view().column(3), *deleted,
                                     cudf::binary_operator::NOT_EQUAL,
                                     cudf::data_type{cudf::type_id::BOOL8});
  result.table = cudf::apply_boolean_mask(result.table->view(), mask->view());
  if (result.output_global_pk_ids) {
    auto filtered = cudf::apply_boolean_mask(
        cudf::table_view{{result.output_global_pk_ids->view()}}, mask->view());
    result.output_global_pk_ids = std::move(filtered->release().front());
  }
  auto keys =
      result.global_pk_keys ? std::make_optional(result.global_pk_keys->view()) : std::nullopt;
  auto ids = result.output_global_pk_ids ? std::make_optional(result.output_global_pk_ids->view())
                                         : std::nullopt;
  uint32_t columns[] = {0, 1};
  uint8_t indexed[] = {1, 1};
  detail::GpuTagInvertedResultState output;
  detail::build_tag_inverted_grouped(
      result.table->view(), 0, keys ? &*keys : nullptr, ids ? &*ids : nullptr, false, 2, columns, indexed,
      2, output, cudf::get_default_stream(), cudf::get_current_device_resource_ref());
  return output;
}

void compare(std::vector<cudf::table_view> const& inputs, bool merge_free,
             merge_backend backend = merge_backend::custom) {
  for (bool index : {false, true}) {
    merge_and_dedup_profile profile;
    auto actual = merge_and_dedup_compaction_tables(inputs, 0, 1, 2, 3, backend,
                                                    &profile, index, merge_free);
    auto reference =
        merge_and_dedup_compaction_tables(inputs, 0, 1, 2, 3, merge_backend::cudf, nullptr, index);
    auto const expected_path = merge_free ? 1 : (backend == merge_backend::packed_sort ? 4 : 2);
    require(profile.execution_path == expected_path, "wrong execution path");
    auto actual_rows = host(actual.table->view());
    auto reference_rows = host(reference.table->view());
    if (!actual_rows->Equals(*reference_rows)) {
      std::cerr << "merge_free=" << merge_free << " index=" << index << '\n'
                << "actual: " << actual_rows->ToString()
                << "reference: " << reference_rows->ToString();
      throw std::runtime_error("row mismatch");
    }
    if (index) {
      auto a = postings(actual);
      auto b = postings(reference);
      auto values = std::string(a.value_bytes.begin(), a.value_bytes.end());
      require(values.find("east") != std::string::npos, "tag value bytes were truncated");
      require(a.entry_column_ids == b.entry_column_ids &&
                  a.entry_value_offsets == b.entry_value_offsets &&
                  a.entry_segment_starts == b.entry_segment_starts &&
                  a.entry_segment_counts == b.entry_segment_counts &&
                  a.value_bytes == b.value_bytes && a.segment_ids == b.segment_ids &&
                  a.null_column_ids == b.null_column_ids &&
                  a.null_segment_ids == b.null_segment_ids,
              "postings mismatch");
      require(host(actual.table->view())->Equals(*host(reference.table->view())),
              "filtered row mismatch");
    }
  }
}

} // namespace

int main() {
  try {
    auto left = table({{key("a"), -2, 3, 1, 30},
                       {key("a"), -2, 1, 1, 10},
                       {key("a"), 0, 2, 1, 20},
                       {key("a"), 0, 2, 0, 22},
                       {key("a"), 1, 2, 1, 21}});
    auto right = table({{key("b"), 0, 2, 1, 40}, {key("c"), 0, 4, 0, 50}, {key("c"), 0, 1, 1, 60}});
    compare({left->view(), right->view()}, true);
    compare({left->view()}, true);
    auto unique = table({{key("a"), 0, 1, 1, 1}, {key("a"), 1, 1, 1, std::nullopt}});
    auto tail = table({{key("d"), 0, 1, 1, 2}});
    compare({unique->view()}, true);
    compare({unique->view(), tail->view()}, true);
    auto middle = table({{key("a"), -2, 4, 1, 70}, {key("b"), 1, 3, 1, 80}});
    compare({left->view(), middle->view(), right->view()}, false);
    compare({left->view(), right->view()}, true, merge_backend::packed_sort);
    compare({left->view(), middle->view(), right->view()}, false, merge_backend::packed_sort);
    // Cover all storage widths, a partial mask word, and nonzero view offsets.
    std::vector<Row> nullable_rows;
    for (int64_t i = 0; i < 38; ++i) {
      nullable_rows.push_back({key("a"), i, 5, 1,
                              i % 3 == 0 ? std::nullopt : std::make_optional(i)});
    }
    auto nullable = table(nullable_rows);
    auto sliced = cudf::slice(nullable->view(), {1, 37}).front();
    compare({sliced, middle->view()}, false);
    auto columns = nullable->release();
    columns[0] = cudf::dictionary::encode(columns[0]->view(),
                                         cudf::data_type{cudf::type_id::INT32});
    auto dictionary = std::make_unique<cudf::table>(std::move(columns));
    auto dictionary_slice = cudf::slice(dictionary->view(), {1, 37}).front();
    compare({dictionary_slice}, false);
    compare({dictionary_slice}, true);
    auto exact = table({{key("a"), std::numeric_limits<int64_t>::min(), 0, 1, 1},
                        {key("a"), std::numeric_limits<int64_t>::max(), 0, 1, 2}});
    compare({exact->view()}, false);
    auto wide = table({{key("a"), std::numeric_limits<int64_t>::min(), 0, 1, 1},
                       {key("b"), std::numeric_limits<int64_t>::max(), 1, 1, 2}});
    compare({wide->view()}, false);
    compare({wide->view()}, false, merge_backend::packed_sort);
    // Cross the 64-bit dedup suffix and gid shifts while retaining sequence/op priority.
    auto wide_left = table({{key("a"), 0, UINT64_MAX, 1, 90},
                            {key("a"), 0, UINT64_MAX, 0, 91},
                            {key("a"), 0, 1, 1, 92},
                            {key("b"), int64_t{1} << 39, 0, 1, 93}});
    auto wide_right = table({{key("a"), 0, UINT64_MAX - 1, 1, 94},
                             {key("b"), int64_t{1} << 39, 0, 0, 95},
                             {key("c"), int64_t{1} << 39, 0, 1, 96}});
    compare({wide_left->view(), wide_right->view()}, false);
    compare({wide_left->view(), wide_right->view()}, false, merge_backend::packed_sort);
    auto exact_wide = table({{key("a"), -(int64_t{1} << 62), UINT64_MAX, 1, 97},
                             {key("b"), (int64_t{1} << 62) - 1, 0, 1, 98}});
    compare({exact_wide->view()}, false);
    compare({exact_wide->view()}, false, merge_backend::packed_sort);
    auto too_wide = table({{key("a"), std::numeric_limits<int64_t>::min(), UINT64_MAX, 1, 99},
                           {key("b"), std::numeric_limits<int64_t>::max(), 0, 0, 100}});
    bool rejected = false;
    try {
      merge_and_dedup_compaction_tables({too_wide->view()}, 0, 1, 2, 3, merge_backend::custom);
    } catch (std::exception const& error) {
      rejected = std::string(error.what()).find("exceeds 128 bits") != std::string::npos;
    }
    require(rejected, "keys wider than 128 bits must fail");
    std::cout << "concat, 64/128-bit merge/sort, dedup, and postings passed\n";
    return 0;
  } catch (std::exception const& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
