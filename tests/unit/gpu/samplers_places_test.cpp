// Neo's upstream/0102 in the static samplers' places (pipeline_samplers_win.cpp): the Rust's own tests of
// samplers.rs's encode and places_in without a device (generation_passes_over_earlier_blobs,
// places_lookup_encodes_title_and_unlisted_with_generation), but for the blob names. The refdiff mode
// gpu-samplers-places runs them against the Rust's lines.
#include <cstring>
#include <string_view>
#include <vector>

#include "check.h"
#include "larp/gpu/pipeline_parts.h"

using namespace larp;
namespace sm = larp::gpu::pipeline::samplers;

namespace {

std::vector<u8> bytes_of(std::string_view s) { return {s.begin(), s.end()}; }
void put(std::vector<u8>& out, const void* p, usize n) {
  const u8* const b = static_cast<const u8*>(p);
  out.insert(out.end(), b, b + n);
}
// "sampler places", the generation and `places`.
std::vector<u8> tag(std::initializer_list<u32> places) {
  std::vector<u8> out = bytes_of("sampler places");
  put(out, &sm::detail::kGeneration, 4);
  for (const u32 p : places) put(out, &p, 4);
  return out;
}

}  // namespace

TEST(gpu_samplers_generation_passes_over_earlier_blobs) {
  for (const u32 place : {0u, 1u, 7u, 24u}) {
    std::vector<u8> before = bytes_of("sampler places");
    put(before, &place, 4);
    const sm::detail::Place p{place, std::nullopt};
    const std::vector<u8> now = sm::detail::encode(std::span(&p, 1));
    CHECK(now == tag({place}));
    CHECK(now != before);
  }
  const sm::detail::Place two[] = {{3, std::nullopt}, {5, std::nullopt}};
  CHECK(sm::detail::encode(two) == tag({3, 5}));
  const sm::detail::Place own{3, sm::detail::RunNumber{9, 0}};
  CHECK(sm::detail::encode(std::span(&own, 1)).size() == 14 + 4 + 4 + 16);
  CHECK(sm::detail::encode({}).empty());
}

TEST(gpu_samplers_places_lookup_encodes_title_and_unlisted_with_generation) {
  const sm::detail::RunNumber run_id{0x0011'2233'4455'6677ull, 0x0123'4567'89ab'cdefull};
  int runs = 0, made_now = 0;
  const auto run = [&] {
    ++runs;
    return run_id;
  };
  std::vector<sm::Words> made(sm::kTitle.begin(), sm::kTitle.end());
  for (u32 i = 0; i < sm::kTitle.size(); ++i) {
    const sm::Words w = sm::kTitle[i];
    CHECK(sm::detail::places_in(made, std::span(&w, 1), run, [&](const sm::Words&) { ++made_now; }) == tag({i}));
  }
  const sm::Words two[] = {sm::kTitle[3], sm::kTitle[5]};
  CHECK(sm::detail::places_in(made, two, run, [&](const sm::Words&) { ++made_now; }) == tag({3, 5}));
  CHECK(runs == 0 && made_now == 0 && made.size() == sm::kTitle.size());

  sm::Words other = sm::kTitle[0];
  const f32 quarter = 0.25f;
  std::memcpy(&other[4], &quarter, 4);
  const sm::Words asked[] = {sm::kTitle[2], other};
  const std::vector<u8> first = sm::detail::places_in(made, asked, run, [&](const sm::Words& w) {
    CHECK(w == other);
    ++made_now;
  });
  std::vector<u8> own = tag({2, static_cast<u32>(sm::kTitle.size())});
  put(own, run_id.data(), 16);
  CHECK(first == own);
  CHECK(runs == 1 && made_now == 1 && made.size() == sm::kTitle.size() + 1 && made.back() == other);
  CHECK(sm::detail::places_in(made, asked, run, [&](const sm::Words&) { ++made_now; }) == first);
  CHECK(runs == 2 && made_now == 1 && made.size() == sm::kTitle.size() + 1);
  CHECK(sm::detail::places_in(made, {}, run, [&](const sm::Words&) { ++made_now; }).empty());
  CHECK(runs == 2);
}

TEST(gpu_samplers_failed_prime_keeps_matching_places_local_to_the_run) {
  const auto names = [](const sm::detail::RunNumber& id) {
    std::vector<sm::Words> made;
    int runs = 0, created = 0;
    const auto run = [&] {
      ++runs;
      return id;
    };
    const auto unlisted = [&](const sm::Words&) { ++created; };
    // After a partial prime the driver can have kept the first root. A fresh
    // lookup table then assigns slot 1 to title[1] by coincidence.
    const sm::Words asked[] = {sm::kTitle[5], sm::kTitle[1]};
    const auto first = sm::detail::places_in(made, asked, run, unlisted, {});
    auto expected = tag({0});
    put(expected, id.data(), 16);
    const u32 one = 1;
    put(expected, &one, 4);
    put(expected, id.data(), 16);
    CHECK(first == expected);
    CHECK(sm::detail::places_in(made, asked, run, unlisted, {}) == first);
    CHECK(sm::detail::places_in(made, {}, run, unlisted, {}).empty());
    CHECK(runs == 4 && created == 2);
    return first;
  };
  CHECK(names({11, 22}) != names({33, 44}));
}

TEST(gpu_samplers_failed_prime_stays_local_even_after_rebuilding_the_title_order) {
  std::vector<sm::Words> made;
  int runs = 0;
  const auto run = [&] {
    ++runs;
    return sm::detail::RunNumber{1, 2};
  };
  const auto unlisted = [](const sm::Words&) {};
  const auto first = sm::detail::places_in(made, sm::kTitle, run, unlisted, {});
  CHECK(made.size() == sm::kTitle.size());
  CHECK(sm::detail::places_in(made, sm::kTitle, run, unlisted, {}) == first);
  CHECK(runs == 2 * static_cast<int>(sm::kTitle.size()));
  CHECK(sm::detail::places_in(made, sm::kTitle, run, unlisted, sm::kTitle) != first);
  CHECK(runs == 2 * static_cast<int>(sm::kTitle.size()));
}
