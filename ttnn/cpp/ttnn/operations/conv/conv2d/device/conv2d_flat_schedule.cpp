// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Which steps of a conv2d_flat program run side by side.  Between two steps all cores wait for the slowest one, or, if
// starts_near() in conv2d_flat_program_factory.cpp allows it, for those that write what they read, and then for the
// DRAM: with few clocks of work per core, as for the small images of a detection head, that takes as long as the work
// itself, and an image of a few tile rows does not keep all cores busy anyway.  So convs that do not depend on each
// other share the grid instead, and each share of it goes on to the next conv on its own.
#include "ttnn/operations/conv/conv2d/device/conv2d_flat_device_operation.hpp"

#include <array>
#include <bit>
#include <cstdlib>
#include <map>
#include <numeric>
#include <string_view>
#include <tuple>
#include <utility>

#include <tt-metalium/data_formats/tile_constants.hpp>
#include <tt-metalium/utils/math.hpp>

namespace ttnn::prim {

using namespace tt::tt_metal;

namespace {
// Clocks on silicon from the end of a step until the next one may read its input: the last output tiles have to arrive
// in DRAM and be acknowledged (400), every core tells the first one (200), and that one all others (200 to 300: half of
// what a multicast takes there and back; tt_metal/impl/experimental/noc_estimator/latencies/noc_latencies.yaml).
// Tensors in L1 take less, and so does a step that does not wait for all cores (ARG_NEAR), but what is found with this
// number is as good for them.
constexpr uint64_t STEP_CLKS = 800;

// Channels [begin, end) of a tensor.
struct Window {
    const Buffer* buffer;
    uint64_t address, bytes;  // in every bank
    uint32_t width;
    uint32_t begin, end;

    Window(const Tensor& tensor, uint32_t begin, uint32_t end) :
        buffer(tensor.buffer()),
        address(buffer->address()),
        bytes(buffer->aligned_size_per_bank()),
        width(tensor.padded_shape()[-1]),
        begin(begin),
        end(end) {}
    bool overlaps(const Window& o) const {
        if (conv2d_flat_same_buffer(*buffer, *o.buffer) && width == o.width) {
            return begin < o.end && o.begin < end;
        }
        if (buffer != o.buffer && (address == 0 || o.address == 0)) {
            return false;  // in a graph capture without dispatch: not allocated
        }
        return buffer->buffer_type() == o.buffer->buffer_type() && address < o.address + o.bytes &&
               o.address < address + bytes;
    }
};
struct Accesses {
    std::vector<Window> reads, weights;
    Window writes;

    Accesses(const Conv2dFlatStep& step, const std::vector<Tensor>& tensors) :
        writes{
            tensors.at(step.output),
            step.output_channel_offset,
            step.output_channel_offset + tt::round_up(step.out_channels, tt::constants::TILE_WIDTH)} {
        const uint32_t in = step.input_channel_offset, residual = step.residual_channel_offset;
        reads.push_back({tensors.at(step.input), in, in + step.in_channels});
        if (step.residual.has_value()) {
            reads.push_back({tensors.at(*step.residual), residual, residual + step.out_channels});
        }
        if (step.kernel != CONV2D_FLAT_UPSAMPLE) {
            weights.push_back({tensors.at(step.weights), 0, UINT32_MAX});
        }
        if (step.bias.has_value()) {
            weights.push_back({tensors.at(*step.bias), 0, UINT32_MAX});
        }
    }
    bool reads_from(const Accesses& o) const {
        return std::any_of(reads.begin(), reads.end(), [&](const Window& w) { return w.overlaps(o.writes); });
    }
    bool has_weights_from(const Accesses& o) const {
        return std::any_of(weights.begin(), weights.end(), [&](const Window& w) { return w.overlaps(o.writes); });
    }
    // Whether their order matters.
    bool conflicts_with(const Accesses& o) const {
        return reads_from(o) || o.reads_from(*this) || writes.overlaps(o.writes);
    }
};

bool is_conv(const Conv2dFlatStep& step) { return step.kernel != CONV2D_FLAT_UPSAMPLE; }
uint64_t zero_bytes(const Conv2dFlatStep& step, const Conv2dFlatLayout& layout) {
    return uint64_t{conv2d_flat_zero_tiles(step, layout)} * tt::constants::TILE_HW * sizeof(uint16_t);
}

// Looks for the order of the steps, and the cores for each, that take the fewest cycles by conv2d_flat_cycles().
//
// The steps run in phases, one after the other.  A phase is one step on the whole grid, or it divides the grid into
// rectangles: each of these parts goes through a list of steps of its own, and only at the end of the phase all cores
// wait for each other.  So no step of a phase may depend on one of another part.  A beam search over the sets of steps
// that are done finds the phases.
class Scheduler {
public:
    // More than any number of steps takes: as good as never.
    static constexpr uint64_t FOREVER = uint64_t{1} << 40;

    Scheduler(
        distributed::MeshDevice* device,
        const std::vector<Conv2dFlatStep>& steps,
        const std::vector<bool>& inputs_in_l1,
        const Conv2dFlatConflicts& conflicts,
        uint64_t l1_size,
        uint64_t l1_free,
        uint32_t max_code,
        uint64_t step_clks) :
        device_(device),
        steps_(steps),
        inputs_in_l1_(inputs_in_l1),
        l1_size_(l1_size),
        l1_free_(l1_free),
        step_clks_(step_clks),
        max_code_(max_code),
        grid_(device->compute_with_storage_grid_size()),
        choices_(steps.size(), std::vector<std::optional<Choice>>(grid_.x * grid_.y)),
        by_priority_(steps.size()) {
        for (size_t i = 0; i < steps.size(); ++i) {
            size_t same = 0;
            while (same < i && (inputs_in_l1[i] != inputs_in_l1[same] || !have_same_layouts(steps[i], steps[same]))) {
                ++same;
            }
            same_layouts_.push_back(same);
            const auto l = conv2d_flat_layout(grid_, steps[i], conv2d_flat_features(steps[i].activation));
            alone_.push_back(step_clks + (is_conv(steps[i]) ? conv2d_flat_cycles(l, inputs_in_l1[i]).total() : 0));
            alone_needs_.push_back(
                {.kinds = code_.kinds_of(steps[i], l),
                 .steps = 1,
                 .weights_bytes = l.weights_bytes(),
                 .other_bytes = l.l1_bytes - l.weights_bytes(),
                 .zero_bytes = zero_bytes(steps[i], l)});
            uint64_t waits_for = 0;
            for (size_t j = 0; j < i; ++j) {
                waits_for |= uint64_t{conflicts[i][j] != 0} << j;
            }
            waits_for_.push_back(waits_for);
        }
        // The steps with the most work behind them come first.
        auto until_end = alone_;
        for (size_t i = steps.size(); i-- > 0;) {
            for (size_t j = i + 1; j < steps.size(); ++j) {
                if ((waits_for_[j] >> i & 1) != 0) {
                    until_end[i] = std::max(until_end[i], alone_[i] + until_end[j]);
                }
            }
        }
        std::iota(by_priority_.begin(), by_priority_.end(), 0);
        std::stable_sort(
            by_priority_.begin(), by_priority_.end(), [&](size_t a, size_t b) { return until_end[a] > until_end[b]; });
        for (uint32_t parts = 2; parts <= std::min<uint32_t>(MOST_PARTS, steps.size()); ++parts) {
            for (auto& [shapes, division] : divide(grid_.x, grid_.y, parts)) {
                std::stable_sort(division.begin(), division.end(), [](const Rectangle& a, const Rectangle& b) {
                    return a.cols * a.rows > b.cols * b.rows;
                });
                divisions_.push_back(std::move(division));
            }
        }
        // More parts than that only as whole rows of the grid.
        for (uint32_t parts = MOST_PARTS + 1; parts <= std::min<uint32_t>(grid_.y, steps.size()); ++parts) {
            Division division;
            uint32_t y = 0;
            for (uint32_t p = 0; p < parts; ++p) {
                const uint32_t rows = (grid_.y - y + parts - p - 1) / (parts - p);
                division.push_back({0, y, static_cast<uint32_t>(grid_.x), rows});
                y += rows;
            }
            divisions_.push_back(std::move(division));
        }
    }

    std::vector<std::pair<uint32_t, Conv2dFlatStep>> run() {
        // By the number of steps that are done.
        std::vector<std::vector<State>> states(steps_.size() + 1);
        states[0].push_back({.total = std::accumulate(alone_.begin(), alone_.end(), uint64_t{0})});
        for (size_t n = 0; n < steps_.size(); ++n) {
            keep_best(states[n]);
            for (size_t s = 0; s < states[n].size(); ++s) {
                const State state = states[n][s];
                const auto go_on = [&](const Phase& phase) {
                    Needs needs = state.needs;
                    needs |= phase.needs;
                    const bool is_first = needs.steps == phase.needs.steps, fits = this->fits(needs);
                    states[n + phase.needs.steps].push_back(
                        {.done = state.done | phase.steps,
                         .total = state.total - phase.saved + (fits || is_first ? 0 : PROGRAM_CLKS),
                         .needs = fits ? needs : phase.needs,
                         .starts_program = !fits || is_first,
                         .division = phase.division,
                         .before = {n, s}});
                };
                const size_t first = std::countr_one(state.done);
                go_on({.steps = uint64_t{1} << first, .needs = alone_needs_[first]});
                for (const Phase& phase : phases(state.done)) {
                    go_on(phase);
                }
            }
        }
        keep_best(states.back());
        std::vector<const State*> order;
        for (const State* s = &states.back().front(); s->done != 0; s = &states[s->before.first][s->before.second]) {
            order.push_back(s);
        }
        std::vector<std::pair<uint32_t, Conv2dFlatStep>> result;
        uint64_t done = 0;
        for (auto state = order.rbegin(); state != order.rend(); ++state) {
            if ((*state)->starts_program && done != 0) {
                break;
            }
            append(result, done, **state);
            done = (*state)->done;
        }
        return result;
    }

private:
    static constexpr size_t BEAM = 16, PHASES = 6;
    static constexpr uint32_t MOST_PARTS = 4;
    // At the start of a phase after one of several steps in a row: no weights have been sent ahead.
    static constexpr uint64_t WEIGHTS_CLKS = 700;
    // What a new program takes besides STEP_CLKS and the first read: 4.6 us from the last tile of a program to the
    // first one of the next
    // (tests/tt_metal/tt_metal/perf_microbenchmark/op_to_op_latency/op_to_op_blackhole_golden.json).
    static constexpr uint64_t PROGRAM_CLKS = 4900;

    struct Rectangle {
        uint32_t x = 0, y = 0, cols = 0, rows = 0;
    };
    using Division = std::vector<Rectangle>;  // the largest part first
    // Room for the code of some steps, and in the L1 of every core.
    struct Needs {
        Conv2dFlatCode::Kinds kinds;
        uint32_t steps = 0;
        bool in_a_row = false;  // the weights of a step are read during the one before
        bool side_by_side = false;
        uint64_t weights_bytes = 0, other_bytes = 0, zero_bytes = 0;  // conv2d_flat_zero_tiles()

        // As well as that of steps that follow.
        Needs& operator|=(const Needs& next) {
            in_a_row = in_a_row || next.in_a_row || steps > 0;
            side_by_side = side_by_side || next.side_by_side;
            kinds |= next.kinds;
            steps += next.steps;
            weights_bytes = std::max(weights_bytes, next.weights_bytes);
            other_bytes = std::max(other_bytes, next.other_bytes);
            zero_bytes = std::max(zero_bytes, next.zero_bytes);
            return *this;
        }
    };
    // Some of the steps are done, last a phase with this division, or with one step.
    struct State {
        uint64_t done = 0;            // a bit per step
        uint64_t total = 0;           // if the others follow one by one
        Needs needs;                  // of its last program
        bool starts_program = false;  // this phase
        const Division* division = nullptr;
        std::pair<size_t, size_t> before;
    };
    struct Phase {
        uint64_t steps = 0;
        Needs needs;
        const Division* division = nullptr;
        uint64_t saved = 0, clks = 0;
    };
    // A step on so many columns and rows of the grid.
    struct Choice {
        bool fits = false;
        uint32_t groups = 0, chunk_rows = 0;
        uint64_t clks = 0, dram_clks = 0;
        Needs needs;
    };
    // A step in the list of a part, and when it is over.
    struct Placed {
        uint64_t end = 0;
        uint32_t step = 0, part = 0;
    };

    // In one program.
    bool fits(const Needs& needs) const {
        const uint64_t code = code_.bytes(needs.kinds, needs.steps, needs.side_by_side);
        const uint64_t more_for_several = needs.in_a_row ? needs.weights_bytes + needs.zero_bytes : 0;
        return needs.steps <= CONV2D_FLAT_MAX_STEPS && code <= max_code_ &&
               needs.weights_bytes + needs.other_bytes + more_for_several <= l1_free_;
    }
    // On as many cores: they differ in no more than their tensors, and where they are in those.
    static bool have_same_layouts(const Conv2dFlatStep& a, const Conv2dFlatStep& b) {
        const auto shape = [](const Conv2dFlatStep& s) {
            return std::tuple(
                s.input_height,
                s.input_width,
                s.kernel,
                s.stride,
                s.scale_w,
                s.in_channels,
                s.out_channels,
                s.input_channel_offset % tt::constants::TILE_WIDTH,
                s.fidelity_phases,
                s.bias.has_value(),
                s.residual.has_value(),
                s.activation.has_value());
        };
        return shape(a) == shape(b) && (!a.activation.has_value() || same_activation(*a.activation, *b.activation));
    }

    // Of the states with the same steps done the best one, and of those the best ones.
    static void keep_best(std::vector<State>& states) {
        std::stable_sort(
            states.begin(), states.end(), [](const State& a, const State& b) { return a.total < b.total; });
        std::vector<State> best;
        for (const auto& s : states) {
            if (best.size() < BEAM &&
                std::none_of(best.begin(), best.end(), [&](const State& b) { return b.done == s.done; })) {
                best.push_back(s);
            }
        }
        states = std::move(best);
    }

    // Where to cut a side in two: anywhere, or in a long one at a third.
    static std::vector<uint32_t> cuts(uint32_t side) {
        const uint32_t pieces = side <= 5 ? side : 3;
        std::vector<uint32_t> result;
        for (uint32_t i = 1; i < pieces; ++i) {
            result.push_back(side * i / pieces);
        }
        return result;
    }
    // The ways to cut a rectangle into so many ones: of those that differ only in where these are, one.
    using Shapes = std::vector<std::pair<uint32_t, uint32_t>>;
    static std::map<Shapes, Division> divide(uint32_t cols, uint32_t rows, uint32_t parts) {
        if (parts == 1) {
            return {{{{cols, rows}}, {{.cols = cols, .rows = rows}}}};
        }
        std::map<Shapes, Division> result;
        const auto join = [&](const auto& ones, const auto& others, uint32_t x, uint32_t y) {
            for (const auto& [shapes, division] : ones) {
                for (const auto& [more_shapes, more] : others) {
                    Shapes all = shapes;
                    all.insert(all.end(), more_shapes.begin(), more_shapes.end());
                    std::sort(all.begin(), all.end());
                    const auto [it, is_new] = result.try_emplace(std::move(all), division);
                    for (size_t i = 0; is_new && i < more.size(); ++i) {
                        it->second.push_back({more[i].x + x, more[i].y + y, more[i].cols, more[i].rows});
                    }
                }
            }
        };
        for (uint32_t first = 1; first < parts; ++first) {
            for (const uint32_t x : cuts(cols)) {
                join(divide(x, rows, first), divide(cols - x, rows, parts - first), x, 0);
            }
            for (const uint32_t y : cuts(rows)) {
                join(divide(cols, y, first), divide(cols, rows - y, parts - first), 0, y);
            }
        }
        return result;
    }

    const Choice& choice(size_t i, uint32_t cols, uint32_t rows) {
        i = same_layouts_[i];
        auto& c = choices_[i][(rows - 1) * grid_.x + cols - 1];
        if (!c.has_value()) {
            c.emplace();
            Conv2dFlatStep step = steps_[i];
            step.grid_cols = cols;
            step.grid_rows = rows;
            const bool in_l1 = inputs_in_l1_[i];
            const auto l =
                is_conv(step) ? conv2d_flat_choose_layout(device_, step, in_l1, l1_size_, l1_free_) : std::nullopt;
            if (l.has_value()) {
                const auto cycles = conv2d_flat_cycles(*l, in_l1);
                *c = {
                    .fits = true,
                    .groups = step.groups,
                    .chunk_rows = step.chunk_rows,
                    .clks = STEP_CLKS + cycles.total(),
                    .dram_clks = cycles.dram,
                    .needs = {
                        .kinds = code_.kinds_of(step, *l),
                        .steps = 1,
                        .weights_bytes = l->weights_bytes(),
                        .other_bytes = l->l1_bytes - l->weights_bytes(),
                        .zero_bytes = zero_bytes(step, *l)}};
            }
        }
        return *c;
    }

    // Lists for the parts, by the end of the steps: whichever part is free first takes the next step that waits for
    // nothing but what is done or what the part itself has done.
    std::vector<Placed> fill(const Division& division, uint64_t done) {
        std::vector<Placed> placed;
        uint64_t in_lists = 0;
        std::array<uint64_t, 32> clks{}, own{};
        TT_FATAL(division.size() <= clks.size(), "conv2d_flat: {} parts side by side", division.size());
        std::vector<uint32_t> parts(division.size());
        std::iota(parts.begin(), parts.end(), 0);
        while (!parts.empty()) {
            const auto part =
                std::min_element(parts.begin(), parts.end(), [&](uint32_t a, uint32_t b) { return clks[a] < clks[b]; });
            const uint32_t p = *part;
            const auto step = std::find_if(by_priority_.begin(), by_priority_.end(), [&](size_t i) {
                const uint64_t waits_for = waits_for_[i] & ~done;
                return ((done | in_lists) >> i & 1) == 0 && (waits_for & ~own[p]) == 0 &&
                       choice(i, division[p].cols, division[p].rows).fits;
            });
            if (step == by_priority_.end()) {
                parts.erase(part);  // nor will there be one later
                continue;
            }
            in_lists |= uint64_t{1} << *step;
            own[p] |= uint64_t{1} << *step;
            clks[p] += choice(*step, division[p].cols, division[p].rows).clks;
            placed.push_back({clks[p], static_cast<uint32_t>(*step), p});
        }
        std::stable_sort(placed.begin(), placed.end(), [](const Placed& a, const Placed& b) { return a.end < b.end; });
        return placed;
    }

    // What could come next, besides a step alone: for every division, the phase may be over at the end of any step.
    std::vector<Phase> phases(uint64_t done) {
        // The ones that save the most, and those that save the most for the time they take.
        std::vector<Phase> most_saved, best_rate;
        const auto saves_more = [](const Phase& a, const Phase& b) { return a.saved > b.saved; };
        const auto has_better_rate = [](const Phase& a, const Phase& b) {
            return static_cast<double>(a.saved) * b.clks > static_cast<double>(b.saved) * a.clks;
        };
        const auto add = [](std::vector<Phase>& best, const Phase& phase, const auto& is_better) {
            // One for the same steps, the better one.
            const auto same =
                std::find_if(best.begin(), best.end(), [&](const Phase& b) { return b.steps == phase.steps; });
            if (same != best.end()) {
                if (!is_better(phase, *same)) {
                    return;
                }
                best.erase(same);
            } else if (best.size() == PHASES) {
                if (!is_better(phase, best.back())) {
                    return;
                }
                best.pop_back();
            }
            best.insert(std::upper_bound(best.begin(), best.end(), phase, is_better), phase);
        };
        for (const auto& division : divisions_) {
            Phase phase{.needs = {.side_by_side = true}, .division = &division};
            uint64_t one_by_one = 0, dram_clks = 0;
            uint32_t parts = 0;  // that have a step: bits
            for (const auto& [end, i, p] : fill(division, done)) {
                const Choice& c = choice(i, division[p].cols, division[p].rows);
                phase.steps |= uint64_t{1} << i;
                one_by_one += alone_[i];
                dram_clks += c.dram_clks;
                const bool in_a_row = phase.needs.in_a_row || (parts >> p & 1) != 0;
                parts |= 1u << p;
                phase.needs |= c.needs;
                phase.needs.in_a_row = in_a_row;
                if (!fits(phase.needs)) {
                    break;
                }
                phase.clks = std::max(end, dram_clks) + (in_a_row ? WEIGHTS_CLKS : 0) + step_clks_ - STEP_CLKS;
                if (std::popcount(parts) > 1 && phase.clks < one_by_one) {
                    phase.saved = one_by_one - phase.clks;
                    add(most_saved, phase, saves_more);
                    add(best_rate, phase, has_better_rate);
                }
            }
        }
        for (const Phase& phase : best_rate) {
            if (std::none_of(
                    most_saved.begin(), most_saved.end(), [&](const Phase& b) { return b.steps == phase.steps; })) {
                most_saved.push_back(phase);
            }
        }
        return most_saved;
    }

    // The steps between `done` and those of the state.
    void append(std::vector<std::pair<uint32_t, Conv2dFlatStep>>& result, uint64_t done, const State& state) {
        const uint64_t steps = state.done & ~done;
        if (state.division == nullptr) {
            const uint32_t i = std::countr_zero(steps);
            result.emplace_back(i, steps_[i]);
            return;
        }
        std::vector<std::vector<uint32_t>> lists(state.division->size());
        for (const auto& [end, i, p] : fill(*state.division, done)) {
            if ((steps >> i & 1) != 0) {
                lists[p].push_back(i);
            }
        }
        for (size_t n = 0; std::any_of(lists.begin(), lists.end(), [&](const auto& l) { return l.size() > n; }); ++n) {
            bool beside_previous = false;
            for (size_t p = 0; p < lists.size(); ++p) {
                if (n >= lists[p].size()) {
                    continue;
                }
                const uint32_t i = lists[p][n];
                const Rectangle& r = (*state.division)[p];
                const Choice& c = choice(i, r.cols, r.rows);
                Conv2dFlatStep step = steps_[i];
                step.groups = c.groups;
                step.chunk_rows = c.chunk_rows;
                step.first_grid_col = r.x;
                step.first_grid_row = r.y;
                step.grid_cols = r.cols;
                step.grid_rows = r.rows;
                step.beside_previous = std::exchange(beside_previous, true);
                step.after_own_cores = n > 0;
                result.emplace_back(i, std::move(step));
            }
        }
    }

    distributed::MeshDevice* device_;
    const std::vector<Conv2dFlatStep>& steps_;
    const std::vector<bool>& inputs_in_l1_;
    const uint64_t l1_size_, l1_free_, step_clks_;
    const uint32_t max_code_;
    const CoreCoord grid_;
    std::vector<Division> divisions_;
    std::vector<uint64_t> alone_;  // cycles of every step as it is
    std::vector<Needs> alone_needs_;
    std::vector<uint64_t> waits_for_;                          // the steps before it that it conflicts with
    std::vector<size_t> same_layouts_;                         // the first step with the same layouts
    std::vector<std::vector<std::optional<Choice>>> choices_;  // by such a step and cores
    std::vector<size_t> by_priority_;
    Conv2dFlatCode code_;
};
static_assert(CONV2D_FLAT_MAX_STEPS <= 64);

}  // namespace

Conv2dFlatSideBySide conv2d_flat_side_by_side() {
    const char* env = std::getenv("TT_CONV_FLAT_SIDE_BY_SIDE");
    const std::string_view mode = env != nullptr ? env : "";
    return mode == "0"        ? Conv2dFlatSideBySide::NEVER
           : mode == "always" ? Conv2dFlatSideBySide::ALWAYS
                              : Conv2dFlatSideBySide::IF_FASTER;
}

Conv2dFlatConflicts conv2d_flat_conflicts(const Conv2dFlatParams& params, const Conv2dFlatInputs& tensors) {
    const auto& steps = params.steps;
    if (steps.size() < 2 || conv2d_flat_side_by_side() == Conv2dFlatSideBySide::NEVER) {
        return {};
    }
    std::vector<Accesses> accesses;
    accesses.reserve(steps.size());
    for (const auto& step : steps) {
        accesses.emplace_back(step, tensors.tensors);
    }
    Conv2dFlatConflicts conflicts(steps.size(), std::vector<uint32_t>(steps.size()));
    for (size_t i = 0; i < steps.size(); ++i) {
        for (size_t j = 0; j < steps.size(); ++j) {
            if (accesses[i].has_weights_from(accesses[j])) {
                return {};  // weights are read a step ahead: leave them where they are
            }
            conflicts[i][j] = i == j || accesses[i].conflicts_with(accesses[j]);
        }
    }
    return conflicts;
}

std::vector<Conv2dFlatStep> conv2d_flat_choose_groups(
    CoreCoord grid,
    const std::vector<Conv2dFlatStep>& steps,
    const std::vector<bool>& in_l1,
    uint64_t l1_size,
    uint64_t l1_free) {
    struct Option {
        uint32_t groups, chunk_rows;
        uint64_t clks, weights_clks;
        uint64_t weights_bytes, other_bytes, zero_bytes;
        uint64_t total = 0;  // until the step before is over
        size_t before = 0;   // the option of that one
    };
    const auto option = [&](size_t i, const Conv2dFlatLayout& l) {
        const auto cycles = conv2d_flat_cycles(l, in_l1[steps[i].input]);
        return Option{
            .groups = l.groups,
            .chunk_rows = l.chunk_rows,
            .clks = cycles.total(),
            .weights_clks = cycles.weights,
            .weights_bytes = l.weights_bytes(),
            .other_bytes = l.l1_bytes - l.weights_bytes(),
            .zero_bytes = zero_bytes(steps[i], l)};
    };
    // In how many programs steps fit, by their L1: the weights of two of them, and the most of everything else.
    const auto programs = [&](const std::vector<Option>& steps) {
        uint32_t count = 0;
        uint64_t weights = 0, other = 0, zeros = 0;
        for (const auto& o : steps) {
            weights = std::max(weights, o.weights_bytes);
            other = std::max(other, o.other_bytes);
            zeros = std::max(zeros, o.zero_bytes);
            if (count == 0 || 2 * weights + other + zeros > l1_free) {
                ++count;
                weights = o.weights_bytes;
                other = o.other_bytes;
                zeros = o.zero_bytes;
            }
        }
        return count;
    };
    std::vector<Option> before, after(steps.size());
    std::vector<std::vector<Option>> options(steps.size());
    for (size_t i = 0; i < steps.size(); ++i) {
        const auto l = conv2d_flat_layout(grid, steps[i], conv2d_flat_features(steps[i].activation));
        options[i].push_back(option(i, l));  // as it is
        before.push_back(options[i].front());
        if (is_conv(steps[i])) {
            for (const auto& other : conv2d_flat_layouts(grid, steps[i], std::min(l1_size * 3 / 4, l1_free))) {
                if (other.groups != steps[i].groups) {
                    options[i].push_back(option(i, other));
                }
            }
        }
        for (auto& o : options[i]) {
            o.total = i == 0 ? 0 : UINT64_MAX;
            for (size_t b = 0; i > 0 && b < options[i - 1].size(); ++b) {
                // How long an upsample takes is not known, but it is long enough.
                const auto& p = options[i - 1][b];
                const uint64_t total = p.total + (is_conv(steps[i - 1]) ? std::max(p.clks, o.weights_clks) : 0);
                if (total < o.total) {
                    o.total = total;
                    o.before = b;
                }
            }
        }
    }
    const auto& last = options.back();
    size_t best = std::ranges::min_element(last, {}, [](const Option& o) { return o.total + o.clks; }) - last.begin();
    auto chosen = steps;
    for (size_t i = steps.size(); i-- > 0;) {
        const auto& o = options[i][best];
        after[i] = o;
        if (is_conv(steps[i])) {
            chosen[i].groups = o.groups;
            chosen[i].chunk_rows = o.chunk_rows;
        }
        best = o.before;
    }
    return programs(after) <= programs(before) ? chosen : steps;
}

std::vector<std::pair<uint32_t, Conv2dFlatStep>> conv2d_flat_schedule(
    const Conv2dFlatParams& params,
    const Conv2dFlatInputs& tensors,
    const Conv2dFlatConflicts& conflicts,
    uint64_t l1_size,
    uint64_t l1_free,
    uint32_t max_code) {
    if (conflicts.empty()) {
        std::vector<std::pair<uint32_t, Conv2dFlatStep>> as_they_are;
        for (uint32_t s = 0; s < params.steps.size(); ++s) {
            as_they_are.emplace_back(s, params.steps[s]);
        }
        return as_they_are;
    }
    const uint64_t step_clks =
        conv2d_flat_side_by_side() == Conv2dFlatSideBySide::ALWAYS ? Scheduler::FOREVER : STEP_CLKS;
    std::vector<bool> inputs_in_l1;
    for (const auto& step : params.steps) {
        inputs_in_l1.push_back(tensors.tensors.at(step.input).memory_config().is_l1());
    }
    return Scheduler(
               tensors.tensors.front().device(),
               params.steps,
               inputs_in_l1,
               conflicts,
               l1_size,
               l1_free,
               max_code,
               step_clks)
        .run();
}

}  // namespace ttnn::prim
