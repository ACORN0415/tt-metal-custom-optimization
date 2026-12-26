// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Which steps of a conv2d_flat program run side by side.  Between two steps all cores wait for the slowest one, and
// then for the DRAM: with few clocks of work per core, as for the small images of a detection head, that takes as long
// as the work itself, and an image of a few tile rows does not keep all cores busy anyway.  So convs that do not depend
// on each other share the grid instead.
#include "ttnn/operations/conv/conv2d/device/conv2d_flat_device_operation.hpp"

#include <cstdlib>
#include <numeric>
#include <string_view>

#include <tt-metalium/data_formats/tile_constants.hpp>
#include <tt-metalium/utils/math.hpp>

namespace ttnn::prim {

using namespace tt::tt_metal;

namespace {
// Clocks on silicon from the end of a step to the first tiles of the next one, without reading them: the last output
// tiles have to arrive, every core tells the first one, and that one all others.
constexpr uint64_t STEP_CLKS = 800;

// Channels [begin, end) of a tensor.
struct Window {
    uint64_t address, bytes;  // in every DRAM bank
    uint32_t width;
    uint32_t begin, end;

    Window(const Tensor& tensor, uint32_t begin, uint32_t end) :
        address(tensor.buffer()->address()),
        bytes(tensor.buffer()->aligned_size_per_bank()),
        width(tensor.padded_shape()[-1]),
        begin(begin),
        end(end) {}
    bool overlaps(const Window& o) const {
        if (address == o.address && width == o.width) {
            return begin < o.end && o.begin < end;
        }
        return address < o.address + o.bytes && o.address < address + bytes;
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

// Looks for the order and the grouping of the steps that take the fewest cycles by conv2d_flat_cycles(): a beam search
// over the sets of steps that are done.
class Scheduler {
public:
    // More than any number of steps takes: as good as never.
    static constexpr uint64_t FOREVER = uint64_t{1} << 40;

    Scheduler(
        distributed::MeshDevice* device,
        const std::vector<Conv2dFlatStep>& steps,
        const Conv2dFlatConflicts& conflicts,
        uint64_t l1_size,
        uint64_t l1_free,
        uint64_t step_clks) :
        device_(device),
        steps_(steps),
        conflicts_(conflicts),
        l1_size_(l1_size),
        l1_free_(l1_free),
        step_clks_(step_clks),
        grid_rows_(device->compute_with_storage_grid_size().y),
        choices_(steps.size(), std::vector<std::optional<Choice>>(grid_rows_ + 1)) {
        for (const auto& step : steps) {
            const auto l = conv2d_flat_layout(
                device->compute_with_storage_grid_size(), step, conv2d_flat_features(device->arch(), step.activation));
            alone_.push_back(step_clks + (is_conv(step) ? conv2d_flat_cycles(l, device->arch()).total() : 0));
        }
    }

    std::vector<std::pair<uint32_t, Conv2dFlatStep>> run() {
        // By the number of steps that are done.
        std::vector<std::vector<State>> states(steps_.size() + 1);
        states[0].push_back(
            {.done = std::vector<bool>(steps_.size()),
             .total = std::accumulate(alone_.begin(), alone_.end(), uint64_t{0})});
        for (size_t n = 0; n < steps_.size(); ++n) {
            keep_best(states[n]);
            for (size_t s = 0; s < states[n].size(); ++s) {
                for (auto& parts : next_steps(states[n][s])) {
                    const size_t count = n + parts.size();
                    states[count].push_back(then(states[n][s], {n, s}, std::move(parts)));
                }
            }
        }
        keep_best(states.back());
        std::vector<std::vector<size_t>> order;
        for (const State* s = &states.back().front(); !s->parts.empty();
             s = &states[s->before.first][s->before.second]) {
            order.push_back(s->parts);
        }
        std::vector<std::pair<uint32_t, Conv2dFlatStep>> result;
        for (auto parts = order.rbegin(); parts != order.rend(); ++parts) {
            append(result, *parts);
        }
        return result;
    }

private:
    static constexpr size_t BEAM = 16, SETS = 4;
    // Some of the steps are done, in an order of which `parts` came last.
    struct State {
        std::vector<bool> done;
        uint64_t total = 0;  // if the others follow one by one
        std::vector<size_t> parts;
        std::pair<size_t, size_t> before;
    };
    // A step on a number of grid rows.
    struct Choice {
        uint32_t groups = 0, chunk_rows = 0;
        Conv2dFlatCycles cycles{.multiply = FOREVER};
        uint64_t weights_bytes = 0, other_bytes = 0;  // of L1
    };
    struct Split {
        std::vector<uint32_t> rows;  // of the grid, for each part
        uint64_t cycles = FOREVER;
    };

    static bool is_conv(const Conv2dFlatStep& step) { return step.kernel != CONV2D_FLAT_UPSAMPLE; }

    // Of the states with the same steps done the best one, and of those the best ones.
    static void keep_best(std::vector<State>& states) {
        std::stable_sort(
            states.begin(), states.end(), [](const State& a, const State& b) { return a.total < b.total; });
        std::vector<State> best;
        for (auto& s : states) {
            if (best.size() < BEAM &&
                std::none_of(best.begin(), best.end(), [&](const State& b) { return b.done == s.done; })) {
                best.push_back(std::move(s));
            }
        }
        states = std::move(best);
    }
    // What can come next: the first step that is left, alone or beside others that depend on nothing that is left.
    std::vector<std::vector<size_t>> next_steps(const State& state) {
        const size_t first = std::find(state.done.begin(), state.done.end(), false) - state.done.begin();
        std::vector<std::vector<size_t>> result = {{first}};
        if (!is_conv(steps_[first])) {
            return result;
        }
        std::vector<size_t> free;
        for (size_t i = first + 1; i < steps_.size(); ++i) {
            bool waits = state.done[i] || !is_conv(steps_[i]);
            for (size_t j = first; j < i && !waits; ++j) {
                waits = !state.done[j] && conflicts_[i][j] != 0;
            }
            if (!waits) {
                free.push_back(i);
            }
        }
        std::vector<std::vector<size_t>> sets = result;
        while (sets.front().size() < grid_rows_) {
            std::vector<std::pair<uint64_t, std::vector<size_t>>> larger;  // and what they save
            for (const auto& set : sets) {
                for (const size_t i : free) {
                    if (i <= set.back()) {
                        continue;  // in order: every set once
                    }
                    auto with = set;
                    with.push_back(i);
                    const uint64_t cycles = step_clks_ + split(with).cycles, one_by_one = sum_alone(with);
                    if (cycles < std::min(one_by_one, step_clks_ + FOREVER)) {
                        larger.emplace_back(one_by_one - cycles, std::move(with));
                    }
                }
            }
            if (larger.empty()) {
                break;
            }
            std::stable_sort(
                larger.begin(), larger.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
            larger.resize(std::min(larger.size(), SETS));
            sets.clear();
            for (auto& [saved, set] : larger) {
                result.push_back(set);
                sets.push_back(std::move(set));
            }
        }
        return result;
    }
    State then(const State& state, std::pair<size_t, size_t> before, std::vector<size_t> parts) {
        State next{.done = state.done, .total = state.total, .before = before};
        for (const size_t p : parts) {
            next.done[p] = true;
        }
        if (parts.size() > 1) {
            next.total -= sum_alone(parts) - (step_clks_ + split(parts).cycles);
        }
        next.parts = std::move(parts);
        return next;
    }
    uint64_t sum_alone(const std::vector<size_t>& parts) const {
        uint64_t sum = 0;
        for (const size_t p : parts) {
            sum += alone_[p];
        }
        return sum;
    }

    const Choice& choice(size_t i, uint32_t rows) {
        auto& c = choices_[i][rows];
        if (!c.has_value()) {
            c.emplace();
            Conv2dFlatStep step = steps_[i];
            step.grid_rows = rows;
            if (const auto l = conv2d_flat_choose_layout(device_, step, l1_size_, l1_free_)) {
                *c = {
                    step.groups,
                    step.chunk_rows,
                    conv2d_flat_cycles(*l, device_->arch()),
                    l->weights_bytes(),
                    l->l1_bytes - l->weights_bytes()};
            }
        }
        return *c;
    }
    // Shares the rows of the grid out: more for the slowest part, as long as that makes it faster.
    Split split(const std::vector<size_t>& parts) {
        Split s{.rows = std::vector<uint32_t>(parts.size(), 1)};
        auto cycles = [&](size_t p, uint32_t rows) { return choice(parts[p], rows).cycles.total(); };
        uint32_t left = grid_rows_ - parts.size();
        while (left > 0) {
            size_t slowest = 0;
            for (size_t p = 1; p < parts.size(); ++p) {
                if (cycles(p, s.rows[p]) > cycles(slowest, s.rows[slowest])) {
                    slowest = p;
                }
            }
            uint32_t more = 1;
            while (more <= left && cycles(slowest, s.rows[slowest] + more) >= cycles(slowest, s.rows[slowest])) {
                ++more;
            }
            if (more > left) {
                break;
            }
            s.rows[slowest] += more;
            left -= more;
        }
        uint64_t dram = 0;                           // they read at the same time
        uint64_t weights_bytes = 0, other_bytes = 0;  // every core has room for any of them
        for (size_t p = 0; p < parts.size(); ++p) {
            const Choice& c = choice(parts[p], s.rows[p]);
            dram += c.cycles.dram;
            weights_bytes = std::max(weights_bytes, c.weights_bytes);
            other_bytes = std::max(other_bytes, c.other_bytes);
        }
        if (weights_bytes + other_bytes > l1_free_) {
            return s;  // FOREVER
        }
        s.cycles = 0;
        for (size_t p = 0; p < parts.size(); ++p) {
            Conv2dFlatCycles c = choice(parts[p], s.rows[p]).cycles;
            c.dram = dram;
            s.cycles = std::max(s.cycles, c.total());
        }
        return s;
    }
    void append(std::vector<std::pair<uint32_t, Conv2dFlatStep>>& result, const std::vector<size_t>& parts) {
        if (parts.size() == 1) {
            result.emplace_back(parts[0], steps_[parts[0]]);
            return;
        }
        const Split s = split(parts);
        uint32_t row = 0;
        for (size_t p = 0; p < parts.size(); ++p) {
            const Choice& c = choice(parts[p], s.rows[p]);
            Conv2dFlatStep step = steps_[parts[p]];
            step.groups = c.groups;
            step.chunk_rows = c.chunk_rows;
            step.beside_previous = p > 0;
            step.first_grid_row = row;
            step.grid_rows = s.rows[p];
            row += s.rows[p];
            result.emplace_back(parts[p], std::move(step));
        }
    }

    distributed::MeshDevice* device_;
    const std::vector<Conv2dFlatStep>& steps_;
    const Conv2dFlatConflicts& conflicts_;
    const uint64_t l1_size_, l1_free_, step_clks_;
    const uint32_t grid_rows_;
    std::vector<uint64_t> alone_;                              // cycles of every step as it is
    std::vector<std::vector<std::optional<Choice>>> choices_;  // by step and number of grid rows
};

// TT_CONV_FLAT_SIDE_BY_SIDE=0 turns it off; =always does it wherever it is possible, for tests.
std::string_view side_by_side_mode() {
    const char* env = std::getenv("TT_CONV_FLAT_SIDE_BY_SIDE");
    return env != nullptr ? env : "";
}
}  // namespace

Conv2dFlatConflicts conv2d_flat_conflicts(const Conv2dFlatParams& params, const Conv2dFlatInputs& tensors) {
    const auto& steps = params.steps;
    if (steps.size() < 2 || side_by_side_mode() == "0") {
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

std::vector<std::pair<uint32_t, Conv2dFlatStep>> conv2d_flat_schedule(
    const Conv2dFlatParams& params,
    const Conv2dFlatInputs& tensors,
    const Conv2dFlatConflicts& conflicts,
    uint64_t l1_size,
    uint64_t l1_free) {
    if (conflicts.empty()) {
        std::vector<std::pair<uint32_t, Conv2dFlatStep>> as_they_are;
        for (uint32_t s = 0; s < params.steps.size(); ++s) {
            as_they_are.emplace_back(s, params.steps[s]);
        }
        return as_they_are;
    }
    const uint64_t step_clks = side_by_side_mode() == "always" ? Scheduler::FOREVER : STEP_CLKS;
    return Scheduler(tensors.tensors.front().device(), params.steps, conflicts, l1_size, l1_free, step_clks).run();
}

}  // namespace ttnn::prim
