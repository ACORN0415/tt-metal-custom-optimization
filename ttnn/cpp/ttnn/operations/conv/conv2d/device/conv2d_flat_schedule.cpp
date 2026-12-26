// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Which steps of a conv2d_flat program run side by side.  Between two steps all cores wait for the slowest one, and
// then for the DRAM: with few clocks of work per core, as for the small images of a detection head, that takes as long
// as the work itself, and an image of a few tile rows does not keep all cores busy anyway.  So convs that do not depend
// on each other share the grid instead.
#include "ttnn/operations/conv/conv2d/device/conv2d_flat_device_operation.hpp"

#include <cstdlib>
#include <limits>
#include <mutex>
#include <numeric>
#include <string_view>
#include <unordered_map>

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
    const Tensor* tensor;
    uint32_t begin, end;

    bool overlaps(const Window& o) const {
        const uint64_t a = tensor->buffer()->address(), b = o.tensor->buffer()->address();
        if (a == b && tensor->padded_shape() == o.tensor->padded_shape()) {
            return begin < o.end && o.begin < end;
        }
        return a < b + o.tensor->buffer()->aligned_size_per_bank() && b < a + tensor->buffer()->aligned_size_per_bank();
    }
};
struct Accesses {
    std::vector<Window> reads, weights;
    Window writes;

    Accesses(const Conv2dFlatStep& step, const std::vector<Tensor>& tensors) :
        writes{
            &tensors.at(step.output),
            step.output_channel_offset,
            step.output_channel_offset + tt::round_up(step.out_channels, tt::constants::TILE_WIDTH)} {
        const uint32_t in = step.input_channel_offset, residual = step.residual_channel_offset;
        reads.push_back({&tensors.at(step.input), in, in + step.in_channels});
        if (step.residual.has_value()) {
            reads.push_back({&tensors.at(*step.residual), residual, residual + step.out_channels});
        }
        if (step.kernel != CONV2D_FLAT_UPSAMPLE) {
            weights.push_back({&tensors.at(step.weights), 0, UINT32_MAX});
        }
        if (step.bias.has_value()) {
            weights.push_back({&tensors.at(*step.bias), 0, UINT32_MAX});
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

// Of any two steps.
using Conflicts = std::vector<std::vector<uint32_t>>;

class Scheduler {
public:
    static constexpr uint64_t NEVER = std::numeric_limits<uint64_t>::max() / 8;

    Scheduler(
        distributed::MeshDevice* device,
        const std::vector<Conv2dFlatStep>& steps,
        const Conflicts& conflicts,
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
        choices_(steps.size(), std::vector<std::optional<Choice>>(grid_rows_ + 1)) {}

    // Takes the steps in their order, and lets the ones that save most run beside each.
    std::vector<Conv2dFlatStep> run() {
        std::vector<Conv2dFlatStep> result;
        std::vector<size_t> left(steps_.size());
        std::iota(left.begin(), left.end(), 0);
        while (!left.empty()) {
            std::vector<size_t> parts = {left.front()};
            left.erase(left.begin());
            const bool upsample = steps_[parts[0]].kernel == CONV2D_FLAT_UPSAMPLE;
            Split now;
            if (!upsample) {
                now = split(parts);
            }
            while (!upsample && parts.size() < grid_rows_) {
                auto best = left.end();
                Split best_split;
                uint64_t best_saved = 0;
                for (auto it = left.begin(); it != left.end(); ++it) {
                    if (!can_join(*it, parts, left)) {
                        continue;
                    }
                    auto with = parts;
                    with.push_back(*it);
                    Split s = split(with);
                    const uint64_t one_by_one = now.cycles + split({*it}).cycles + step_clks_;
                    if (s.cycles < std::min(one_by_one, NEVER) && one_by_one - s.cycles > best_saved) {
                        best_saved = one_by_one - s.cycles;
                        best = it;
                        best_split = std::move(s);
                    }
                }
                if (best == left.end()) {
                    break;
                }
                parts.push_back(*best);
                left.erase(best);
                now = std::move(best_split);
            }
            append(result, parts, now);
        }
        return result;
    }

private:
    // A step on a number of grid rows.
    struct Choice {
        uint32_t groups = 0, chunk_rows = 0;
        Conv2dFlatCycles cycles{.multiply = NEVER};
    };
    struct Split {
        std::vector<uint32_t> rows;  // of the grid, for each part
        uint64_t cycles = NEVER;
    };

    const Choice& choice(size_t i, uint32_t rows) {
        auto& c = choices_[i][rows];
        if (!c.has_value()) {
            c.emplace();
            Conv2dFlatStep step = steps_[i];
            step.grid_rows = rows;
            if (const auto l = conv2d_flat_choose_layout(device_, step, l1_size_, l1_free_)) {
                *c = {step.groups, step.chunk_rows, conv2d_flat_cycles(*l, device_->arch())};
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
        uint64_t dram = 0;  // they read at the same time
        for (size_t p = 0; p < parts.size(); ++p) {
            dram += choice(parts[p], s.rows[p]).cycles.dram;
        }
        s.cycles = 0;
        for (size_t p = 0; p < parts.size(); ++p) {
            Conv2dFlatCycles c = choice(parts[p], s.rows[p]).cycles;
            c.dram = dram;
            s.cycles = std::max(s.cycles, c.total());
        }
        return s;
    }
    // Neither depends on what is still to come, nor on the others.
    bool can_join(size_t i, const std::vector<size_t>& parts, const std::vector<size_t>& left) const {
        return steps_[i].kernel != CONV2D_FLAT_UPSAMPLE &&
               std::none_of(parts.begin(), parts.end(), [&](size_t p) { return conflicts_[i][p]; }) &&
               std::none_of(left.begin(), left.end(), [&](size_t l) { return l < i && conflicts_[i][l]; });
    }
    void append(std::vector<Conv2dFlatStep>& result, const std::vector<size_t>& parts, const Split& split) {
        if (parts.size() == 1) {
            result.push_back(steps_[parts[0]]);
            return;
        }
        uint32_t row = 0;
        for (size_t p = 0; p < parts.size(); ++p) {
            const Choice& c = choice(parts[p], split.rows[p]);
            Conv2dFlatStep step = steps_[parts[p]];
            step.groups = c.groups;
            step.chunk_rows = c.chunk_rows;
            step.beside_previous = p > 0;
            step.first_grid_row = row;
            step.grid_rows = split.rows[p];
            row += split.rows[p];
            result.push_back(std::move(step));
        }
    }

    distributed::MeshDevice* device_;
    const std::vector<Conv2dFlatStep>& steps_;
    const Conflicts& conflicts_;
    const uint64_t l1_size_, l1_free_, step_clks_;
    const uint32_t grid_rows_;
    std::vector<std::vector<std::optional<Choice>>> choices_;  // by step and number of grid rows
};
}  // namespace

// TT_CONV_FLAT_SIDE_BY_SIDE=0 turns it off; =always does it wherever it is possible, for tests.
std::vector<Conv2dFlatStep> conv2d_flat_schedule(
    const Conv2dFlatParams& params, const Conv2dFlatInputs& tensors, uint64_t l1_size, uint64_t l1_free) {
    const auto& steps = params.steps;
    const char* env = std::getenv("TT_CONV_FLAT_SIDE_BY_SIDE");
    const std::string_view mode = env != nullptr ? env : "";
    if (steps.size() < 2 || mode == "0") {
        return steps;
    }
    const uint64_t step_clks = mode == "always" ? Scheduler::NEVER : STEP_CLKS;
    std::vector<Accesses> accesses;
    accesses.reserve(steps.size());
    for (const auto& step : steps) {
        accesses.emplace_back(step, tensors.tensors);
    }
    bool any_independent = false;
    Conflicts conflicts(steps.size(), std::vector<uint32_t>(steps.size()));
    for (size_t i = 0; i < steps.size(); ++i) {
        for (size_t j = 0; j < steps.size(); ++j) {
            if (accesses[i].has_weights_from(accesses[j])) {
                return steps;  // weights are read a step ahead: leave them where they are
            }
            conflicts[i][j] = i == j || accesses[i].conflicts_with(accesses[j]);
            any_independent = any_independent || conflicts[i][j] == 0;
        }
    }
    if (!any_independent) {
        return steps;
    }
    auto* device = tensors.tensors.front().device();
    const CoreCoord grid = device->compute_with_storage_grid_size();
    static std::mutex mutex;
    static std::unordered_map<std::uint64_t, std::vector<Conv2dFlatStep>> known;
    const std::uint64_t key = ttsl::hash::hash_objects_with_default_seed(
        params, conflicts, static_cast<uint32_t>(device->arch()), grid.x, grid.y, l1_size, l1_free, step_clks);
    const std::lock_guard lock(mutex);
    auto it = known.find(key);
    if (it == known.end()) {
        it = known.emplace(key, Scheduler(device, steps, conflicts, l1_size, l1_free, step_clks).run()).first;
    }
    return it->second;
}

}  // namespace ttnn::prim
