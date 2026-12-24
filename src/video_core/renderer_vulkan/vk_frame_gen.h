// Copyright Citra Emulator Project / Azahar Emulator Project
// Licensed under GPLv2 or any later version
// Refer to the license.txt file included.

#pragma once

#include <array>
#include <memory>
#include "common/common_types.h"
#include "video_core/renderer_vulkan/vk_common.h"

VK_DEFINE_HANDLE(VmaAllocation)

namespace zerofg {
class Interpolator;
}

namespace Vulkan {

class Instance;

/// 2x frame generation with ZeroFG. Keeps the two latest game frames and
/// records the work that produces the picture halfway between them.
class FrameGen {
public:
    explicit FrameGen(const Instance& instance);
    ~FrameGen();

    /// (Re)creates resources. The queue must be idle when the size changes.
    bool NeedsResize(u32 width, u32 height, vk::Format format) const;
    bool Resize(u32 width, u32 height, vk::Format format);

    /// Waits for the previous use of the next work slot and returns its command buffer,
    /// already begun.
    vk::CommandBuffer Begin();

    /// Copies `source` (in TransferSrcOptimal) into the history. Returns true if an
    /// in-between picture was also recorded and can be read from Output().
    bool Record(vk::CommandBuffer cmdbuf, vk::Image source, u32 width, u32 height);

    /// Fence to signal with the submission of the command buffer from Begin().
    vk::Fence CurrentFence() const {
        return fences[slot];
    }

    /// Forget the previous frame (after a pause or a gap).
    void Reset() {
        has_previous = false;
    }

    vk::Image Output() const {
        return output.image;
    }
    u32 Width() const {
        return gen_width;
    }
    u32 Height() const {
        return gen_height;
    }

private:
    struct Picture {
        vk::Image image;
        vk::ImageView view;
        VmaAllocation allocation{};
    };

    Picture CreatePicture(vk::Format format, vk::ImageUsageFlags usage);
    void DestroyPicture(Picture& picture);

    static constexpr u32 NumSlots = 3;

    const Instance& instance;
    std::unique_ptr<zerofg::Interpolator> interpolator;
    std::array<Picture, 2> history;
    Picture output;
    vk::CommandPool command_pool;
    std::array<vk::CommandBuffer, NumSlots> command_buffers;
    std::array<vk::Fence, NumSlots> fences;
    vk::Format source_format{};
    u32 source_width{};
    u32 source_height{};
    u32 gen_width{};
    u32 gen_height{};
    u32 slot{};
    u64 sequence{};
    u32 newest{};
    bool has_previous{};
    bool ready{};
};

} // namespace Vulkan
