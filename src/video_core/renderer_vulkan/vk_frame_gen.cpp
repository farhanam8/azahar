// Copyright Citra Emulator Project / Azahar Emulator Project
// Licensed under GPLv2 or any later version
// Refer to the license.txt file included.

#include <algorithm>
#include <limits>
#include "common/logging/log.h"
#include "video_core/renderer_vulkan/vk_frame_gen.h"
#include "video_core/renderer_vulkan/vk_instance.h"
#include "zerofg/zerofg.h"

#include <vk_mem_alloc.h>

namespace Vulkan {

namespace {

constexpr vk::Format OutputFormat = vk::Format::eA2B10G10R10UnormPack32;
/// Longest allowed short side of the pictures ZeroFG works on, to save GPU time
constexpr u32 MaxShortSide = 720;
constexpr vk::ImageUsageFlags HistoryUsage =
    vk::ImageUsageFlagBits::eSampled | vk::ImageUsageFlagBits::eTransferDst;
constexpr vk::ImageUsageFlags OutputUsage =
    vk::ImageUsageFlagBits::eStorage | vk::ImageUsageFlagBits::eTransferSrc;
constexpr vk::ImageSubresourceRange ColorRange{vk::ImageAspectFlagBits::eColor, 0, 1, 0, 1};

void Transition(vk::CommandBuffer cmdbuf, vk::Image image, vk::ImageLayout old_layout,
                vk::ImageLayout new_layout) {
    const vk::ImageMemoryBarrier barrier{
        .srcAccessMask = vk::AccessFlagBits::eMemoryWrite,
        .dstAccessMask = vk::AccessFlagBits::eMemoryRead | vk::AccessFlagBits::eMemoryWrite,
        .oldLayout = old_layout,
        .newLayout = new_layout,
        .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
        .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
        .image = image,
        .subresourceRange = ColorRange,
    };
    cmdbuf.pipelineBarrier(vk::PipelineStageFlagBits::eAllCommands,
                           vk::PipelineStageFlagBits::eAllCommands, {}, {}, {}, barrier);
}

} // Anonymous namespace

FrameGen::FrameGen(const Instance& instance_) : instance{instance_} {
    const vk::Device device = instance.GetDevice();
    command_pool = device.createCommandPool({
        .flags = vk::CommandPoolCreateFlagBits::eResetCommandBuffer,
        .queueFamilyIndex = instance.GetGraphicsQueueFamilyIndex(),
    });
    const auto buffers = device.allocateCommandBuffers({
        .commandPool = command_pool,
        .level = vk::CommandBufferLevel::ePrimary,
        .commandBufferCount = NumSlots,
    });
    for (u32 i = 0; i < NumSlots; i++) {
        command_buffers[i] = buffers[i];
        fences[i] = device.createFence({.flags = vk::FenceCreateFlagBits::eSignaled});
    }
}

FrameGen::~FrameGen() {
    const vk::Device device = instance.GetDevice();
    interpolator.reset();
    for (auto& picture : history) {
        DestroyPicture(picture);
    }
    DestroyPicture(output);
    for (const vk::Fence fence : fences) {
        device.destroyFence(fence);
    }
    device.destroyCommandPool(command_pool);
}

FrameGen::Picture FrameGen::CreatePicture(vk::Format format, vk::ImageUsageFlags usage) {
    const VkImageCreateInfo image_info = static_cast<VkImageCreateInfo>(vk::ImageCreateInfo{
        .imageType = vk::ImageType::e2D,
        .format = format,
        .extent = {gen_width, gen_height, 1},
        .mipLevels = 1,
        .arrayLayers = 1,
        .samples = vk::SampleCountFlagBits::e1,
        .usage = usage,
    });
    const VmaAllocationCreateInfo alloc_info = {
        .usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE,
    };

    Picture picture;
    VkImage image{};
    if (vmaCreateImage(instance.GetAllocator(), &image_info, &alloc_info, &image,
                       &picture.allocation, nullptr) != VK_SUCCESS) {
        return {};
    }
    picture.image = vk::Image{image};
    picture.view = instance.GetDevice().createImageView({
        .image = picture.image,
        .viewType = vk::ImageViewType::e2D,
        .format = format,
        .subresourceRange = ColorRange,
    });
    return picture;
}

void FrameGen::DestroyPicture(Picture& picture) {
    if (picture.view) {
        instance.GetDevice().destroyImageView(picture.view);
    }
    if (picture.image) {
        vmaDestroyImage(instance.GetAllocator(), picture.image, picture.allocation);
    }
    picture = {};
}

bool FrameGen::NeedsResize(u32 width, u32 height, vk::Format format) const {
    return width != source_width || height != source_height || format != source_format;
}

bool FrameGen::Resize(u32 width, u32 height, vk::Format format) {
    source_width = width;
    source_height = height;
    source_format = format;
    ready = false;
    has_previous = false;

    const u32 short_side = std::max(1u, std::min(width, height));
    const float scale = std::min(1.0f, static_cast<float>(MaxShortSide) / short_side);
    gen_width = std::max(64u, static_cast<u32>(width * scale));
    gen_height = std::max(64u, static_cast<u32>(height * scale));

    for (auto& picture : history) {
        DestroyPicture(picture);
        picture = CreatePicture(format, HistoryUsage);
    }
    DestroyPicture(output);
    output = CreatePicture(OutputFormat, OutputUsage);
    if (!history[0].image || !history[1].image || !output.image) {
        LOG_ERROR(Render_Vulkan, "Frame generation: could not allocate images");
        return false;
    }

    // An existing interpolator is replaced, so a failed backend can be retried
    interpolator.reset();
    for (const auto backend : {zerofg::Backend::kAuto, zerofg::Backend::kCompat}) {
        zerofg::CreateInfo info;
        info.vulkan.instance = static_cast<VkInstance>(instance.GetInstance());
        info.vulkan.physical_device = static_cast<VkPhysicalDevice>(instance.GetPhysicalDevice());
        info.vulkan.device = static_cast<VkDevice>(instance.GetDevice());
        info.vulkan.get_instance_proc_addr =
            VULKAN_HPP_DEFAULT_DISPATCHER.vkGetInstanceProcAddr;
        info.backend = backend;
        info.frame_context_count = NumSlots;
        info.capabilities.effective_api_version = VK_API_VERSION_1_3;
        info.capabilities.synchronization2_enabled = true;
        info.capabilities.shader_storage_image_extended_formats_enabled = true;

        zerofg::Status status{};
        interpolator = zerofg::Interpolator::Create(info, &status);
        if (interpolator) {
            status = interpolator->Resize(gen_width, gen_height, static_cast<VkFormat>(format),
                                          static_cast<VkFormat>(OutputFormat));
        }
        if (interpolator && status == zerofg::Status::kSuccess) {
            ready = true;
            LOG_INFO(Render_Vulkan, "Frame generation ready at {}x{}", gen_width, gen_height);
            break;
        }
        LOG_WARNING(Render_Vulkan, "Frame generation: ZeroFG failed with status {}",
                    static_cast<int>(status));
        interpolator.reset();
    }
    return ready;
}

vk::CommandBuffer FrameGen::Begin() {
    const vk::Device device = instance.GetDevice();
    slot = (slot + 1) % NumSlots;
    while (device.waitForFences(fences[slot], true, std::numeric_limits<u64>::max()) !=
           vk::Result::eSuccess) {
    }
    device.resetFences(fences[slot]);
    command_buffers[slot].begin({.flags = vk::CommandBufferUsageFlagBits::eOneTimeSubmit});
    return command_buffers[slot];
}

bool FrameGen::Record(vk::CommandBuffer cmdbuf, vk::Image source, u32 width, u32 height) {
    if (!ready) {
        return false;
    }
    newest ^= 1;
    ++sequence;

    const vk::Image target = history[newest].image;
    Transition(cmdbuf, target, vk::ImageLayout::eUndefined, vk::ImageLayout::eTransferDstOptimal);
    const vk::ImageBlit blit{
        .srcSubresource = {vk::ImageAspectFlagBits::eColor, 0, 0, 1},
        .srcOffsets = std::array{vk::Offset3D{0, 0, 0},
                                 vk::Offset3D{static_cast<s32>(width), static_cast<s32>(height), 1}},
        .dstSubresource = {vk::ImageAspectFlagBits::eColor, 0, 0, 1},
        .dstOffsets = std::array{vk::Offset3D{0, 0, 0},
                                 vk::Offset3D{static_cast<s32>(gen_width),
                                              static_cast<s32>(gen_height), 1}},
    };
    cmdbuf.blitImage(source, vk::ImageLayout::eTransferSrcOptimal, target,
                     vk::ImageLayout::eTransferDstOptimal, blit, vk::Filter::eLinear);
    Transition(cmdbuf, target, vk::ImageLayout::eTransferDstOptimal,
               vk::ImageLayout::eShaderReadOnlyOptimal);

    if (!has_previous) {
        has_previous = true;
        return false;
    }

    const auto wrap = [this](const Picture& picture, vk::Format format, vk::ImageLayout layout,
                             vk::ImageUsageFlags usage, u64 id) {
        zerofg::Image image;
        image.image = static_cast<VkImage>(picture.image);
        image.view = static_cast<VkImageView>(picture.view);
        image.layout = static_cast<VkImageLayout>(layout);
        image.format = static_cast<VkFormat>(format);
        image.width = gen_width;
        image.height = gen_height;
        image.usage = static_cast<VkImageUsageFlags>(usage);
        image.sequence = id;
        return image;
    };

    Transition(cmdbuf, output.image, vk::ImageLayout::eUndefined, vk::ImageLayout::eGeneral);
    const auto status = interpolator->Interpolate(
        static_cast<VkCommandBuffer>(cmdbuf), slot,
        wrap(history[newest ^ 1], source_format, vk::ImageLayout::eShaderReadOnlyOptimal,
             HistoryUsage, sequence - 1),
        wrap(history[newest], source_format, vk::ImageLayout::eShaderReadOnlyOptimal, HistoryUsage,
             sequence),
        0.5f,
        wrap(output, OutputFormat, vk::ImageLayout::eGeneral, OutputUsage, 0));
    if (status != zerofg::Status::kSuccess) {
        LOG_ERROR(Render_Vulkan, "Frame generation failed with status {}",
                  static_cast<int>(status));
        ready = false;
        return false;
    }
    Transition(cmdbuf, output.image, vk::ImageLayout::eGeneral,
               vk::ImageLayout::eTransferSrcOptimal);
    return true;
}

} // namespace Vulkan
