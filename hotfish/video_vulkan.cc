// Copyright (c) 2026 David Turner
// SPDX-License-Identifier: Apache-2.0

#define HOTFISH_SAUCE
#include "video.hpp"

namespace hotfish::video {
#if defined(VK_KHR_video_encode_h264)
namespace {

constexpr auto nv12 = VK_FORMAT_G8_B8R8_2PLANE_420_UNORM;
constexpr auto feedback = VK_VIDEO_ENCODE_FEEDBACK_BITSTREAM_BUFFER_OFFSET_BIT_KHR |
                          VK_VIDEO_ENCODE_FEEDBACK_BITSTREAM_BYTES_WRITTEN_BIT_KHR;

struct Picture {
    VkImage image{};
    VkImageView view{};
    VmaAllocation allocation{};
};

struct Hardware final : Encoder {
    IVulkanDevice& gpu;
    VkDevice device;
    VkPhysicalDevice physical;
    VmaAllocator allocator;
    VideoSettings settings;
    VkExtent2D extent;
    VkVideoEncodeH264ProfileInfoKHR h264{VK_STRUCTURE_TYPE_VIDEO_ENCODE_H264_PROFILE_INFO_KHR,
        nullptr, STD_VIDEO_H264_PROFILE_IDC_MAIN};
    VkVideoProfileInfoKHR profile{VK_STRUCTURE_TYPE_VIDEO_PROFILE_INFO_KHR, &h264,
        VK_VIDEO_CODEC_OPERATION_ENCODE_H264_BIT_KHR, VK_VIDEO_CHROMA_SUBSAMPLING_420_BIT_KHR,
        VK_VIDEO_COMPONENT_BIT_DEPTH_8_BIT_KHR, VK_VIDEO_COMPONENT_BIT_DEPTH_8_BIT_KHR};
    VkVideoProfileListInfoKHR profiles{VK_STRUCTURE_TYPE_VIDEO_PROFILE_LIST_INFO_KHR, nullptr, 1, &profile};
    VkVideoSessionKHR session{};
    VkVideoSessionParametersKHR parameters{};
    std::vector<VkDeviceMemory> memory;
    VkCommandPool pool{};
    VkCommandBuffer cmd{};
    VkFence fence{};
    VkQueryPool query{};
    Picture input, dpb;
    VkBuffer output{};
    VkDeviceSize capacity{};
    VmaAllocation outputMemory{};
    uint8_t* mapped{};
    std::vector<uint8_t> headers;

    template<class T>
    T load(const char* name, bool instance = false) {
        auto fn = instance ? vkGetInstanceProcAddr(gpu.videoInstance, name) : vkGetDeviceProcAddr(device, name);
        if (!fn) throw std::runtime_error(std::string("missing Vulkan Video entry point ") + name);
        return reinterpret_cast<T>(fn);
    }

#define VIDEO_FN(name) PFN_##name name = load<PFN_##name>(#name)
    VIDEO_FN(vkCreateVideoSessionKHR);
    VIDEO_FN(vkDestroyVideoSessionKHR);
    VIDEO_FN(vkGetVideoSessionMemoryRequirementsKHR);
    VIDEO_FN(vkBindVideoSessionMemoryKHR);
    VIDEO_FN(vkCreateVideoSessionParametersKHR);
    VIDEO_FN(vkDestroyVideoSessionParametersKHR);
    VIDEO_FN(vkGetEncodedVideoSessionParametersKHR);
    VIDEO_FN(vkCmdBeginVideoCodingKHR);
    VIDEO_FN(vkCmdControlVideoCodingKHR);
    VIDEO_FN(vkCmdEncodeVideoKHR);
    VIDEO_FN(vkCmdEndVideoCodingKHR);
#undef VIDEO_FN

    Hardware(IVulkanDevice& gpu, VkExtent2D size, VideoSettings settings)
        : gpu(gpu), device(gpu.vkDevice), physical(gpu.vkPhysicalDevice()), allocator(gpu.allocMgr()->allocator),
          settings(settings), extent{(size.width+15)&~15u, (size.height+15)&~15u} {}

    ~Hardware() override {
        vkDestroyFence(device, fence, nullptr);
        vkDestroyCommandPool(device, pool, nullptr);
        vkDestroyQueryPool(device, query, nullptr);
        if (output) vmaDestroyBuffer(allocator, output, outputMemory);
        for (const auto* p : {&input, &dpb}) {
            vkDestroyImageView(device, p->view, nullptr);
            if (p->image) vmaDestroyImage(allocator, p->image, p->allocation);
        }
        if (parameters) vkDestroyVideoSessionParametersKHR(device, parameters, nullptr);
        if (session) vkDestroyVideoSessionKHR(device, session, nullptr);
        for (auto allocation : memory) vkFreeMemory(device, allocation, nullptr);
    }

    void createPicture(Picture& picture, VkImageUsageFlags usage, uint32_t layers) {
        auto formats = load<PFN_vkGetPhysicalDeviceVideoFormatPropertiesKHR>(
            "vkGetPhysicalDeviceVideoFormatPropertiesKHR", true);
        VkPhysicalDeviceVideoFormatInfoKHR info{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VIDEO_FORMAT_INFO_KHR, &profiles, usage};
        uint32_t count = 0;
        guard_config("querying video formats", formats(physical, &info, &count, nullptr));
        std::vector<VkVideoFormatPropertiesKHR> available(count, {VK_STRUCTURE_TYPE_VIDEO_FORMAT_PROPERTIES_KHR});
        guard_config("reading video formats", formats(physical, &info, &count, available.data()));
        if (!std::ranges::any_of(available, [](auto& f) {
            return f.format == nv12 && f.imageType == VK_IMAGE_TYPE_2D && f.imageTiling == VK_IMAGE_TILING_OPTIMAL;
        })) throw std::runtime_error("Vulkan Video does not support the required NV12 images");

        VkImageCreateInfo image{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO, &profiles, 0, VK_IMAGE_TYPE_2D, nv12,
            {extent.width, extent.height, 1}, 1, layers, VK_SAMPLE_COUNT_1_BIT, VK_IMAGE_TILING_OPTIMAL, usage};
        VmaAllocationCreateInfo allocation{.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE};
        guard_config("allocating video image", vmaCreateImage(allocator, &image, &allocation,
            &picture.image, &picture.allocation, nullptr));
        VkImageViewCreateInfo view{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO, nullptr, 0, picture.image,
            VK_IMAGE_VIEW_TYPE_2D_ARRAY, nv12, {}, {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, layers}};
        guard_config("creating video image view", vkCreateImageView(device, &view, nullptr, &picture.view));
    }

    void bindSession() {
        uint32_t count = 0;
        guard_config("querying session memory", vkGetVideoSessionMemoryRequirementsKHR(device, session, &count, nullptr));
        std::vector<VkVideoSessionMemoryRequirementsKHR> needs(count, {VK_STRUCTURE_TYPE_VIDEO_SESSION_MEMORY_REQUIREMENTS_KHR});
        guard_config("reading session memory", vkGetVideoSessionMemoryRequirementsKHR(device, session, &count, needs.data()));
        memory.resize(count);
        std::vector<VkBindVideoSessionMemoryInfoKHR> bindings(count);
        for (uint32_t i = 0; i < count; ++i) {
            auto req = needs[i].memoryRequirements;
            VmaAllocationCreateInfo prefer{.preferredFlags = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT};
            uint32_t type;
            guard_config("choosing session memory", vmaFindMemoryTypeIndex(allocator, req.memoryTypeBits, &prefer, &type));
            VkMemoryAllocateInfo alloc{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, nullptr, req.size, type};
            guard_config("allocating session memory", vkAllocateMemory(device, &alloc, nullptr, &memory[i]));
            bindings[i] = {VK_STRUCTURE_TYPE_BIND_VIDEO_SESSION_MEMORY_INFO_KHR, nullptr,
                           needs[i].memoryBindIndex, memory[i], 0, req.size};
        }
        if (count) guard_config("binding session memory", vkBindVideoSessionMemoryKHR(device, session, count, bindings.data()));
    }

    void createParameters(VkExtent2D size, StdVideoH264LevelIdc maxLevel) {
        StdVideoH264SequenceParameterSetVui vui{};
        vui.flags.video_signal_type_present_flag = vui.flags.color_description_present_flag = 1;
        vui.video_format = 5;
        vui.colour_primaries = vui.transfer_characteristics = vui.matrix_coefficients = 1;
        vui.flags.timing_info_present_flag = 1;
        vui.flags.fixed_frame_rate_flag = settings.timing == VideoTiming::fixed;
        vui.num_units_in_tick = 1;
        vui.time_scale = 2 * settings.fps;

        StdVideoH264SequenceParameterSet sps{};
        sps.profile_idc = h264.stdProfileIdc;
        uint32_t blocks = extent.width * extent.height / 256;
        uint32_t rate = blocks * settings.fps;
        uint32_t longest = std::max(extent.width, extent.height) / 16;
        auto fits = [&](uint32_t maxBlocks, uint32_t maxRate) {
            return blocks <= maxBlocks && longest * longest <= 8 * maxBlocks && rate <= maxRate;
        };
        if (fits(3600, 108000) && settings.bitrate <= 14000000)
            sps.level_idc = STD_VIDEO_H264_LEVEL_IDC_3_1;
        else if (fits(8704, 522240))
            sps.level_idc = STD_VIDEO_H264_LEVEL_IDC_4_2;
        else
            sps.level_idc = rate <= 983040 ? STD_VIDEO_H264_LEVEL_IDC_5_1 : STD_VIDEO_H264_LEVEL_IDC_5_2;
        if (sps.level_idc > maxLevel) throw std::runtime_error("Vulkan Video H.264 level too low");
        sps.chroma_format_idc = STD_VIDEO_H264_CHROMA_FORMAT_IDC_420;
        sps.log2_max_frame_num_minus4 = 4;
        sps.pic_order_cnt_type = STD_VIDEO_H264_POC_TYPE_0;
        sps.log2_max_pic_order_cnt_lsb_minus4 = 4;
        sps.max_num_ref_frames = 1;
        sps.pic_width_in_mbs_minus1 = extent.width/16 - 1;
        sps.pic_height_in_map_units_minus1 = extent.height/16 - 1;
        sps.flags.frame_mbs_only_flag = sps.flags.direct_8x8_inference_flag = 1;
        sps.frame_crop_right_offset = (extent.width - size.width)/2;
        sps.frame_crop_bottom_offset = (extent.height - size.height)/2;
        sps.flags.frame_cropping_flag = sps.frame_crop_right_offset || sps.frame_crop_bottom_offset;
        sps.flags.vui_parameters_present_flag = 1;
        sps.pSequenceParameterSetVui = &vui;
        StdVideoH264PictureParameterSet pps{};
        pps.flags.entropy_coding_mode_flag = 1;
        pps.flags.deblocking_filter_control_present_flag = 1;

        VkVideoEncodeH264SessionParametersAddInfoKHR add{
            VK_STRUCTURE_TYPE_VIDEO_ENCODE_H264_SESSION_PARAMETERS_ADD_INFO_KHR, nullptr, 1, &sps, 1, &pps};
        VkVideoEncodeH264SessionParametersCreateInfoKHR codec{
            VK_STRUCTURE_TYPE_VIDEO_ENCODE_H264_SESSION_PARAMETERS_CREATE_INFO_KHR, nullptr, 1, 1, &add};
        VkVideoSessionParametersCreateInfoKHR info{
            VK_STRUCTURE_TYPE_VIDEO_SESSION_PARAMETERS_CREATE_INFO_KHR, &codec, 0, VK_NULL_HANDLE, session};
        guard_config("creating H.264 parameters", vkCreateVideoSessionParametersKHR(device, &info, nullptr, &parameters));

        // Use the driver's serialized parameters, including any implementation overrides.
        VkVideoEncodeH264SessionParametersGetInfoKHR requested{
            VK_STRUCTURE_TYPE_VIDEO_ENCODE_H264_SESSION_PARAMETERS_GET_INFO_KHR, nullptr, VK_TRUE, VK_TRUE};
        VkVideoEncodeSessionParametersGetInfoKHR get{
            VK_STRUCTURE_TYPE_VIDEO_ENCODE_SESSION_PARAMETERS_GET_INFO_KHR, &requested, parameters};
        size_t bytes = 0;
        guard_config("sizing H.264 headers", vkGetEncodedVideoSessionParametersKHR(device, &get, nullptr, &bytes, nullptr));
        headers.resize(bytes);
        guard_config("reading H.264 headers", vkGetEncodedVideoSessionParametersKHR(device, &get, nullptr, &bytes, headers.data()));
        headers.resize(bytes);
        if (!bytes) throw std::runtime_error("missing Vulkan Video H.264 parameters");
    }

    void initialize(VkExtent2D size) {
        VkVideoEncodeH264CapabilitiesKHR avc{VK_STRUCTURE_TYPE_VIDEO_ENCODE_H264_CAPABILITIES_KHR};
        VkVideoEncodeCapabilitiesKHR encoding{VK_STRUCTURE_TYPE_VIDEO_ENCODE_CAPABILITIES_KHR, &avc};
        VkVideoCapabilitiesKHR caps{VK_STRUCTURE_TYPE_VIDEO_CAPABILITIES_KHR, &encoding};
        auto capabilities = load<PFN_vkGetPhysicalDeviceVideoCapabilitiesKHR>("vkGetPhysicalDeviceVideoCapabilitiesKHR", true);
        guard_config("checking H.264 Main profile", capabilities(physical, &profile, &caps));
        if (extent.width < caps.minCodedExtent.width || extent.height < caps.minCodedExtent.height ||
            extent.width > caps.maxCodedExtent.width || extent.height > caps.maxCodedExtent.height)
            throw std::runtime_error("frame size outside Vulkan Video encoder limits");
        if (caps.maxDpbSlots < 2 || !caps.maxActiveReferencePictures || !avc.maxPPictureL0ReferenceCount ||
            avc.requiresGopRemainingFrames || !(encoding.rateControlModes & VK_VIDEO_ENCODE_RATE_CONTROL_MODE_CBR_BIT_KHR) ||
            settings.bitrate > encoding.maxBitrate || (encoding.supportedEncodeFeedbackFlags & feedback) != feedback)
            throw std::runtime_error("Vulkan Video lacks required H.264 reference, bitrate or feedback support");
        VkVideoSessionCreateInfoKHR info{VK_STRUCTURE_TYPE_VIDEO_SESSION_CREATE_INFO_KHR, nullptr,
            gpu.videoFamily, 0, &profile, nv12, extent, nv12, 2, 1, &caps.stdHeaderVersion};
        guard_config("creating Vulkan Video session", vkCreateVideoSessionKHR(device, &info, nullptr, &session));
        bindSession();
        createParameters(size, avc.maxLevelIdc);
        createPicture(input, VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_VIDEO_ENCODE_SRC_BIT_KHR, 1);
        createPicture(dpb, VK_IMAGE_USAGE_VIDEO_ENCODE_DPB_BIT_KHR, 2);

        const auto align = caps.minBitstreamBufferSizeAlignment;
        capacity = (extent.width * extent.height * 3 + 1048576 + align - 1) / align * align;
        VkBufferCreateInfo buffer{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, &profiles, 0, capacity,
                                  VK_BUFFER_USAGE_VIDEO_ENCODE_DST_BIT_KHR};
        VmaAllocationCreateInfo allocation{.flags = VMA_ALLOCATION_CREATE_HOST_ACCESS_RANDOM_BIT |
            VMA_ALLOCATION_CREATE_MAPPED_BIT, .usage = VMA_MEMORY_USAGE_AUTO};
        VmaAllocationInfo result{};
        guard_config("allocating H.264 output", vmaCreateBuffer(allocator, &buffer, &allocation, &output, &outputMemory, &result));
        mapped = static_cast<uint8_t*>(result.pMappedData);
        VkQueryPoolVideoEncodeFeedbackCreateInfoKHR requested{
            VK_STRUCTURE_TYPE_QUERY_POOL_VIDEO_ENCODE_FEEDBACK_CREATE_INFO_KHR, &profile, feedback};
        VkQueryPoolCreateInfo queries{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO, &requested, 0,
                                      VK_QUERY_TYPE_VIDEO_ENCODE_FEEDBACK_KHR, 1};
        guard_config("creating encode feedback query", vkCreateQueryPool(device, &queries, nullptr, &query));
        VkCommandPoolCreateInfo create{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO, nullptr, 0, gpu.videoFamily};
        guard_config("creating video command pool", vkCreateCommandPool(device, &create, nullptr, &pool));
        VkCommandBufferAllocateInfo allocate{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, nullptr,
                                              pool, VK_COMMAND_BUFFER_LEVEL_PRIMARY, 1};
        guard_config("allocating video commands", vkAllocateCommandBuffers(device, &allocate, &cmd));
        VkFenceCreateInfo sync{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
        guard_config("creating video fence", vkCreateFence(device, &sync, nullptr, &fence));
    }

    void prepareInput(VkBuffer source, bool first) {
        constexpr auto video = VK_PIPELINE_STAGE_2_VIDEO_ENCODE_BIT_KHR;
        constexpr auto read = VK_ACCESS_2_VIDEO_ENCODE_READ_BIT_KHR, write = VK_ACCESS_2_VIDEO_ENCODE_WRITE_BIT_KHR;
        constexpr auto transfer = VK_PIPELINE_STAGE_2_TRANSFER_BIT;
        constexpr auto dst = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
        constexpr auto src = VK_IMAGE_LAYOUT_VIDEO_ENCODE_SRC_KHR;
        constexpr auto ref = VK_IMAGE_LAYOUT_VIDEO_ENCODE_DPB_KHR;
        auto transition = [&](VkImage image, uint32_t layers, VkImageLayout from, VkImageLayout to,
                              VkPipelineStageFlags2 before, VkAccessFlags2 oldAccess,
                              VkPipelineStageFlags2 after, VkAccessFlags2 access) {
            VkImageMemoryBarrier2 barrier{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2, nullptr,
                before, oldAccess, after, access, from, to, VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED,
                image, {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, layers}};
            VkDependencyInfo dependency{.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
                .imageMemoryBarrierCount = 1, .pImageMemoryBarriers = &barrier};
            vkCmdPipelineBarrier2(cmd, &dependency);
        };
        transition(input.image, 1, first ? VK_IMAGE_LAYOUT_UNDEFINED : src, dst,
                   video, read, transfer, VK_ACCESS_2_TRANSFER_WRITE_BIT);
        VkBufferImageCopy regions[] = {
            {0, 0, 0, {VK_IMAGE_ASPECT_PLANE_0_BIT, 0, 0, 1}, {}, {extent.width, extent.height, 1}},
            {extent.width * extent.height, 0, 0, {VK_IMAGE_ASPECT_PLANE_1_BIT, 0, 0, 1}, {},
             {extent.width/2, extent.height/2, 1}},
        };
        vkCmdCopyBufferToImage(cmd, source, input.image, dst, 2, regions);
        transition(input.image, 1, dst, src, transfer, VK_ACCESS_2_TRANSFER_WRITE_BIT, video, read);
        transition(dpb.image, 2, first ? VK_IMAGE_LAYOUT_UNDEFINED : ref, ref, video, write, video, read | write);
    }

    void record(uint64_t index) {
        // Closed GOP, one forward reference. Alternate reconstructed pictures
        // between the two DPB layers so each P frame reads the preceding layer.
        uint32_t number = index % settings.fps;
        bool key = number == 0;
        uint32_t layer = index % 2;
        auto picture = [&](VkImageView view, uint32_t layer) {
            return VkVideoPictureResourceInfoKHR{VK_STRUCTURE_TYPE_VIDEO_PICTURE_RESOURCE_INFO_KHR,
                                                  nullptr, {}, extent, layer, view};
        };
        auto current = picture(dpb.view, layer);
        auto previous = picture(dpb.view, 1 - layer);
        auto reference = [](uint32_t num) {
            StdVideoEncodeH264ReferenceInfo ref{};
            ref.primary_pic_type = num ? STD_VIDEO_H264_PICTURE_TYPE_P : STD_VIDEO_H264_PICTURE_TYPE_IDR;
            ref.FrameNum = num;
            ref.PicOrderCnt = int(2 * num);
            return ref;
        };
        auto now = reference(number), old = reference(key ? 0 : number - 1);
        VkVideoEncodeH264DpbSlotInfoKHR setupInfo{VK_STRUCTURE_TYPE_VIDEO_ENCODE_H264_DPB_SLOT_INFO_KHR, nullptr, &now};
        VkVideoEncodeH264DpbSlotInfoKHR refInfo{VK_STRUCTURE_TYPE_VIDEO_ENCODE_H264_DPB_SLOT_INFO_KHR, nullptr, &old};
        VkVideoReferenceSlotInfoKHR slots[] = {
            {VK_STRUCTURE_TYPE_VIDEO_REFERENCE_SLOT_INFO_KHR, nullptr, -1, &current},
            {VK_STRUCTURE_TYPE_VIDEO_REFERENCE_SLOT_INFO_KHR, &refInfo, int(1-layer), &previous},
        };
        VkVideoReferenceSlotInfoKHR setup{VK_STRUCTURE_TYPE_VIDEO_REFERENCE_SLOT_INFO_KHR, &setupInfo, int(layer), &current};
        VkVideoEncodeH264RateControlInfoKHR pattern{VK_STRUCTURE_TYPE_VIDEO_ENCODE_H264_RATE_CONTROL_INFO_KHR,
            nullptr, VK_VIDEO_ENCODE_H264_RATE_CONTROL_REGULAR_GOP_BIT_KHR, settings.fps, settings.fps, 0, 1};
        VkVideoEncodeH264RateControlLayerInfoKHR avcLimits{VK_STRUCTURE_TYPE_VIDEO_ENCODE_H264_RATE_CONTROL_LAYER_INFO_KHR};
        VkVideoEncodeRateControlLayerInfoKHR limits{VK_STRUCTURE_TYPE_VIDEO_ENCODE_RATE_CONTROL_LAYER_INFO_KHR,
            &avcLimits, settings.bitrate, settings.bitrate, settings.fps, 1};
        VkVideoEncodeRateControlInfoKHR rate{VK_STRUCTURE_TYPE_VIDEO_ENCODE_RATE_CONTROL_INFO_KHR, &pattern, 0,
            VK_VIDEO_ENCODE_RATE_CONTROL_MODE_CBR_BIT_KHR, 1, &limits, 1000, 500};
        VkVideoBeginCodingInfoKHR begin{VK_STRUCTURE_TYPE_VIDEO_BEGIN_CODING_INFO_KHR,
            index ? &rate : nullptr, 0, session, parameters, key ? 1u : 2u, slots};
        vkCmdBeginVideoCodingKHR(cmd, &begin);
        if (!index) {
            VkVideoCodingControlInfoKHR control{VK_STRUCTURE_TYPE_VIDEO_CODING_CONTROL_INFO_KHR,
                &rate, VK_VIDEO_CODING_CONTROL_RESET_BIT_KHR | VK_VIDEO_CODING_CONTROL_ENCODE_RATE_CONTROL_BIT_KHR};
            vkCmdControlVideoCodingKHR(cmd, &control);
        }
        StdVideoEncodeH264ReferenceListsInfo refs{};
        std::ranges::fill(refs.RefPicList0, STD_VIDEO_H264_NO_REFERENCE_PICTURE);
        std::ranges::fill(refs.RefPicList1, STD_VIDEO_H264_NO_REFERENCE_PICTURE);
        if (!key) refs.RefPicList0[0] = uint8_t(1-layer);
        StdVideoEncodeH264PictureInfo pic{};
        pic.flags.IdrPicFlag = key;
        pic.flags.is_reference = 1;
        pic.idr_pic_id = (index / settings.fps) % 2;
        pic.primary_pic_type = now.primary_pic_type;
        pic.frame_num = number;
        pic.PicOrderCnt = now.PicOrderCnt;
        pic.pRefLists = key ? nullptr : &refs;
        StdVideoEncodeH264SliceHeader slice{};
        slice.slice_type = key ? STD_VIDEO_H264_SLICE_TYPE_I : STD_VIDEO_H264_SLICE_TYPE_P;
        VkVideoEncodeH264NaluSliceInfoKHR nalu{VK_STRUCTURE_TYPE_VIDEO_ENCODE_H264_NALU_SLICE_INFO_KHR, nullptr, 0, &slice};
        VkVideoEncodeH264PictureInfoKHR info{VK_STRUCTURE_TYPE_VIDEO_ENCODE_H264_PICTURE_INFO_KHR,
            nullptr, 1, &nalu, &pic, VK_FALSE};
        VkVideoEncodeInfoKHR encode{VK_STRUCTURE_TYPE_VIDEO_ENCODE_INFO_KHR, &info, 0, output, 0, capacity,
            picture(input.view, 0), &setup, key ? 0u : 1u, key ? nullptr : &slots[1]};
        vkCmdBeginQuery(cmd, query, 0, 0);
        vkCmdEncodeVideoKHR(cmd, &encode);
        vkCmdEndQuery(cmd, query, 0);
        VkVideoEndCodingInfoKHR end{VK_STRUCTURE_TYPE_VIDEO_END_CODING_INFO_KHR};
        vkCmdEndVideoCodingKHR(cmd, &end);
    }

    // Some drivers defer codec configuration until the first command buffer
    // is ended. Record it during selection, while automatic fallback is possible.
    void prepare(IBuffer& buffer) override { commands(buffer, 1); }

    void commands(IBuffer& buffer, uint64_t sequence) {
        guard_config("resetting video commands", vkResetCommandPool(device, pool, 0));
        VkCommandBufferBeginInfo begin{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, nullptr,
                                       VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT};
        guard_config("beginning video commands", vkBeginCommandBuffer(cmd, &begin));
        vkCmdResetQueryPool(cmd, query, 0, 1);
        prepareInput(buffer.vkBuffer, sequence == 1);
        record(sequence - 1);
        guard_config("ending Vulkan Video commands", vkEndCommandBuffer(cmd));
    }

    std::vector<uint8_t> encode(IBuffer& buffer, ISemaphore& ready, uint64_t sequence) override {
        if (sequence != 1) commands(buffer, sequence);
        VkTimelineSemaphoreSubmitInfo timeline{VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO, nullptr, 1, &sequence};
        VkPipelineStageFlags wait = VK_PIPELINE_STAGE_TRANSFER_BIT;
        VkSubmitInfo submit{VK_STRUCTURE_TYPE_SUBMIT_INFO, &timeline, 1, &ready.vkSemaphore, &wait, 1, &cmd};
        guard_config("resetting video fence", vkResetFences(device, 1, &fence));
        {
            std::lock_guard lock(gpu.queueMutex);
            guard_config("submitting video commands", vkQueueSubmit(gpu.videoQueue, 1, &submit, fence));
        }
        guard_config("waiting for encoder", vkWaitForFences(device, 1, &fence, VK_TRUE, UINT64_MAX));
        struct { uint32_t offset, bytes; VkQueryResultStatusKHR status; } result{};
        guard_config("reading video feedback", vkGetQueryPoolResults(device, query, 0, 1,
            sizeof(result), &result, sizeof(result), VK_QUERY_RESULT_WITH_STATUS_BIT_KHR | VK_QUERY_RESULT_WAIT_BIT));
        if (result.status != VK_QUERY_RESULT_STATUS_COMPLETE_KHR || !result.bytes ||
            VkDeviceSize(result.offset) + result.bytes > capacity)
            throw std::runtime_error("Vulkan Video failed to encode frame " + std::to_string(sequence));
        guard_config("reading H.264 bitstream", vmaInvalidateAllocation(allocator, outputMemory, result.offset, result.bytes));
        std::vector<uint8_t> packet;
        if (sequence == 1) packet = headers;
        packet.insert(packet.end(), mapped + result.offset, mapped + result.offset + result.bytes);
        return packet;
    }
};
} // namespace
#endif

std::unique_ptr<Encoder> vulkan(IVulkanDevice& gpu, VkExtent2D size, VideoSettings settings) {
#if defined(VK_KHR_video_encode_h264)
    if (gpu.videoQueue) {
        auto backend = std::make_unique<Hardware>(gpu, size, settings);
        backend->initialize(size);
        return backend;
    }
#endif
    throw std::runtime_error("Vulkan Video H.264 encode queue unavailable");
}
} // namespace hotfish::video
