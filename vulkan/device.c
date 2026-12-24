/* Minimal compute host for the single-threaded Vulkan CLI. A device, queue
 * and pipeline live for one command. Each dispatch owns its buffer storage. */
#include <vulkan/vulkan.h>
#include <stdio.h>
#include <string.h>
#include "kernel.generated.h"

static struct {
    VkInstance instance;
    VkPhysicalDevice physical;
    VkDevice device;
    VkQueue queue;
    VkDescriptorSetLayout layout;
    VkPipelineLayout pipeline_layout;
    VkPipeline pipeline;
    VkCommandPool commands;
    VkDescriptorPool descriptors;
    VkDescriptorSet set;
    uint32_t calls;
} vk;

#define TRY(expr) do { VkResult result = (expr); if (result != VK_SUCCESS) return result; } while (0)

static VkResult open_device(void) {
    VkInstanceCreateInfo ci = {.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
    TRY(vkCreateInstance(&ci, NULL, &vk.instance));
    uint32_t count = 16, family = UINT32_MAX;
    VkPhysicalDevice devices[16];
    TRY(vkEnumeratePhysicalDevices(vk.instance, &count, devices));
    /* Prefer a physical GPU over a software device when both are present. */
    for (int pass = 0; pass < 2 && !vk.physical; ++pass) {
        for (uint32_t j = 0; j < count && !vk.physical; ++j) {
            VkPhysicalDeviceProperties props;
            vkGetPhysicalDeviceProperties(devices[j], &props);
            if (!pass && props.deviceType == VK_PHYSICAL_DEVICE_TYPE_CPU) continue;
            uint32_t n = 64;
            VkQueueFamilyProperties queues[64];
            vkGetPhysicalDeviceQueueFamilyProperties(devices[j], &n, queues);
            for (uint32_t i = 0; i < n; ++i) {
                if (queues[i].queueFlags & VK_QUEUE_COMPUTE_BIT) {
                    vk.physical = devices[j];
                    family = i;
                    fprintf(stderr, "Vulkan device %s\n", props.deviceName);
                    break;
                }
            }
        }
    }
    if (!vk.physical) return VK_ERROR_INITIALIZATION_FAILED;
    const float priority = 1.0f;
    VkDeviceQueueCreateInfo queue = {
        .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO, .queueFamilyIndex = family,
        .queueCount = 1, .pQueuePriorities = &priority,
    };
    VkDeviceCreateInfo device = {
        .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO, .queueCreateInfoCount = 1, .pQueueCreateInfos = &queue,
    };
    TRY(vkCreateDevice(vk.physical, &device, NULL, &vk.device));
    vkGetDeviceQueue(vk.device, family, 0, &vk.queue);
    VkCommandPoolCreateInfo commands = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO, .queueFamilyIndex = family,
    };
    TRY(vkCreateCommandPool(vk.device, &commands, NULL, &vk.commands));
    VkDescriptorSetLayoutBinding bindings[4];
    for (uint32_t j = 0; j < 4; ++j) {
        bindings[j] = (VkDescriptorSetLayoutBinding){
            .binding = j, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
            .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
        };
    }
    VkDescriptorSetLayoutCreateInfo layout = {
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, .bindingCount = 4, .pBindings = bindings,
    };
    TRY(vkCreateDescriptorSetLayout(vk.device, &layout, NULL, &vk.layout));
    VkDescriptorPoolSize size = {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 4};
    VkDescriptorPoolCreateInfo pool = {
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO, .maxSets = 1, .poolSizeCount = 1, .pPoolSizes = &size,
    };
    TRY(vkCreateDescriptorPool(vk.device, &pool, NULL, &vk.descriptors));
    VkDescriptorSetAllocateInfo alloc = {
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, .descriptorPool = vk.descriptors,
        .descriptorSetCount = 1, .pSetLayouts = &vk.layout,
    };
    TRY(vkAllocateDescriptorSets(vk.device, &alloc, &vk.set));
    VkPushConstantRange range = {VK_SHADER_STAGE_COMPUTE_BIT, 0, 18 * sizeof(uint32_t)};
    VkPipelineLayoutCreateInfo pipe_layout = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, .setLayoutCount = 1, .pSetLayouts = &vk.layout,
        .pushConstantRangeCount = 1, .pPushConstantRanges = &range,
    };
    TRY(vkCreatePipelineLayout(vk.device, &pipe_layout, NULL, &vk.pipeline_layout));
    VkShaderModuleCreateInfo module = {
        .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, .codeSize = sizeof(obb_shader), .pCode = obb_shader,
    };
    VkShaderModule shader;
    TRY(vkCreateShaderModule(vk.device, &module, NULL, &shader));
    VkComputePipelineCreateInfo pipeline = {
        .sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO, .layout = vk.pipeline_layout,
        .stage = {.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, .stage = VK_SHADER_STAGE_COMPUTE_BIT,
                  .module = shader, .pName = "main"},
    };
    VkResult result = vkCreateComputePipelines(vk.device, VK_NULL_HANDLE, 1, &pipeline, NULL, &vk.pipeline);
    vkDestroyShaderModule(vk.device, shader, NULL);
    return result;
}

typedef struct {
    VkBuffer buffer;
    VkDeviceMemory memory;
    void *host;
    VkDeviceSize size;
} Buffer;

static VkResult storage(Buffer *b, size_t bytes) {
    b->size = bytes;
    VkBufferCreateInfo info = {
        .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, .size = bytes, .usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
    };
    TRY(vkCreateBuffer(vk.device, &info, NULL, &b->buffer));
    VkMemoryRequirements req;
    VkPhysicalDeviceMemoryProperties props;
    vkGetBufferMemoryRequirements(vk.device, b->buffer, &req);
    vkGetPhysicalDeviceMemoryProperties(vk.physical, &props);
    VkMemoryPropertyFlags flags = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    for (uint32_t i = 0; i < props.memoryTypeCount; ++i) {
        if (!(req.memoryTypeBits & (1u << i)) || (props.memoryTypes[i].propertyFlags & flags) != flags) continue;
        VkMemoryAllocateInfo alloc = {
            .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, .allocationSize = req.size, .memoryTypeIndex = i,
        };
        TRY(vkAllocateMemory(vk.device, &alloc, NULL, &b->memory));
        TRY(vkBindBufferMemory(vk.device, b->buffer, b->memory, 0));
        return vkMapMemory(vk.device, b->memory, 0, bytes, 0, &b->host);
    }
    return VK_ERROR_FEATURE_NOT_PRESENT;
}

static VkResult submit(const uint32_t *params, Buffer *buffers, VkCommandBuffer *cmd) {
    VkDescriptorBufferInfo info[4];
    VkWriteDescriptorSet writes[4];
    for (uint32_t j = 0; j < 4; ++j) {
        info[j] = (VkDescriptorBufferInfo){buffers[j].buffer, 0, buffers[j].size};
        writes[j] = (VkWriteDescriptorSet){
            .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = vk.set, .dstBinding = j,
            .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo = &info[j],
        };
    }
    vkUpdateDescriptorSets(vk.device, 4, writes, 0, NULL);
    VkCommandBufferAllocateInfo alloc = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, .commandPool = vk.commands,
        .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY, .commandBufferCount = 1,
    };
    TRY(vkAllocateCommandBuffers(vk.device, &alloc, cmd));
    VkCommandBufferBeginInfo begin = {.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    TRY(vkBeginCommandBuffer(*cmd, &begin));
    vkCmdBindPipeline(*cmd, VK_PIPELINE_BIND_POINT_COMPUTE, vk.pipeline);
    vkCmdBindDescriptorSets(*cmd, VK_PIPELINE_BIND_POINT_COMPUTE, vk.pipeline_layout, 0, 1, &vk.set, 0, NULL);
    vkCmdPushConstants(*cmd, vk.pipeline_layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, 18 * sizeof(uint32_t), params);
    uint32_t groups = (params[1] + 127) / 128;
    uint32_t width = groups < 65535 ? groups : 65535;
    vkCmdDispatch(*cmd, width, (groups + width - 1) / width, 1);
    VkMemoryBarrier barrier = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER, .srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT,
        .dstAccessMask = VK_ACCESS_HOST_READ_BIT,
    };
    vkCmdPipelineBarrier(*cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_HOST_BIT,
                         0, 1, &barrier, 0, NULL, 0, NULL);
    TRY(vkEndCommandBuffer(*cmd));
    VkSubmitInfo submit = {
        .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO, .commandBufferCount = 1, .pCommandBuffers = cmd,
    };
    TRY(vkQueueSubmit(vk.queue, 1, &submit, VK_NULL_HANDLE));
    return vkQueueWaitIdle(vk.queue);
}

int32_t obb_vk_dispatch(const uint32_t *params, size_t np, const float *a, size_t na, const float *b,
                        size_t nb, const float *bias, size_t nc, float *y, size_t ny) {
    if (np != 18 || !ny || ny != params[1]) return VK_ERROR_INITIALIZATION_FAILED;
    if (!vk.device) TRY(open_device());
    Buffer buffers[4] = {0};
    const size_t count[] = {na, nb, nc, ny};
    const float *data[] = {a, b, bias};
    VkCommandBuffer cmd = VK_NULL_HANDLE;
    VkResult result;
    for (int j = 0; j < 4; ++j) {
        result = storage(&buffers[j], count[j] * sizeof(float));
        if (result != VK_SUCCESS) goto done;
        if (j < 3) memcpy(buffers[j].host, data[j], buffers[j].size);
    }
    result = submit(params, buffers, &cmd);
    if (result == VK_SUCCESS) {
        memcpy(y, buffers[3].host, buffers[3].size);
        ++vk.calls;
    }
done:
    if (cmd) vkFreeCommandBuffers(vk.device, vk.commands, 1, &cmd);
    for (int i = 0; i < 4; ++i) {
        if (buffers[i].host) vkUnmapMemory(vk.device, buffers[i].memory);
        vkDestroyBuffer(vk.device, buffers[i].buffer, NULL);
        vkFreeMemory(vk.device, buffers[i].memory, NULL);
    }
    return (int32_t)result;
}

void obb_vk_close(void) {
    if (vk.device) {
        vkDestroyPipeline(vk.device, vk.pipeline, NULL);
        vkDestroyPipelineLayout(vk.device, vk.pipeline_layout, NULL);
        vkDestroyDescriptorPool(vk.device, vk.descriptors, NULL);
        vkDestroyDescriptorSetLayout(vk.device, vk.layout, NULL);
        vkDestroyCommandPool(vk.device, vk.commands, NULL);
        vkDestroyDevice(vk.device, NULL);
    }
    if (vk.instance) vkDestroyInstance(vk.instance, NULL);
    if (vk.calls) fprintf(stderr, "Vulkan dispatches %u\n", vk.calls);
    memset(&vk, 0, sizeof(vk));
}
