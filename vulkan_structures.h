/* SimWalk by Edouard Halbert
This work is licensed under a Creative Commons Attribution-NonCommercial-NoDerivatives 4.0 International License
http://creativecommons.org/licenses/by-nc-nd/4.0/ */

#pragma once

// 1. PROJECT
#include "vulkan_ubo.hpp"
#include "vulkan_buffer.hpp"

// 2. LIB
#include <vulkan/vulkan.h>
#include <glm/glm.hpp>
using namespace glm;

// 3. WIN
#include <memory>
using namespace std;

struct sMatrixUBO
{
    mat4            model;
    mat4            view;
    mat4            proj;
};
struct sMatrixColorUBO
{
    mat4            model;
    mat4            view;
    mat4            proj;
    vec4            color;
};
struct sViewUBO
{
    vec3            position;
    float           pad;
};
struct sPipeline_1   // For 1 frame in flight
{
    VkPipeline              pipeline        = nullptr;
    VkPipelineLayout        pipelineLayout  = nullptr;
    VkDescriptorSetLayout   descSetLayout   = nullptr;
    VkDescriptorPool        descPool        = nullptr;
    VkDescriptorSet         descSet         = nullptr;
    unique_ptr<VulkanUBO>   ubo;

    void destroy(VkDevice device)
    {
        if (descPool != VK_NULL_HANDLE) 
        {
            vkDestroyDescriptorPool(device, descPool, nullptr);
            descPool = VK_NULL_HANDLE;
        }
        descSet = VK_NULL_HANDLE;
        if (descSetLayout != VK_NULL_HANDLE)
        {
            vkDestroyDescriptorSetLayout(device, descSetLayout, nullptr);
            descSetLayout = VK_NULL_HANDLE;
        }
        if (pipelineLayout != VK_NULL_HANDLE) 
        {
            vkDestroyPipelineLayout(device, pipelineLayout, nullptr);
            pipelineLayout = VK_NULL_HANDLE;
        }
        if (pipeline != VK_NULL_HANDLE) 
        {
            vkDestroyPipeline(device, pipeline, nullptr);
            pipeline = VK_NULL_HANDLE;
        }
		ubo.reset();
        ubo = VK_NULL_HANDLE;
    }
};
struct sPipeline_x   // For x frames in flight
{
    VkPipeline                      pipeline        = nullptr;
    VkPipelineLayout                pipelineLayout  = nullptr;
    VkDescriptorSetLayout           descSetLayout   = nullptr;
    VkDescriptorPool                descPool        = nullptr;
    vector<VkDescriptorSet>         descSet;
    vector<unique_ptr<VulkanUBO>>   ubo;

    void destroy(VkDevice device)
    {
        if (descPool != VK_NULL_HANDLE)
        {
            vkDestroyDescriptorPool(device, descPool, nullptr);
            descPool = VK_NULL_HANDLE;
        }
        for (auto& ds : descSet)
            ds = VK_NULL_HANDLE;
        descSet.clear();
        if (descSetLayout != VK_NULL_HANDLE)
        {
            vkDestroyDescriptorSetLayout(device, descSetLayout, nullptr);
            descSetLayout = VK_NULL_HANDLE;
        }
        if (pipelineLayout != VK_NULL_HANDLE)
        {
            vkDestroyPipelineLayout(device, pipelineLayout, nullptr);
            pipelineLayout = VK_NULL_HANDLE;
        }
        if (pipeline != VK_NULL_HANDLE)
        {
            vkDestroyPipeline(device, pipeline, nullptr);
            pipeline = VK_NULL_HANDLE;
        }
        for (auto& u : ubo)
            u.reset();
        ubo.clear();
    }
};
struct sPipeline_x_2   // For x frames in flight with 2 pipelines (opaque + transparent)
{
    VkPipeline              pipelineOpaque      = nullptr;
    VkPipeline              pipelineTransparent = nullptr;
    VkPipelineLayout        pipelineLayout      = nullptr;
    VkDescriptorSetLayout   descSetLayout       = nullptr;
    VkDescriptorPool        descPool            = nullptr;
    vector<VkDescriptorSet> descSet;

    void destroy(VkDevice device)
    {
        if (descPool != VK_NULL_HANDLE)
        {
            vkDestroyDescriptorPool(device, descPool, nullptr);
            descPool = VK_NULL_HANDLE;
        }
        for (auto& ds : descSet)
            ds = VK_NULL_HANDLE;
        descSet.clear();
        if (descSetLayout != VK_NULL_HANDLE)
        {
            vkDestroyDescriptorSetLayout(device, descSetLayout, nullptr);
            descSetLayout = VK_NULL_HANDLE;
        }
        if (pipelineLayout != VK_NULL_HANDLE)
        {
            vkDestroyPipelineLayout(device, pipelineLayout, nullptr);
            pipelineLayout = VK_NULL_HANDLE;
        }
        if (pipelineOpaque != VK_NULL_HANDLE)
        {
            vkDestroyPipeline(device, pipelineOpaque, nullptr);
            pipelineOpaque = VK_NULL_HANDLE;
        }
        if (pipelineTransparent != VK_NULL_HANDLE)
        {
            vkDestroyPipeline(device, pipelineTransparent, nullptr);
            pipelineTransparent = VK_NULL_HANDLE;
        }
    }
};

extern class Model;
struct sBBox
{
    vec3 min;
    vec3 max;
};

