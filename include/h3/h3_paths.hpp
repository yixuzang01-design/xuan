#pragma once

#include "r9700/paths.hpp"

#include <cstdlib>
#include <filesystem>
#include <string>

namespace r9700::models::h3 {

inline std::string default_models_dir() {
    if (const char* env = std::getenv("H3_MODELS_DIR"); env && env[0] != '\0') {
        return std::string(env);
    }
    return r9700::default_models_dir();
}

inline std::string default_tokenizer_dir() {
    if (const char* env = std::getenv("H3_TOKENIZER_DIR"); env && env[0] != '\0') {
        return std::string(env);
    }
    if (const char* mdir = std::getenv("H3_MODELS_DIR"); mdir && mdir[0] != '\0') {
        std::error_code ec;
        const auto cand = std::filesystem::path(mdir).parent_path() / "comfy" / "text_encoders" / "qwen25_tokenizer";
        if (std::filesystem::exists(cand, ec)) {
            return cand.string();
        }
    }
    if (const char* home = std::getenv("HOME"); home && home[0] != '\0') {
        return (std::filesystem::path(home) / "ComfyUI" / "comfy" / "text_encoders" / "qwen25_tokenizer").string();
    }
    return "./tokenizer/qwen25_tokenizer";
}

inline std::filesystem::path default_cache_dir(const char* subdir = "") {
    auto append_sub = [&](const std::filesystem::path& root) {
        if (subdir && subdir[0] != '\0') {
            return root / subdir;
        }
        return root;
    };
    if (const char* env = std::getenv("H3_CACHE_DIR"); env && env[0] != '\0') {
        return append_sub(std::filesystem::path(env));
    }
    return r9700::default_cache_dir(subdir);
}

inline std::filesystem::path default_scratch_dir(const char* subdir = "r9700_h3_scratch") {
    auto append_sub = [&](const std::filesystem::path& root) {
        if (subdir && subdir[0] != '\0') {
            return root / subdir;
        }
        return root;
    };
    if (const char* scratch = std::getenv("H3_SCRATCH_DIR"); scratch && scratch[0] != '\0') {
        return append_sub(std::filesystem::path(scratch));
    }
    return r9700::default_scratch_dir(subdir);
}

inline std::string default_input_dir() {
    if (const char* env = std::getenv("H3_INPUT_DIR"); env && env[0] != '\0') {
        return std::string(env);
    }
    if (const char* mdir = std::getenv("H3_MODELS_DIR"); mdir && mdir[0] != '\0') {
        return (std::filesystem::path(mdir).parent_path() / "input").string();
    }
    return r9700::default_input_dir();
}

inline std::string default_python_exe() {
    if (const char* env = std::getenv("H3_PYTHON"); env && env[0] != '\0') {
        return std::string(env);
    }
    return r9700::default_python_exe();
}

} // namespace r9700::models::h3
