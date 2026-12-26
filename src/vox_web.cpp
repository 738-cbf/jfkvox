#include "vox_engine.h"

#include <cstdint>
#include <string>
#include <vector>

namespace {
vox::VoxEngine engine;
std::vector<float> samples;
std::string error;
}

extern "C" {

uint32_t vox_load(const uint8_t* corpus, size_t size) {
    return engine.load(corpus, size, error) ? engine.sampleRate() : 0;
}

size_t vox_render(const char* text) {
    return engine.synthesizeSamples(text, true, samples, error) ? samples.size() : 0;
}

const float* vox_samples() {
    return samples.data();
}

const char* vox_error() {
    return error.c_str();
}

}
