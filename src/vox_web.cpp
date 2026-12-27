#include "vox_engine.h"

#include <cstdint>
#include <emscripten.h>
#include <string>
#include <vector>

namespace {
vox::VoxEngine engine;
std::vector<float> samples;
std::string error;

EM_JS(void, emit_trace, (int stage, size_t start, size_t end, int detail), {
    Module.onTrace(stage, start, end, detail);
});

void trace(vox::VoxEngine::TraceStage stage, size_t start, size_t end, int detail) {
    emit_trace(static_cast<int>(stage), start, end, detail);
}
}

extern "C" {

uint32_t vox_load(const uint8_t* corpus, size_t size) {
    return engine.load(corpus, size, error) ? engine.sampleRate() : 0;
}

size_t vox_render(const char* text) {
    return engine.synthesizeSamples(text, true, samples, error, trace) ? samples.size() : 0;
}

const float* vox_samples() {
    return samples.data();
}

const char* vox_error() {
    return error.c_str();
}

}
