import createCore from "./vox-core.mjs";

let engine;

async function loadEngine() {
    const [core, response] = await Promise.all([
        createCore(),
        fetch(new URL("./vox_corpus.bin", import.meta.url)),
    ]);
    if (!response.ok) throw new Error("Could not download the speech corpus.");

    const corpus = new Uint8Array(await response.arrayBuffer());
    const pointer = core._malloc(corpus.length);
    if (!pointer) throw new Error("Could not allocate memory for the speech corpus.");

    try {
        core.HEAPU8.set(corpus, pointer);
        const sampleRate = core._vox_load(pointer, corpus.length);
        if (!sampleRate) throw new Error(core.ccall("vox_error", "string"));
        return { core, sampleRate };
    } finally {
        core._free(pointer);
    }
}

self.onmessage = async ({ data: text }) => {
    try {
        engine ??= loadEngine().catch((error) => {
            engine = undefined;
            throw error;
        });
        const { core, sampleRate } = await engine;
        const count = core.ccall("vox_render", "number", ["string"], [text]);
        if (!count) throw new Error("Could not speak that text.");
        const offset = core._vox_samples() / Float32Array.BYTES_PER_ELEMENT;
        const samples = core.HEAPF32.slice(offset, offset + count);
        self.postMessage({ samples, sampleRate }, [samples.buffer]);
    } catch (error) {
        self.postMessage({ error: error.message || "Speech synthesis failed." });
    }
};
