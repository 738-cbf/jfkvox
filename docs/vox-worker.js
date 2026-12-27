import createCore from "./vox-core.mjs";

let engine;

async function loadEngine() {
    self.postMessage({ type: "status", status: "Loading WebAssembly and vox_corpus.bin…" });
    const [core, response] = await Promise.all([
        createCore({
            onTrace(stage, start, end, detail) {
                self.postMessage({ type: "trace", stage, start, end, detail });
            },
        }),
        fetch(new URL("./vox_corpus.bin", import.meta.url)),
    ]);
    if (!response.ok) throw new Error("Could not download the speech corpus.");

    const corpus = new Uint8Array(await response.arrayBuffer());
    const pointer = core._malloc(corpus.length);
    if (!pointer) throw new Error("Could not allocate memory for the speech corpus.");

    try {
        self.postMessage({ type: "status", status: "Decoding tracks and indexing the corpus…" });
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
        self.postMessage({ type: "status", status: "Tokenizing with the corpus in memory…" });
        const count = core.ccall("vox_render", "number", ["string"], [text]);
        if (!count) throw new Error("Could not speak that text.");
        const offset = core._vox_samples() / Float32Array.BYTES_PER_ELEMENT;
        const samples = core.HEAPF32.slice(offset, offset + count);
        self.postMessage({ type: "audio", samples, sampleRate }, [samples.buffer]);
    } catch (error) {
        self.postMessage({ type: "error", error: error.message || "Speech synthesis failed." });
    }
};
