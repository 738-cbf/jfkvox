# JFK Vox

A GitHub Pages demo of the C++ speech engine from `738-cbf/mapedges-2` at
`529d3bb7b195284342c1fa65b59c819336ec169e`. The browser runs the engine as
WebAssembly in a worker and plays its PCM output through Web Audio.
`docs/vox_corpus.bin` is the original packed audio and phonetic data.

To rebuild the web engine, activate Emscripten 4.0.23 and run
`./build-web.sh`. Serve the demo with `python3 -m http.server --directory docs`
and visit `http://localhost:8000`. GitHub Pages publishes `docs/` on `main`.

The original Windows DLL wrapper and corpus builder are in `src/`. The browser
build uses the checked-in corpus. Rebuilding the corpus requires the original WAV
recordings (`VOX_RECORDINGS_DIR`) and the Approach C lexicon module
(`VOX_APPROACH_C_DIR`).
