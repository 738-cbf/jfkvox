# JFK Vox

JFK Vox runs a C++ speech synthesis engine as WebAssembly in the browser and
plays its PCM output through Web Audio.
`docs/vox_corpus.bin` is the original packed audio and phonetic data.

To rebuild the web engine, activate Emscripten 4.0.23 and run
`./build-web.sh`. Serve the demo with `python3 -m http.server --directory docs`
and visit `http://localhost:8000`. GitHub Pages publishes `docs/` on `main`.

The original Windows DLL wrapper and corpus builder are in `src/`. The browser
build uses the checked-in corpus. Rebuilding the corpus requires the original WAV
recordings (`VOX_RECORDINGS_DIR`) and the Approach C lexicon module
(`VOX_APPROACH_C_DIR`).
