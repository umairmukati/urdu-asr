# Browser demo

Live at https://umairmukati.github.io/urdu-asr/.

A static page that runs the Urdu FastConformer and GigaAM models in the visitor's browser, with
[transcribe.cpp](https://github.com/handy-computer/transcribe.cpp) (the engine of the Handy app)
compiled to WebAssembly. It runs on one thread, so it needs no special server headers and works on
GitHub Pages. No audio leaves the device.

- `index.html`, `worker.js`: the page; the worker downloads a model from Hugging Face once, keeps it
  in the browser cache and transcribes.
- `transcribe.js`, `transcribe.wasm`: transcribe.cpp 0.5.2 with `wrapper.cpp`, built with Emscripten.
  Their third-party licences are in [THIRD-PARTY-LICENSES.md](THIRD-PARTY-LICENSES.md).

Speed in a browser on one thread of an AMD Ryzen 9 9950X3D, for a 12-second clip: FastConformer
4.0 s (3 times faster than real time), GigaAM 15.4 s (a little slower than real time). The
Whisper model is too large and slow for a browser (22 times slower than real time), so the page
leaves it out.

Checked against the desktop engine on 40 FLEURS clips: FastConformer gave the same text on 36 of
them and GigaAM on 37; WER is within 0.3 points (FastConformer 20.2 against 20.5, GigaAM 17.4
against 17.3).

## Build

```bash
git clone https://github.com/handy-computer/transcribe.cpp && git -C transcribe.cpp checkout v0.5.2
P="-ffile-prefix-map=$PWD/transcribe.cpp=transcribe.cpp -fmacro-prefix-map=$PWD/transcribe.cpp=transcribe.cpp"
emcmake cmake -S transcribe.cpp -B build -DCMAKE_BUILD_TYPE=Release -DTRANSCRIBE_BUILD_TESTS=OFF \
    -DTRANSCRIBE_BUILD_EXAMPLES=OFF -DGGML_NATIVE=OFF -DGGML_OPENMP=OFF \
    -DEMSCRIPTEN_SYSTEM_PROCESSOR=wasm32 \
    -DCMAKE_C_FLAGS="-msimd128 $P" -DCMAKE_CXX_FLAGS="-msimd128 $P"
cmake --build build -j 8
em++ -O3 -msimd128 $P wrapper.cpp build/src/libtranscribe.a build/ggml/src/libggml.a \
    build/ggml/src/libggml-cpu.a build/ggml/src/libggml-base.a -I transcribe.cpp/include \
    -o transcribe.js -sMODULARIZE=1 -sEXPORT_NAME=createTranscribe -sENVIRONMENT=web,worker,node \
    -sALLOW_MEMORY_GROWTH=1 -sMAXIMUM_MEMORY=4GB -sEXPORTED_FUNCTIONS=_tc_load,_tc_run,_malloc,_free \
    -sEXPORTED_RUNTIME_METHODS=FS,ccall,cwrap,HEAPF32,UTF8ToString,stringToUTF8 -sFORCE_FILESYSTEM=1 \
    -sSTACK_SIZE=8MB
```

`-DEMSCRIPTEN_SYSTEM_PROCESSOR=wasm32` is required: Emscripten reports the processor as `x86`, and
ggml then leaves out its WebAssembly SIMD kernels (`ggml-cpu/arch/wasm/quants.c`) and falls back to
generic C, which made transcription about 2.5 to 3 times slower in Chrome. The configure step must
print `Wasm detected`, not `Unknown CPU architecture`. `$PWD` must be a real path with no symlinks
or `..`, or the prefix maps do not match and the build path ends up inside the binary.

## Try a change locally

Put the two GGUF files in `models/` (git-ignored) under the names the page expects
(`urdu-fastconformer-Q8_0.gguf`, `urdu-gigaam-Q8_0.gguf`), run `python3 -m http.server 8000` in
this folder and open `http://localhost:8000/?local=1`. Without `?local=1` the page downloads the
models from Hugging Face.
