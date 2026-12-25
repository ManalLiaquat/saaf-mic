# Saaf Mic

Removes background noise from your microphone live, on the Mac's Neural Engine, and passes the clean voice to Zoom, Meet, Teams or any other app. Nothing leaves the computer.

## Use it

1. Open **Saaf Mic** from Applications (a fresh build lands in `dist`) and allow microphone access.
2. Pick your microphone. "Send to" should say **BlackHole 2ch**.
3. In the meeting app, choose **BlackHole 2ch** as the microphone. Leave the speaker as it is.
4. Turn off the meeting app's own noise suppression, so the voice isn't processed twice.

"Record 5 s test" lets you compare the original and the cleaned sound. Closing the window keeps the app running in the menu bar.

Needs an Apple silicon Mac with macOS 15 or later and the free [BlackHole 2ch](https://existential.audio/blackhole/) virtual device.

## How it works

    microphone -> ring -> worker (real-time thread) -> ring -> BlackHole 2ch -> meeting app
                          to 48 kHz mono, 80 Hz low cut
                          960-point STFT every 10 ms
                          DeepFilterNet3 (Core ML, Neural Engine)
                          strength mix, inverse STFT

- Each Core ML call handles two 10 ms frames, with the recurrent state passed in and out. With one frame per call, Core ML keeps the network on the CPU; with two it uses the Neural Engine.
- The microphone and BlackHole have separate clocks. The output resamples by a tiny varying ratio so the delay stays constant.
- If the network ever fails on a frame, the original sound goes through instead of silence.

## Compared with Awaz Studio

[Awaz Studio](https://gfxmentor.com/awaz/) cleans recordings in the browser with RNNoise (WebAssembly, 480-sample frames at 48 kHz) and mixes the result with the original as `wet = 1 - (1 - strength)^2`, 85% by default. Saaf Mic is a separate implementation: it keeps the frame size, that strength curve and the 80 Hz low cut, uses the larger DeepFilterNet3 network, and works live. No Awaz code or artwork is used.

## Build

    scripts/build-app.sh          # needs only the Xcode command line tools

The converted model is in `Resources`. To convert it again, get `DeepFilterNet3.zip` from the DeepFilterNet repository, install `torch` and `coremltools`, and run `python model/convert.py model_120.ckpt.best Resources`.

`saaf-cli` runs the same engine from the terminal: `devices`, `file`, `bench` and `live`.
