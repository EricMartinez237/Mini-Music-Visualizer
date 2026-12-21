# Mini Music Visualizer

A lightweight, object-oriented desktop music visualizer inspired by classic media players. 
It captures system audio in real-time (WASAPI loopback) and renders smooth visual effects driven 
by the music's frequency spectrum and beats. Originally inspired by the visualizers of classic media players.

Developed with Claude as a learning copilot to accelerate the DSP implementation; design, architectural decisions and code iterations remain my own work.


## Requirements

- Windows 10/11
- Python 3.10+


## Installation

```bash
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```


## Usage

1. Play music on your device (Spotify, Youtube...).
2. Run:

```bash
python main.py
```

## Modes

- Wave (default): a glowing wave with echoes and floating bubbles over a slowly drifting Frutiger Aero background of glass spheres.

- Circle: a pulsating circle with rotating radial bars, halos on every beat and a full spectrum analyzer along the bottom (bass on the left, treble on the right).

## Controls
| Key | Action |
| --- | --- |
| `Space` | Switch between modes |
| `F11` / `F` | Toggle fullscreen |
| `Esc` | Exit fullscreen |

## How does it work?

1. **Audio Capture**: opens a WASAPI loopback stream on the default output device to "listen" directly to system audio, without a microphone. Capture runs on its own thread and never blocks, so the app keeps running (and closes cleanly) when nothing is playing.

2. **Fast Fourier Transform (FFT)**: each block of 2048 samples is mixed to mono, multiplied by a Hann window (to reduce spectral leakage) and transformed with `numpy.fft.rfft`.

3. **Frequency analysis**:
   * Three broad bands drive the main shapes: bass (20–250 Hz), mids (250–2000 Hz) and treble (2–8 kHz), each normalized against an adaptive floor and ceiling so the visuals adjust to the volume automatically.
   * A 64-band spectrum, spaced logarithmically from 30 Hz to 16 kHz (the way we hear pitch), feeds the spectrum bars, with a per-octave tilt so the treble is visible too.
   * Beats are detected when the bass energy jumps above its recent average.

4. **Smoothing**:  values are smoothed at render rate with separate attack and release times (fast rise, slower fall), so movement stays fluid even though audio arrives at ~21 blocks per second.
   
5. **Rendering**: `pygame` draws each mode at 60 FPS with fading trails. The wave background is pre-rendered once with `numpy`; its spheres drift with sub-pixel precision using precomputed shifted versions, so the motion is smooth at almost no cost. Fullscreen renders at a low internal resolution matched to the monitor's aspect ratio and lets SDL scale it up. 
  

## Project structure

```
main.py                      Main loop: events, audio values, rendering
audio/audio_analyzer.py      Capture, FFT, bands, spectrum, beats, smoothing
renderers/base_renderer.py   Window/fullscreen, trails, shared events
renderers/wave/              Wave mode, bubbles and Frutiger Aero background
renderers/circle/            Circle mode, halos and spectrum bars
```
