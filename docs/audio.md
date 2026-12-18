# Local sound input

Select a microphone or open a local audio file in the audio controls. Microphone access starts only when requested. It needs browser permission and a secure origin such as your HTTPS Spiral host or localhost. The microphone connects only to the analysis tap. Only selected files play through the speakers. Stop releases the microphone, player and audio context. No samples are uploaded.

Enable audio color to modulate the current rendering, or enable the spectrogram independently. Switching profiles and changing softness leave the orbit history intact. The chart shows the last 45 seconds at 20 columns per second. Toggle notes to switch between 108 pitches and nine octave groups. The displayed note is the largest analysis bin and may be a harmonic.

| Profile | Emphasis | Default bass softness |
| --- | --- | ---: |
| Speech | Speech and formant range | 1.4 |
| Tonal music | Sustained pitches | 0.8 |
| Percussive music | Onsets and positive spectral flux | 1.8 |
| Bass / subsonic | Low notes with extra 6, 8.5, 12 and 17 Hz projections | 2.1 |

The **Pitch tolerance** control adjusts bass softness. Its range runs from zero to 3.5. Larger values blend a wider neighborhood of low-frequency bins. Microphone electronics and operating-system signal processing can attenuate subsonic frequencies.

## Analysis and display

The browser reproduces the 2.1.9 chirped Hann projections across MIDI 16 through 123. With AudioWorklet, each 50 ms mono packet is split at the desktop analysis boundaries. Octaves update at 20, 20, 20, 40, 40, 60, 80, 120 and 160 Hz. Visual levels are published together at 20 Hz. A separate worker calculates the envelopes if workers are permitted. Where a browser blocks inline audio worklets, snapshots from a Web Audio analyser approximate the same cadence. This fallback may repeat or skip samples if browser timers are delayed. The first packet uses a zero-filled history while longer windows warm up.

All eight desktop color modes use a five-number transform. For source RGB, compute the source gain times RGB plus the luminance gain times Rec. 709 luma, then add the tint vector times the largest RGB component. No audio state enters the orbit equations.

## Reference check

From the repository root run `node tests/audio.cjs`. The test feeds synthetic signals through the web analysis and a C++17 harness extracted from the included desktop source. It compares the envelopes and all eight pixel transforms. It also simulates local file playback, input isolation and device cleanup. No recording permission is requested by the test.
