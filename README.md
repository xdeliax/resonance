# RESONANCE
Sound given form.

FNMS Independent Technical Project | Delia Ivascu

## Concept
Resonance turns music into living, interactive art. From a minimalist, editorial launch screen, visitors search for a song and enter a fullscreen artwork inspired by its cover and sound. The visuals respond to the music and the visitor’s movements, creating an experience for a laptop or projected exhibition.

## Experience
Type a song into a chat-style search box, select the matching track, and enter its artwork. Song information and cover imagery load automatically; visitors do not upload files. The canvas combines minimal playback controls with camera-based movement tracking, allowing visitors to interact with and reshape the artwork through their gestures.

The initial prototype will feature a curated catalog of 10–20 songs with accompanying artwork, searchable directly from the launch screen. Custom model training may be explored as a future extension.

## AI and graphics
Pretrained MediaPipe models detect body or hand movements. Three.js graphics turn music, cover imagery and movement into flowing visual forms in real time. Model training is an optional, possible addition to this project, later on.

## Research question
How does running movement tracking locally versus on a remote server affect responsiveness, visual smoothness and network usage?

## Architectures
- Local: the laptop handles movement tracking and graphics.
- Remote: a server processes camera frames and returns movement coordinates; graphics remain on the laptop.

Local tracking avoids network delays but uses laptop resources. Remote tracking moves some computation elsewhere but adds communication delay. Build the local version first, then compare both.

## Stack
- React + TypeScript + Vite: launch screen and interface.
- Three.js + GLSL: live graphics.
- Web Audio API: audio analysis for the cleared demo tracks.
- MediaPipe: body or hand tracking.
- Python + FastAPI + WebSocket: remote tracking and communication.

## Resonance Study prototype
Resonance Study uses an artistic modal surface, not a calibrated metal-plate simulation. Thirty square modes follow the fixed-edge eigenfunctions of an ideal tensioned membrane; six additional radial modes create closed rings and deliberately use a different boundary assumption. Each mode has an explicit resonant frequency. Peaks from the live Web Audio spectrum and a cached, five-sample-per-second song profile excite nearby frequencies. Damped mode amplitudes form a nodal field; grains with momentum collect around its quiet contours and scatter on rhythmic attacks. The song profile also remembers recurring timbral sections. The cover supplies all pigments through salience-aware palette roles, including small-area accent colors. Open **Resonance / Tune** on the canvas to inspect detected peaks, active modes, and palette roles.

## Physical Plate experiment
The optional **Physical Plate** mode uses the analytical vibration modes of a 30 cm square, simply supported Kirchhoff–Love thin plate. Its default material values approximate acrylic; they are illustrative, not measurements of an object. The plate's size, thickness, and damping change its resonance frequencies and which nodal structures respond to detected spectral peaks. Modes at the same driving frequency interfere as complex phasors; the visual field displays their time-averaged vibration energy. The strongest coupled partials lead the visible structure so a busy recording does not fill every nodal gap. Pattern shape is normalized separately from loudness, keeping quiet passages legible while loudness still controls visual intensity. Grains drift toward quiet regions and scatter on attacks. Grain dynamics, cover-derived pigments, the partial selection, and visual response timing are artistic mappings, not a calibrated simulation of sand on a real plate. This also differs from Figura's free-edge plate model.

Open **Plate / Tune** to adjust size, thickness, damping, and audio influence, and to inspect detected peaks, active modes, and palette roles. Before audio plays, a labeled 108 Hz preview drive shows the mode at rest. The earlier **Resonance Study** remains selectable. An exact pre-experiment snapshot of the changed UI and renderer files is in `experiments/physical-plate-rollback/before.tar.gz`; no commit was made for this experiment.

## Evaluation
Compare both versions using the same recorded movement, music and visual settings across repeated runs. Measure response delay, rendering smoothness and network traffic.

