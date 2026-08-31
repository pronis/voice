# hai-voice

HAI OS voice: VAD → STT → core → streaming TTS with barge-in, file-transport testable (no audio hardware needed for tests), CPU-first. Blueprint slot 10; the core is just the chat-completions URL it talks to.

Part of HAI OS — OpenJarvis (fork: EvolveJarvis) is the core; this is a sidecar. Build-week rules: `nexus/docs/week/RULES.md`.
