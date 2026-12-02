---
orphan: true
---

# Qwen3-Omni D2

Qwen3-Omni D2 listens and speaks on the same audio timeline. SGLang-Omni serves a single conversation over `/v1/realtime`. One stage process owns the causal audio encoders, Thinker, Talker, CodePredictor and Code2Wav, their fixed KV caches and the delayed self-audio feedback. [Paper](https://arxiv.org/abs/2610.17124) · [Official implementation](https://github.com/penguinfish1688/D2-dialogue-to-duplex/tree/13ac442f013665a2b9cfd882c5966ccdeda3594a/qwen3-omni-D2)

## Install and launch

Install SGLang-Omni in its [CUDA environment](../get_started/installation.md). D2 runs inside the Omni environment with the PyTorch and Transformers versions Omni pins; no separate D2 package or second environment is needed. Inference uses BF16 and CUDA graphs over fixed KV caches. The weights take about 70 GB of GPU memory, so use one GPU with at least 96 GB. The captured expert kernels need a Hopper GPU such as an H200.

The pinned 80 ms release downloads the D2 adapter, distilled encoder and the Qwen3-Omni-30B-A3B-Instruct revision named in its manifest. Set `HF_HOME` to a cache with room for at least 73 GB. On an H200 with a warm cache, loading the model, merging the release and capturing the graphs takes about 45 s. The stage then replays about 10 s of silence through the audio encoder startup window, so the first conversation already runs in real time. A cold download can exceed the default 600 s startup stall limit, so raise `SGLANG_OMNI_STARTUP_TIMEOUT`.

```bash
D2_REV=0237f21b29d2a762750ddee08e37ec4fe8e00473
SGLANG_OMNI_STARTUP_TIMEOUT=1800 sgl-omni serve \
  --model-path "penguinfish1688/dialogue-to-duplex@${D2_REV}" \
  --enable-realtime --port 8000
curl --fail http://localhost:8000/v1/realtime/capabilities
```

This command starts D2 with Mandarin spoken replies. To select Mandarin explicitly, pass `--language=zh`. Use `--language=auto` to let the original checkpoint choose its response language. A pipeline YAML accepts the same top-level field (`language: zh` or `language: auto`). The setting applies to every conversation on that server.

In Mandarin mode, D2 uses a Mandarin system prompt. If the Thinker would start a reply with a Latin word, the stage selects its highest-scoring allowed token beginning with two Chinese characters. The Talker synthesizes that choice directly. The model controls listening, interruptions and the rest of the reply.

A local copy of the release containing `d2.json`, `encoder.safetensors` and `d2.safetensors` also works as `--model-path`. The stage consumes one 80 ms frame of 1,280 input samples per append. Only the 80 ms release is supported: the server refuses a manifest for another interval (160, 320, 640 or 1040 ms) at startup.

## Talk to the model

Run the realtime playground from the Omni checkout and open `http://localhost:8080`. Use headphones and keep the microphone running during the reply so D2 hears overlapping speech.

```bash
python playground/realtime/app.py --api-base http://localhost:8000 --port 8080
```

A WebSocket client sends mono 16 kHz little-endian PCM16 in `input_audio_buffer.append`. D2 returns mono 24 kHz PCM16 in `response.output_audio.delta`, including silence, and generated words in `response.output_audio_transcript.delta` for an audio grant. If D2 emits its learned interrupt token, the previous response ends with status `cancelled` and reason `interrupted`. Discard unplayed audio for that response and continue reading the stream. To end the session, send `sglang.input_audio.end`, wait for `sglang.input_audio.drained` and send `session.close`. [Native full-duplex protocol](../developer_reference/full_duplex_guide.md#native-full-duplex-protocol)

For a repeatable 80 ms session, use a 16 kHz mono PCM16 WAV containing a spoken question followed by several seconds of silence. The model advances only as input samples arrive. The recorder saves the request, event trace and protocol report to a new directory.

```bash
python -m benchmarks.eval.benchmark_duplex \
  --url ws://localhost:8000/v1/realtime --profile qwen3-omni-d2-80ms \
  --audio question-with-silence.wav --output d2-replay \
  --model penguinfish1688/dialogue-to-duplex --model-revision "$D2_REV" \
  --server-revision "$(git rev-parse HEAD)" --timeout 220
```

## Reference comparison

To reproduce a comparison, launch Omni with `--language=auto --duplex.factory.kv_budget 2048` so it uses the same prompt, decoding policy and KV budget as the official runtime. Then stop the Omni server to release its GPU and run the official implementation on the same input, revision, seed and trailing silence. It needs its own Python 3.12 environment because it pins PyTorch 2.11 and Transformers 5.13. It writes the waveform and a JSON file of per-frame events next to it.

```bash
git clone https://github.com/penguinfish1688/D2-dialogue-to-duplex.git
git -C D2-dialogue-to-duplex checkout 13ac442f013665a2b9cfd882c5966ccdeda3594a
uv venv --python 3.12 .venv-d2
uv pip install --python .venv-d2/bin/python \
  -c D2-dialogue-to-duplex/qwen3-omni-D2/configs/requirements.txt \
  './D2-dialogue-to-duplex[qwen]'
.venv-d2/bin/d2-qwen infer --model penguinfish1688/dialogue-to-duplex \
  --revision "$D2_REV" --seed 1337 --kv-budget 2048 --tail-seconds 0 \
  --input question-with-silence.wav --output d2-reference.wav
```

On one H200, a question asking for the sum of two and two (160,166 input samples including trailing silence, seed 1337) produced the reply on the same frames as the official runtime. Codec sampling makes the waveform depend on bit-level numerics, so the audio agrees exactly until the first sampled codec frame and differs afterwards. The times are wall-clock per 80 ms input frame after the startup warm-up.

| Checkpoint | Output frames | Output samples at 24 kHz | Reply | Token trace against the official runtime | Mean / p95 per frame |
| --- | ---: | ---: | --- | --- | --- |
| [80 ms](https://huggingface.co/penguinfish1688/dialogue-to-duplex/tree/0237f21b29d2a762750ddee08e37ec4fe8e00473) | 126 | 241,920 | "4" at frame 54 | Identical except a learned interrupt before the reply, at frame 9 instead of 8, where the two candidates differ by one BF16 step | 48.9 / 63.6 ms |

Repeating a conversation on one server reproduces it byte for byte. The stage restricts attention to the flash, memory-efficient and math kernels because cuDNN attention made identical conversations drift. After the encoder history fills, an 80 ms frame takes about 36 ms.

A second session on the same Mandarin-mode server replayed the user channel of the [public interruption example](https://d2-duplex-demo.github.io/assets/audio/qwen-interruption.wav). D2 answered the question about smartphones, cut itself off when the user spoke over the reply, and its next reply, starting at 9.84 s on the media timeline, discussed smartwatches. Mandarin mode steers only the opening word: in this run each reply began with Chinese words and continued in English.

## Session limits

The stage owns one model and one fixed KV allocation. Closing or disconnecting releases the conversation for the next client. `--duplex.factory.kv_budget` defaults to 6,912 Thinker tokens, including the system prompt. Each frame takes three tokens, so the default holds 2,281 frames (about 182 s) of history in Mandarin mode and 2,296 frames with `--language=auto`. `--duplex.factory.seed` defaults to 1337 and resets when each session opens. The server selects the prompt at startup and the checkpoint supplies the voice. Its interruption decision is driven by incoming audio.

A conversation has no length limit. When the history is full, the stage forgets its oldest frames and keeps the system prompt and the newest half, at most 1,125 frames (90 s), the memory the release trained with. D2 cannot recall what it has forgotten and may answer a question about it with a guess. A smaller budget remembers less and makes every frame faster, because each frame attends over the whole allocation.

On one H200, 10-minute recordings of one spoken question every 15 s, with synthetic voices and frames fed as fast as the stage took them, gave these results. A reply counts when it is the only reply to its question and contains the answer.

| `kv_budget` | History after a cut / when full | English replies | Mandarin replies | Mean / p95 per frame |
| ---: | --- | ---: | ---: | --- |
| 6,912 (default) | 90 s / 183 s | 35 of 35 | 24 of 32 | 54 / 67 ms |
| 2,048 | 27 s / 54 s | 35 of 35 | 19 of 32 | 37 / 51 ms |

Before any cut, the Mandarin recording had 12 of its first 16 replies right. A 30-minute English recording at a budget of 2,048 had 105 of 105 right, and one of its 22,500 frames took longer than 80 ms. Keeping all ten minutes instead, with a budget of 24,576, took 112 ms per frame, and from about five minutes on replies repeated earlier answers or stopped.
