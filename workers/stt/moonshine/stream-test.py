"""Stream a 16-bit mono WAV to the Moonshine server in real time and print events.

Usage: python stream-test.py file.wav [ws://host:1236] [api-key]
"""
import asyncio
import json
import sys
import time
import wave

import websockets


async def main(path: str, base: str, key: str) -> None:
    with wave.open(path, "rb") as w:
        assert w.getsampwidth() == 2 and w.getnchannels() == 1, "need 16-bit mono WAV"
        rate, pcm = w.getframerate(), w.readframes(w.getnframes())

    async with websockets.connect(f"{base}/v1/stream?rate={rate}&token={key}") as ws:
        print(await ws.recv())

        async def reader():
            async for msg in ws:
                print(msg)
                if json.loads(msg)["type"] == "done":
                    return

        task = asyncio.create_task(reader())
        chunk = rate // 10 * 2  # 100 ms
        started = time.monotonic()
        for i in range(0, len(pcm), chunk):
            await ws.send(pcm[i : i + chunk])
            await asyncio.sleep(max(0, started + (i + chunk) / 2 / rate - time.monotonic()))
        await ws.send("stop")
        await task


if __name__ == "__main__":
    asyncio.run(main(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else "ws://127.0.0.1:1236", sys.argv[3] if len(sys.argv) > 3 else ""))
