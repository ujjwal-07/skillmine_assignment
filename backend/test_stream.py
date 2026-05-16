import asyncio
import httpx
import json

async def main():
    with open("out.jsonl", "w", encoding="utf-8") as f:
        async with httpx.AsyncClient(timeout=60.0) as client:
            response = await client.post(
                "http://localhost:8000/chat/stream",
                json={
                    "query": "What is transformer architecture?",
                    "use_web_search": True,
                    "document_ids": []
                }
            )
            async for line in response.aiter_lines():
                if line.startswith("data: "):
                    data = line[6:].strip()
                    if not data or data == "[DONE]":
                        continue
                    f.write(data + "\n")
                    f.flush()

asyncio.run(main())
