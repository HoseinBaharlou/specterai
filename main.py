import os
import itertools
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import List, Optional
from g4f.client import Client
from g4f.Provider import Gemini, PollinationsAI, Blackbox

app = FastAPI(title="Free Distributed AI Gateway")
client = Client()

# --- خواندن کوکی‌ها از Environment Variables سرور ---
GEMINI_COOKIES = {
    "__Secure-1PSID": os.getenv("GEMINI_PSID", ""),
    "__Secure-1PSIDTS": os.getenv("GEMINI_PSIDTS", "")
}
GROK_COOKIES = {
    "auth_token": os.getenv("GROK_AUTH_TOKEN", ""),
    "ct0": os.getenv("GROK_CT0", "")
}

# --- تعریف ارائه‌دهنده‌ها برای توزیع بار ---
PROVIDERS = [
    {
        "name": "Gemini",
        "model": "gemini-1.5-flash",
        "provider": Gemini,
        "cookies": GEMINI_COOKIES
    },
    {
        "name": "Qwen",
        "model": "qwen-2.5-72b",
        "provider": PollinationsAI,
        "cookies": None
    },
    {
        "name": "Grok",
        "model": "grok-2",
        "provider": Blackbox,
        "cookies": GROK_COOKIES
    }
]

# شمارنده چرخشی برای Round-Robin
provider_cycle = itertools.cycle(range(len(PROVIDERS)))

class Message(BaseModel):
    role: str
    content: str

class ChatRequest(BaseModel):
    model: Optional[str] = "auto" # در حالت auto لود بالانسر فعال است
    messages: List[Message]

def execute_ai_call(target, formatted_messages):
    """تابع کمکی برای فراخوانی هر ارائه‌دهنده"""
    kwargs = {
        "model": target["model"],
        "messages": formatted_messages,
        "provider": target["provider"],
    }
    if target["cookies"] and any(target["cookies"].values()):
        kwargs["cookies"] = target["cookies"]
        
    response = client.chat.completions.create(**kwargs)
    return response.choices[0].message.content

@app.post("/v1/chat/completions")
async def chat_endpoint(request: ChatRequest):
    formatted_messages = [{"role": m.role, "content": m.content} for m in request.messages]
    
    # شروع از ایندکس بعدی بر اساس لود بالانسر
    start_index = next(provider_cycle)
    attempts = len(PROVIDERS)
    errors = []

    # حلقه Failover: اگر یکی قطع بود، خودکار می‌رود سراغ بعدی
    for i in range(attempts):
        current_idx = (start_index + i) % attempts
        target = PROVIDERS[current_idx]
        
        try:
            print(f"[LoadBalancer] هدایت درخواست به: {target['name']}")
            answer = execute_ai_call(target, formatted_messages)
            
            # خروجی استاندارد سازگار با تمام ابزارهای OpenAI
            return {
                "id": "chatcmpl-free",
                "object": "chat.completion",
                "model": target["name"].lower(),
                "choices": [{
                    "index": 0,
                    "message": {"role": "assistant", "content": answer},
                    "finish_reason": "stop"
                }],
                "usage": {"provider_used": target["name"]}
            }
        except Exception as e:
            print(f"[خطا در {target['name']}]: {str(e)} -> سوییچ به بعدی...")
            errors.append(f"{target['name']}: {str(e)}")
            continue

    # اگر تمام ارائه‌دهنده‌ها شکست خوردند
    raise HTTPException(status_code=500, detail=f"تمام ارائه‌دهنده‌ها ناموفق بودند. خطاها: {errors}")

@app.get("/")
def health():
    return {"status": "running", "load_balancer": "active"}