"""API keys with roles, and a per-client rate limit.

APP_API_KEYS="name:role:key,..."   roles: viewer < officer < admin
APP_ENV=production                 refuses to start without keys of 24+ characters
"""
import os
import secrets
import threading
import time
from dataclasses import dataclass

from fastapi import Header, HTTPException, Request

LEVEL = {"viewer": 1, "officer": 2, "admin": 3}


@dataclass(frozen=True)
class User:
    name: str
    role: str
    authenticated: bool = True


def keys() -> list:
    out = []
    for item in filter(None, (s.strip() for s in os.getenv("APP_API_KEYS", "").split(","))):
        parts = item.split(":", 2)
        if len(parts) != 3 or parts[1] not in LEVEL or not parts[0] or not parts[2]:
            raise RuntimeError("APP_API_KEYS entries must look like name:role:key")
        out.append((User(parts[0], parts[1]), parts[2]))
    return out


def check_config() -> None:
    configured = keys()
    if os.getenv("APP_ENV") == "production":
        if not configured:
            raise RuntimeError("APP_ENV=production requires APP_API_KEYS")
        if any(len(k) < 24 for _, k in configured):
            raise RuntimeError("Production API keys must be at least 24 characters")


class RateLimiter:
    def __init__(self):
        self.hits, self.lock = {}, threading.Lock()

    def allow(self, client: str, limit: int, window: float = 60.0) -> bool:
        now = time.monotonic()
        with self.lock:
            if len(self.hits) > 10000:
                self.hits = {k: v for k, v in self.hits.items() if now - v[0] < window}
            start, count = self.hits.get(client, (now, 0))
            if now - start >= window:
                start, count = now, 0
            self.hits[client] = (start, count + 1)
            return count < limit


limiter = RateLimiter()


def require(role: str):
    def dependency(request: Request, x_api_key: str = Header(default="")) -> User:
        client = request.client.host if request.client else "unknown"
        if not limiter.allow(client, int(os.getenv("RATE_LIMIT_PER_MIN", "120"))):
            raise HTTPException(429, "Too many requests", headers={"Retry-After": "60"})
        configured = keys()
        if not configured:
            if os.getenv("APP_ENV") == "production":
                raise HTTPException(503, "Server is not configured")
            return User("local-dev", "admin", authenticated=False)
        for user, key in configured:
            if secrets.compare_digest(x_api_key.encode(), key.encode()):
                if LEVEL[user.role] < LEVEL[role]:
                    raise HTTPException(403, f"Requires {role} role")
                return user
        raise HTTPException(401, "Invalid API key")
    return dependency
