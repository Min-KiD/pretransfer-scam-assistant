"""Login for the public test (U1): customers user1..user3, staff admin, one shared password.

DEMO_PASSWORD (the password) and SESSION_SECRET (the key that signs the login cookie, HMAC-SHA256) come from the
environment or .env (core.llm.env_value); the app does not start without them (app.main's lifespan). Neither is ever
returned or logged. The cookie holds the user name and its expiry, signed; a changed name or expiry fails the check.

Kept simple for the demo, and not how production would do it: the server keeps no login list, so logging out
(GET /logout, a link on the pages) only deletes the cookie in that browser; a copied cookie stays valid until its
expiry (LIFETIME), and the only way to end every login at once is a new SESSION_SECRET. Logout is a GET, so another
site could log a visitor out; it cannot do anything else in their name (the cookie is SameSite=Lax and every change
is a POST).
"""
from __future__ import annotations

import hashlib
import hmac
import threading
import time
from collections import defaultdict, deque

from fastapi import Depends, HTTPException, Request

from core.llm import env_value

ACCOUNTS = {"user1": "khach", "user2": "khach", "user3": "khach", "admin": "nhan_vien"}  # role by name
SETTINGS = ("DEMO_PASSWORD", "SESSION_SECRET")
COOKIE = "dang_nhap"
LIFETIME = 14 * 86400  # seconds
FAILS_PER_IP, FAIL_WINDOW = 10, 600  # failed logins per IP per 10 minutes, then every login waits
WRONG_TEXT = "Sai tên đăng nhập hoặc mật khẩu."
FAIL_TEXT = "Bạn đã nhập sai nhiều lần. Bạn thử lại sau 10 phút nhé."
LOGIN_TEXT = "Bạn cần đăng nhập."
STAFF_TEXT = "Trang này chỉ dành cho nhân viên."

FAILS: dict[str, deque] = defaultdict(deque)  # IP -> times of failed logins, in memory: a restart forgets them
_fail_lock = threading.Lock()


def missing_settings() -> list[str]:
    return [n for n in SETTINGS if not env_value(n)]


def _sign(payload: str) -> str:
    return hmac.new(env_value("SESSION_SECRET").encode(), payload.encode(), hashlib.sha256).hexdigest()


def cookie_value(ten: str) -> str:
    payload = f"{ten}.{int(time.time() + LIFETIME)}"
    return f"{payload}.{_sign(payload)}"


def user_of(request: Request) -> dict | None:
    """The logged-in user of this request, or None (no cookie, a bad signature, expired)."""
    ten, _, rest = request.cookies.get(COOKIE, "").partition(".")
    exp, _, sig = rest.partition(".")
    if ten not in ACCOUNTS or not exp.isdigit() or not env_value("SESSION_SECRET"):
        return None
    if not hmac.compare_digest(sig, _sign(f"{ten}.{exp}")) or int(exp) < time.time():
        return None
    return {"ten": ten, "vai": ACCOUNTS[ten]}


def current_user(request: Request) -> dict:
    """The dependency of every customer route: {"ten": "user1", "vai": "khach" | "nhan_vien"}; 401 when logged out."""
    user = user_of(request)
    if user is None:
        raise HTTPException(401, LOGIN_TEXT)
    return user


def staff_user(user: dict = Depends(current_user)) -> dict:
    """The dependency of every staff route: admin only, 403 for a customer."""
    if user["vai"] != "nhan_vien":
        raise HTTPException(403, STAFF_TEXT)
    return user


def log_in(ten: str, mat_khau: str, ip: str) -> dict:
    """The user for a right name and password; 429 after FAILS_PER_IP failures from this IP in FAIL_WINDOW (then the
    right password waits too), else 401."""
    now = time.time()
    with _fail_lock:
        if len(FAILS) > 10000:  # drop IPs with no failure in the window
            for k in [k for k, q in FAILS.items() if not q or q[-1] <= now - FAIL_WINDOW]:
                del FAILS[k]
        q = FAILS[ip]
        while q and q[0] <= now - FAIL_WINDOW:
            q.popleft()
        if len(q) >= FAILS_PER_IP:
            raise HTTPException(429, FAIL_TEXT)
        ten = ten.strip().lower()
        if ten in ACCOUNTS and hmac.compare_digest(mat_khau.encode(), env_value("DEMO_PASSWORD").encode()):
            return {"ten": ten, "vai": ACCOUNTS[ten]}
        q.append(now)
    raise HTTPException(401, WRONG_TEXT)
