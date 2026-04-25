from dotenv import load_dotenv
from pathlib import Path

ROOT_DIR = Path(__file__).parent
load_dotenv(ROOT_DIR / ".env")

import os
import uuid
import math
import logging
from datetime import datetime, timezone, timedelta
from typing import Optional, List

import bcrypt
import jwt
from fastapi import FastAPI, APIRouter, HTTPException, Depends, Request
from starlette.middleware.cors import CORSMiddleware
from motor.motor_asyncio import AsyncIOMotorClient
from pydantic import BaseModel, Field, EmailStr


# -------------------- Config --------------------
JWT_ALGORITHM = "HS256"
ACCESS_TOKEN_EXPIRE_DAYS = 30  # long-lived for mobile

mongo_url = os.environ["MONGO_URL"]
db_name = os.environ["DB_NAME"]
client = AsyncIOMotorClient(mongo_url)
db = client[db_name]

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("catercrew")


# -------------------- Models --------------------
class RegisterRequest(BaseModel):
    email: EmailStr
    password: str = Field(min_length=6)
    name: str
    phone: str
    role: str  # "manager" | "worker"
    company_name: Optional[str] = None


class LoginRequest(BaseModel):
    email: EmailStr
    password: str


class UserOut(BaseModel):
    id: str
    email: str
    name: str
    phone: str
    role: str
    company_name: Optional[str] = None
    created_at: datetime


class AuthResponse(BaseModel):
    token: str
    user: UserOut


class JobCreateRequest(BaseModel):
    title: str
    description: str
    event_date: str  # ISO date string
    location_name: str
    latitude: float
    longitude: float
    workers_needed: int = Field(ge=1)
    pay_per_worker: float = Field(ge=0)


class JobOut(BaseModel):
    id: str
    manager_id: str
    manager_name: str
    manager_phone: str
    manager_company: Optional[str] = None
    title: str
    description: str
    event_date: str
    location_name: str
    latitude: float
    longitude: float
    workers_needed: int
    pay_per_worker: float
    created_at: datetime
    distance_km: Optional[float] = None


# -------------------- Helpers --------------------
def hash_password(password: str) -> str:
    salt = bcrypt.gensalt()
    return bcrypt.hashpw(password.encode("utf-8"), salt).decode("utf-8")


def verify_password(plain: str, hashed: str) -> bool:
    return bcrypt.checkpw(plain.encode("utf-8"), hashed.encode("utf-8"))


def create_access_token(user_id: str, email: str) -> str:
    payload = {
        "sub": user_id,
        "email": email,
        "exp": datetime.now(timezone.utc) + timedelta(days=ACCESS_TOKEN_EXPIRE_DAYS),
        "type": "access",
    }
    return jwt.encode(payload, os.environ["JWT_SECRET"], algorithm=JWT_ALGORITHM)


def user_doc_to_out(doc: dict) -> UserOut:
    return UserOut(
        id=doc["id"],
        email=doc["email"],
        name=doc["name"],
        phone=doc["phone"],
        role=doc["role"],
        company_name=doc.get("company_name"),
        created_at=doc["created_at"],
    )


async def get_current_user(request: Request) -> dict:
    auth_header = request.headers.get("Authorization", "")
    if not auth_header.startswith("Bearer "):
        raise HTTPException(status_code=401, detail="Not authenticated")
    token = auth_header[7:]
    try:
        payload = jwt.decode(token, os.environ["JWT_SECRET"], algorithms=[JWT_ALGORITHM])
        if payload.get("type") != "access":
            raise HTTPException(status_code=401, detail="Invalid token type")
        user = await db.users.find_one({"id": payload["sub"]}, {"_id": 0})
        if not user:
            raise HTTPException(status_code=401, detail="User not found")
        return user
    except jwt.ExpiredSignatureError:
        raise HTTPException(status_code=401, detail="Token expired")
    except jwt.InvalidTokenError:
        raise HTTPException(status_code=401, detail="Invalid token")


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    R = 6371.0
    phi1 = math.radians(lat1)
    phi2 = math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlambda = math.radians(lon2 - lon1)
    a = math.sin(dphi / 2) ** 2 + math.cos(phi1) * math.cos(phi2) * math.sin(dlambda / 2) ** 2
    c = 2 * math.atan2(math.sqrt(a), math.sqrt(1 - a))
    return R * c


# -------------------- App --------------------
app = FastAPI(title="CaterCrew API")
api_router = APIRouter(prefix="/api")


@api_router.get("/")
async def root():
    return {"message": "CaterCrew API is running"}


# -------------------- Auth Routes --------------------
@api_router.post("/auth/register", response_model=AuthResponse)
async def register(body: RegisterRequest):
    if body.role not in ("manager", "worker"):
        raise HTTPException(status_code=400, detail="Role must be 'manager' or 'worker'")
    email = body.email.lower().strip()
    existing = await db.users.find_one({"email": email})
    if existing:
        raise HTTPException(status_code=400, detail="Email already registered")
    user_id = str(uuid.uuid4())
    doc = {
        "id": user_id,
        "email": email,
        "password_hash": hash_password(body.password),
        "name": body.name.strip(),
        "phone": body.phone.strip(),
        "role": body.role,
        "company_name": (body.company_name or "").strip() or None,
        "created_at": datetime.now(timezone.utc),
    }
    await db.users.insert_one(doc)
    token = create_access_token(user_id, email)
    return AuthResponse(token=token, user=user_doc_to_out(doc))


@api_router.post("/auth/login", response_model=AuthResponse)
async def login(body: LoginRequest):
    email = body.email.lower().strip()
    user = await db.users.find_one({"email": email})
    if not user or not verify_password(body.password, user["password_hash"]):
        raise HTTPException(status_code=401, detail="Invalid email or password")
    token = create_access_token(user["id"], email)
    return AuthResponse(token=token, user=user_doc_to_out(user))


@api_router.get("/auth/me", response_model=UserOut)
async def me(current=Depends(get_current_user)):
    return user_doc_to_out(current)


# -------------------- Job Routes --------------------
@api_router.post("/jobs", response_model=JobOut)
async def create_job(body: JobCreateRequest, current=Depends(get_current_user)):
    if current["role"] != "manager":
        raise HTTPException(status_code=403, detail="Only managers can post jobs")
    job_id = str(uuid.uuid4())
    doc = {
        "id": job_id,
        "manager_id": current["id"],
        "manager_name": current["name"],
        "manager_phone": current["phone"],
        "manager_company": current.get("company_name"),
        "title": body.title.strip(),
        "description": body.description.strip(),
        "event_date": body.event_date,
        "location_name": body.location_name.strip(),
        "latitude": body.latitude,
        "longitude": body.longitude,
        "workers_needed": body.workers_needed,
        "pay_per_worker": body.pay_per_worker,
        "created_at": datetime.now(timezone.utc),
    }
    await db.jobs.insert_one(doc)
    doc.pop("_id", None)
    return JobOut(**doc)


@api_router.get("/jobs/nearby", response_model=List[JobOut])
async def nearby_jobs(lat: float, lng: float, radius_km: float = 100.0, current=Depends(get_current_user)):
    cursor = db.jobs.find({}, {"_id": 0}).sort("created_at", -1)
    results: List[JobOut] = []
    async for j in cursor:
        d = haversine_km(lat, lng, j["latitude"], j["longitude"])
        if d <= radius_km:
            j["distance_km"] = round(d, 2)
            results.append(JobOut(**j))
    results.sort(key=lambda x: x.distance_km or 0)
    return results


@api_router.get("/jobs/mine", response_model=List[JobOut])
async def my_jobs(current=Depends(get_current_user)):
    if current["role"] != "manager":
        raise HTTPException(status_code=403, detail="Only managers have posted jobs")
    cursor = db.jobs.find({"manager_id": current["id"]}, {"_id": 0}).sort("created_at", -1)
    items: List[JobOut] = []
    async for j in cursor:
        items.append(JobOut(**j))
    return items


@api_router.get("/jobs/{job_id}", response_model=JobOut)
async def get_job(job_id: str, current=Depends(get_current_user)):
    j = await db.jobs.find_one({"id": job_id}, {"_id": 0})
    if not j:
        raise HTTPException(status_code=404, detail="Job not found")
    return JobOut(**j)


@api_router.delete("/jobs/{job_id}")
async def delete_job(job_id: str, current=Depends(get_current_user)):
    j = await db.jobs.find_one({"id": job_id})
    if not j:
        raise HTTPException(status_code=404, detail="Job not found")
    if j["manager_id"] != current["id"]:
        raise HTTPException(status_code=403, detail="You can only delete your own jobs")
    await db.jobs.delete_one({"id": job_id})
    return {"ok": True}


# -------------------- Wire up --------------------
app.include_router(api_router)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.on_event("startup")
async def on_startup():
    await db.users.create_index("email", unique=True)
    await db.users.create_index("id", unique=True)
    await db.jobs.create_index("id", unique=True)
    await db.jobs.create_index("manager_id")


@app.on_event("shutdown")
async def on_shutdown():
    client.close()
