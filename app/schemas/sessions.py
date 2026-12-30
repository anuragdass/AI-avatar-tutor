from datetime import datetime

from pydantic import BaseModel

from app.core.config import TutorMode


class TutorModeRead(BaseModel):
    mode: TutorMode
    provider: str
    available: bool


class TutorSessionCreate(BaseModel):
    mode: TutorMode


class TutorSession(BaseModel):
    mode: TutorMode
    provider: str
    token: str
    expires_at: datetime
