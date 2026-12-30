from pydantic import BaseModel


class AvatarSession(BaseModel):
    session_token: str
