from typing import Annotated
from uuid import UUID

from pydantic import AfterValidator, BaseModel, ConfigDict, EmailStr, Field

Email = Annotated[EmailStr, AfterValidator(str.lower)]
NewPassword = Annotated[str, Field(min_length=12, max_length=128)]


class EmailRequest(BaseModel):
    email: Email


class RegisterRequest(EmailRequest):
    password: NewPassword


class LoginRequest(EmailRequest):
    password: str = Field(min_length=1, max_length=128)


class PasswordRequest(BaseModel):
    password: str = Field(min_length=1, max_length=128)


class TokenRequest(BaseModel):
    token: str = Field(min_length=1, max_length=128)


class ResetPasswordRequest(TokenRequest):
    password: NewPassword


class UserRead(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: UUID
    email: str


class MessageResponse(BaseModel):
    message: str
