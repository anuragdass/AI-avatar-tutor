from pydantic import BaseModel


class ChatModelRead(BaseModel):
    id: str
    label: str


class ChatModelList(BaseModel):
    default: str
    models: list[ChatModelRead]
