from pydantic import BaseModel


class AskRequest(BaseModel):
    question: str


class AskResponse(BaseModel):
    answer: str
    context: list[str]


class IngestResponse(BaseModel):
    status: str
    documents_indexed: int
