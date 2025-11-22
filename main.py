import random

from fastapi import FastAPI
from pydantic import BaseModel
from requests import Response

import ai_client
import ai_model

ai_model.init_vertex_ai()
app = FastAPI()

from fastapi.middleware.cors import CORSMiddleware
# ... 기존 import ...

# ... app = FastAPI() 아래에 추가 ...
origins = [
    "http://localhost",  # 로컬 개발 환경
    "http://localhost:3000", # React 앱이 실행되는 포트
    # 필요한 경우 여기에 다른 출처를 추가합니다.
]

app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_credentials=True,
    allow_methods=["*"], # 모든 HTTP 메소드 허용
    allow_headers=["*"], # 모든 헤더 허용 (Content-Type 포함)
)

class RoleAssignConversation(BaseModel):
    conversation_text: str
    target_situation: str

class RoleRefineConversation(BaseModel):
    previous_json: str
    user_feedback: str

class Message(BaseModel):
    roomId: str
    username: str
    userId: str
    content: str


@app.post("/assign-roles")
def assign_roles(conversation: RoleAssignConversation):
    result = ai_model.assign_project_roles(conversation.conversation_text, conversation.target_situation)
    return result

@app.post("/refine_roles")
def resign_roles(conversation: RoleRefineConversation):
    result = ai_model.refine_roles( conversation.previous_json, conversation.user_feedback)
    return result

@app.post("/append")
def append(message: Message):
    if message.roomId in ai_client.AGENTS:
        for agent in ai_client.AGENTS[message.roomId]:
            agent.receive_message(f"{message.username}({message.userId})", message.content)
    else:
        agent1 = ai_client.Agent(name="김민준", character_sheet=ai_client.character_sheet_A, verbose=True)
        agent2 = ai_client.Agent(name="유서연", character_sheet=ai_client.character_sheet_B, verbose=True)
        agent3 = ai_client.Agent(name="정승원", character_sheet=ai_client.character_sheet_C, verbose=True)
        ai_client.AGENTS[message.roomId] = [agent1, agent2, agent3]
    return message

@app.post("/agent_response")
def agent_response(room_id: str):
    rand = random.randint(0, 2)
    agent = ai_client.AGENTS[room_id][rand]
    return {
        "agent_name": agent.name,
        "agent_response": agent.generate_response()
    }

