import os
import vertexai
from vertexai.generative_models import GenerativeModel
from google.oauth2 import service_account

# =========================================================
# [설정 영역] 아래 정보를 본인의 환경에 맞게 수정해주세요.
# =========================================================

# 1. 구글 클라우드 프로젝트 ID (Project ID)
PROJECT_ID = "black-radius-435710-t2"

# 2. 리전 (Region) - 한국은 'asia-northeast3', 미국은 'us-central1' 권장
LOCATION = "us-central1"

# 3. 서비스 계정 키 파일 경로 (Service Account Key JSON Path)
#    Google Cloud Console > IAM 및 관리자 > 서비스 계정 > 키 만들기에서 다운로드한 파일 경로
SERVICE_ACCOUNT_JSON_PATH = "black-radius-435710-t2-13e26d172fa3.json"

# =========================================================

def init_vertex_ai():
    """
    서비스 계정 키 파일을 사용하여 Vertex AI를 초기화합니다.
    """
    print(f"[{PROJECT_ID}] 프로젝트 인증을 시도합니다...")

    try:
        if os.path.exists(SERVICE_ACCOUNT_JSON_PATH):
            credentials = service_account.Credentials.from_service_account_file(
                SERVICE_ACCOUNT_JSON_PATH
            )
            vertexai.init(
                project=PROJECT_ID,
                location=LOCATION,
                credentials=credentials
            )
            print("✅ 서비스 계정 키 인증 성공!")
        else:
            print(f"⚠️ 경고: 키 파일을 찾을 수 없습니다: {SERVICE_ACCOUNT_JSON_PATH}")
            print("기본 인증(gcloud auth login)을 시도합니다.")
            vertexai.init(project=PROJECT_ID, location=LOCATION)

    except Exception as e:
        print(f"❌ 초기화 중 치명적인 오류 발생: {e}")
        raise e

def assign_project_roles(conversation_text, target_situation):
    """
    대화 내용과 목표 상황을 입력받아, 구성원들의 성향에 맞는 역할을 배분합니다.
    """
    try:
        model = GenerativeModel("gemini-2.5-pro")

        # 역할 배분을 위한 논리적 프롬프트 구성
        prompt = f"""
        당신은 최고의 HR 전문가이자 팀 프로젝트 매니저입니다.
        아래 [대화 내용]을 정밀 분석하여 각 팀원의 성격, 강점, 업무 스타일을 파악하세요. [대화 내용]은 팀원들을 파악하기 위해서만 사용합니다.

        그 후, [주어진 상황]에 필요한 역할이 무엇인지 꼼꼼히 분석한 뒤, 인원 수에 맞게 역할을 나누어 가장 맞을 법한 팀원에게 분배해주면 됩니다.
        [주어진 상황]을 성공적으로 수행하기 위해 각 팀원에게 가장 적합한 역할을 배분하고 그 논리적 근거를 설명해주세요.

        [주어진 상황]
        {target_situation}
        (필요한 역할 예시: 리더, 자료조사, 현장답사, 인터뷰, PPT 제작, 발표, 서기 등 상황에 맞게 유연하게 판단)

        [대화 내용]
        {conversation_text}

        [분석 및 배분 가이드]
        1. **성향 분석**: 대화에서 드러난 적극성, 꼼꼼함, 논리력, 사교성 등을 파악하십시오.
        2. **적재적소 배치**: '말을 조리 있게 하는 사람'은 발표, '활동적인 사람'은 현장 답사 등 논리적 연관성을 가지세요.
        3. **필수 요건**: 결과는 UI에서 즉시 렌더링할 수 있도록 **오직 JSON 형식**으로만 출력해야 합니다. 마크다운, 설명, 인사말을 포함하지 마십시오.

        [JSON 출력 형식 예시]
        [
          {{
            "name": "팀원 이름",
            "role": "배정된 역할 (영문명 병기)",
            "reason": "해당 역할을 맡긴 구체적인 근거와 분석 내용",
            "example": "해당 프로젝트에서 수행할 구체적인 업무 예시"
          }},
          ...
        ]
        """

        response = model.generate_content(
            prompt,
            generation_config={"temperature": 0.4}
        )

        return response.text

    except Exception as e:
        return f"분석 중 오류 발생: {e}"

def refine_roles(previous_json, user_feedback):
    """
    previous_json: 이전 단계에서 생성된 JSON 문자열 (또는 리스트)
    user_feedback: 사용자의 수정 요청 (예: "민호를 리더로 바꾸고, 혜진이를 서기로 변경해줘")
    """
    try:
      model = GenerativeModel("gemini-2.5-pro")

      refine_prompt = f"""
      당신은 유연하고 통찰력 있는 HR 전문가입니다.
      앞서 진행한 팀원 역할 배분 결과가 있으나, 사용자의 추가 피드백에 따라 이를 수정해야 합니다.

      [기존 역할 배분 결과 (JSON)]
      {previous_json}

      [사용자 수정 요청]
      "{user_feedback}"

      [수정 가이드]
      1. 사용자의 요청 사항을 **최우선으로 반영**하여 역할을 재배치하세요.
      2. 역할이 변경된 경우, **'reason'(근거)과 'example'(예시)도 그 역할에 맞게 논리적으로 수정**해야 합니다. (단순히 역할 명칭만 바꾸지 말고, 내용도 자연스럽게 고치세요.)
      3. 수정 요청과 관련 없는 팀원의 역할은 기존 내용을 유지해도 좋습니다.
      4. 결과는 UI 렌더링을 위해 **반드시 아래 JSON 포맷을 유지**해야 합니다.

      [JSON 출력 형식]
      [
        {{
          "name": "팀원 이름",
          "role": "수정된 역할 (영문명 병기)",
          "reason": "역할이 변경되었다면 그에 맞는 새로운 근거 (기존 성향을 바탕으로 재해석)",
          "example": "수정된 역할에 맞는 구체적인 업무 예시"
        }},
        ...
      ]

      다른 말 없이 오직 JSON 데이터만 출력하세요.
      """

      # 여기에 LLM API 호출 코드를 넣으세요 (예: OpenAI API)
      # response = openai.ChatCompletion.create(...)
      # return response.choices[0].message.content

      response = model.generate_content(
            refine_prompt,
            generation_config={"temperature": 0.4}
        )

      return response.text

    except Exception as e:
      return f"분석 중 오류 발생: {e}"

if __name__ == "__main__":
    try:
        init_vertex_ai()

        # 1. 상황 설정 (사용자가 입력하는 상황)
        current_situation = input("어떤 프로젝트의 역할 분배가 필요하신가요? ") # 역사 수업 조별 과제로 '신라의 문명'을 심층 조사해야 함. 문헌 조사뿐만 아니라 현장감 있는 자료가 필요함

        # 2. 분석할 대화 스크립트 (다양한 성향이 드러나는 대화)
        f1 = open('script.txt', 'r')
        team_chat_script = f1.readlines()
        f1.close()
        # 3. 역할 배분 실행
        result = assign_project_roles(team_chat_script, current_situation)

        print("\n--- [AI 역할 배분 결과] ---")
        print(result)

        while True:
          i = input("수정하고 싶은 내용이 있다면 추가해주세요(exit 입력하면 종료) ")
          if i != 'exit':
            result = refine_roles(result, i)
            print(result)
          else:
            break



    except Exception as e:
        print("\n❌ 실행 오류. 키 파일 경로를 확인해주세요.")