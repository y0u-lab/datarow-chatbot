import streamlit as st
from loader import create_vector_db
from langchain_ollama import OllamaLLM
import chat_logic  # 새로 만든 로직 파일 불러오기

# 1. 페이지 설정
st.set_page_config(page_title="데이터 3법 챗봇", page_icon="🤖")

# 2. 세션 초기화
if "messages" not in st.session_state:
    st.session_state.messages = []

# 3. 사이드바 화면 구성
with st.sidebar:
    st.header("설정")
    p = st.checkbox("개인정보보호법", value=True)
    n = st.checkbox("정보통신망법", value=True)
    c = st.checkbox("신용정보보호법", value=True)

    st.divider() # 구분선
    
    # [추가] 다운로드 버튼 로직
    if st.session_state.messages:
        # 대화 기록을 하나의 문자열로 합치기
        chat_history_text = "--- 데이터 3법 AI 상담 기록 ---\n\n"
        for m in st.session_state.messages:
            role = "사용자" if m["role"] == "user" else "AI 상담사"
            chat_history_text += f"[{role}]: {m['content']}\n\n"
        
        st.download_button(
            label="💾 대화 기록 다운로드 (.txt)",
            data=chat_history_text,
            file_name="data_law_consultation.txt",
            mime="text/plain"
        )

# 4. 모델 및 리트리버 로드
retriever = create_vector_db(p, n, c)
llm = OllamaLLM(model="gemma3:4b")

# 5. 메인 제목 및 설명
st.title("🤖 데이터 3법 AI 챗봇")
st.caption("질문을 입력하면 AI가 법령을 기반으로 답변합니다.")

# 6. 기존 대화 메시지 출력 전용
for m in st.session_state.messages:
    with st.chat_message(m["role"]):
        st.write(m["content"])

# 7. 사용자 입력창 (동작은 chat_logic에 맡김)
if prompt := st.chat_input("궁금한 점을 입력하세요"):
    chat_logic.handle_chat(prompt, llm, retriever) # 로직 파일의 함수 호출