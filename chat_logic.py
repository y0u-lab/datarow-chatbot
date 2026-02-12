import streamlit as st
import brain  # AI 지능 함수 사용

def handle_chat(prompt, llm, retriever):
    # 1. 사용자 질문 화면에 표시 및 저장
    st.chat_message("user").write(prompt)
    st.session_state.messages.append({"role": "user", "content": prompt})

    # 2. AI 답변 생성 영역
    with st.chat_message("assistant"):
        container = st.empty()
        
        with st.spinner("생각 중..."):
            # [Brain 활용] 질문 분류
            is_law = brain.classify_query(prompt, llm)
            
            if is_law:
                docs = retriever.invoke(prompt)
                context = ""
                for d in docs:
                    law_name = d.metadata.get('law_title', '알 수 없는 법률')
                    context += f"###{law_name}###\n{d.page_content}\n\n---\n\n"
                raw_docs = docs
            else:
                context = "일상 대화입니다. 법령 언급 없이 친절히 답하세요."
                raw_docs = []

            # [Brain 활용] 프롬프트 생성
            history = "\n".join([f"{m['role']}: {m['content']}" for m in st.session_state.messages[-3:]])
            full_prompt = brain.create_full_prompt(context, history, prompt)

            # 답변 스트리밍
            answer = ""
            for chunk in llm.stream(full_prompt):
                answer += chunk
                container.markdown(answer + "▌")
            container.markdown(answer)

            # [UI 추가] 출처 표시
            if raw_docs:
                with st.expander("📌 근거 법령 확인"):
                    for d in raw_docs:
                        st.info(d.page_content)

    # 3. AI 답변 저장
    st.session_state.messages.append({"role": "assistant", "content": answer})

    # [추가] 방금 답변만 따로 저장하고 싶을 때 (선택 사항)
    st.download_button(
        label="📄 이 답변 저장하기",
        data=f"질문: {prompt}\n\n답변: {answer}",
        file_name="legal_answer.txt",
        mime="text/plain",
        key=f"dl_{len(st.session_state.messages)}" # 버튼마다 고유 키 부여
    )