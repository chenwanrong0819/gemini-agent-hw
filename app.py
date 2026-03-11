import os
import json
import base64
from datetime import datetime
import streamlit as st
from dotenv import load_dotenv

from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import HumanMessage, AIMessage
from langchain_community.document_loaders import PyPDFLoader

# ==========================================================
# 系統設定與初始化
# ==========================================================
st.set_page_config(page_title="Gemini 2.5 Flash Chat", page_icon="✨", layout="wide")

@st.cache_resource
def init_llm():
    load_dotenv()
    api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
    if not api_key:
        st.error("找不到 API Key，請確認 .env 設定！")
        st.stop()
    return ChatGoogleGenerativeAI(model="gemini-2.5-flash", api_key=api_key)

llm = init_llm()

# 初始化 Session State
if "messages" not in st.session_state:
    st.session_state.messages = []  # 存給畫面看 (字典)
if "langchain_history" not in st.session_state:
    st.session_state.langchain_history = []  # 存給模型用的 LangChain 記憶體
if "structured_history" not in st.session_state:
    st.session_state.structured_history = [] # 存檔案用的 JSON 結構

def get_current_timestamp():
    return datetime.now().isoformat()

def save_history():
    history = st.session_state.structured_history
    if history and len(history) > 0:
        filename = datetime.now().strftime("chat_GUI_%Y%m%d_%H%M%S.json")
        with open(filename, 'w', encoding='utf-8') as f:
            json.dump(history, f, ensure_ascii=False, indent=4)
        st.success(f"紀錄已成功儲存至 `{filename}`")

# ==========================================================
# 側邊欄與功能
# ==========================================================
with st.sidebar:
    st.title("Settings")
    
    uploaded_files = st.file_uploader(
        "📎 上傳檔案 (支援多選)", 
        type=["png", "jpg", "jpeg", "pdf", "txt"], 
        accept_multiple_files=True
    )
    
    if st.button("🗑️ 結束對話並存檔"):
        save_history()
        st.session_state.messages = []
        st.session_state.langchain_history = []
        st.session_state.structured_history = []
        st.rerun()

# ==========================================================
# 主畫面與對話邏輯
# ==========================================================
st.title("✨ Gemini 2.5 Flash 多模態聊天室")

# 渲染過去的歷史訊息
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

# 處理新的使用者輸入
if prompt := st.chat_input("請輸入您的訊息..."):
    # 畫面上顯示使用者打的字
    with st.chat_message("user"):
        st.markdown(prompt)
    st.session_state.messages.append({"role": "user", "content": prompt})
    
    # 準備發給 LLM 的內容
    message_contents = []
    json_description_parts = []
    
    # 加入文字輸入
    message_contents.append({"type": "text", "text": prompt})
    json_description_parts.append(prompt)
    
    # 處理夾帶的檔案
    if uploaded_files:
        for file in uploaded_files:
            file_type = file.type
            file_name = file.name
            
            try:
                # 圖片
                if file_type and file_type.startswith("image/"):
                    base64_data = base64.b64encode(file.getvalue()).decode('utf-8')
                    message_contents.append({
                        "type": "image_url",
                        "image_url": {"url": f"data:{file_type};base64,{base64_data}"}
                    })
                    json_description_parts.append(f"[附加圖片: {file_name}]")
                
                # PDF
                elif file_type == "application/pdf" or file_name.lower().endswith(".pdf"):
                    # 必須先把上傳的 Byte 存成實體檔案讓 PyPDFLoader 讀
                    temp_path = f"temp_{file_name}"
                    with open(temp_path, "wb") as f:
                        f.write(file.getvalue())
                    
                    loader = PyPDFLoader(temp_path)
                    pages = loader.load()
                    pdf_text = f"\n\n--- PDF 內容啟始 ({file_name}) ---\n"
                    pdf_text += "\n".join([page.page_content for page in pages])
                    pdf_text += "\n--- PDF 內容結束 ---\n"
                    
                    message_contents.append({"type": "text", "text": pdf_text})
                    json_description_parts.append(f"[附加PDF: {file_name}]")
                    
                    # 讀完刪除暫存
                    if os.path.exists(temp_path):
                        os.remove(temp_path)
                        
                # TXT
                elif file_name.lower().endswith((".txt", ".md", ".csv")):
                    txt_content = file.getvalue().decode('utf-8')
                    text_block = f"\n\n--- 檔案內容啟始 ({file_name}) ---\n{txt_content}\n--- 檔案內容結束 ---\n"
                    message_contents.append({"type": "text", "text": text_block})
                    json_description_parts.append(f"[附加檔案: {file_name}]")
            
            except Exception as e:
                json_description_parts.append(f"[檔案 {file_name} 讀取失敗: {str(e)}]")
    
    final_user_record = " ".join(json_description_parts).strip()
    
    # 存進 JSON Record 歷史
    st.session_state.structured_history.append({
        "timestamp": get_current_timestamp(),
        "role": "user",
        "content": final_user_record
    })
    
    # 存進 LangChain 記憶體
    st.session_state.langchain_history.append(HumanMessage(content=message_contents))
    
    # 在畫面上生出 AI 的回應
    with st.chat_message("assistant"):
        with st.spinner("AI 思考中..."):
            try:
                response = llm.invoke(st.session_state.langchain_history)
                ai_content = response.content
                st.markdown(ai_content)
                
                # 更新紀錄
                st.session_state.messages.append({"role": "assistant", "content": ai_content})
                st.session_state.langchain_history.append(AIMessage(content=ai_content))
                st.session_state.structured_history.append({
                    "timestamp": get_current_timestamp(),
                    "role": "ai",
                    "content": ai_content
                })
            except Exception as e:
                st.error(f"發生錯誤: {e}")
