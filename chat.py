import os
import re
import json
import base64
from datetime import datetime
from dotenv import load_dotenv

from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import HumanMessage, AIMessage
from langchain_community.document_loaders import PyPDFLoader

# 1. 從 .env 檔案讀取環境變數
load_dotenv()

# 取得 API Key：根據要求讀取 GEMINI_API_KEY，若無則讀取 GOOGLE_API_KEY 作為退路
api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")

if not api_key:
    print("錯誤：找不到 API Key，請確認 .env 檔案是否有設定 GEMINI_API_KEY 或 GOOGLE_API_KEY。")
    exit(1)

# 2. 初始化 Gemini 2.5 Flash 模型
llm = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash",
    api_key=api_key
)

# 用來儲存結構化對話紀錄 (會寫入 JSON)
structured_history = []
# 用來讓 LangChain 紀錄給模型的對話上下文
langchain_history = []

print("=== Gemini 2.5 Flash 多模態聊天室 ===")
print("提示：你可以直接輸入文字，或是可以包含本機檔案路徑 (例如 C:\\image.jpg 或 \"C:\\my docs\\file.pdf\")。")
print("支援格式：圖片 (JPG/PNG)、PDF、純文字檔 (.txt)")
print("輸入 'exit' 來結束對話並自動儲存紀錄。")

def get_current_timestamp():
    """取得當下時間的 ISO 格式字串"""
    return datetime.now().isoformat()

def encode_image_base64(image_path):
    """將圖片轉換為 Base64 字串"""
    with open(image_path, "rb") as image_file:
        return base64.b64encode(image_file.read()).decode('utf-8')

def parse_user_input_for_files(text):
    """
    解析使用者輸入中是否有包含檔案路徑，並回傳
    (處理後的文字, 找到的檔案路徑列表)
    """
    found_files = []
    
    # 使用 Regex 尋找以雙引號包裝的路徑 (可處理包含空白的資料夾名)
    quoted_paths = re.findall(r'"([^"]+)"', text)
    for path in quoted_paths:
        if os.path.isfile(path):
            found_files.append(path)
            # 從原本文字中移除這段路徑
            text = text.replace(f'"{path}"', '').strip()
    
    # 尋找沒有引號的連續字串 (用空白分割)，檢查是否為存在的檔案路徑
    words = text.split()
    remaining_words = []
    for word in words:
        if os.path.isfile(word):
            found_files.append(word)
        else:
            remaining_words.append(word)
            
    return " ".join(remaining_words), found_files

try:
    while True:
        # 取得使用者輸入
        user_input = input("\nUser: ")
        
        if user_input.strip().lower() == 'exit':
            break

        # ==========================================
        # 多模態處理邏輯
        # ==========================================
        
        # 解析文字中的檔案路徑
        clean_text, file_paths = parse_user_input_for_files(user_input)
        
        # 準備給 LangChain 的 Content blocks
        message_contents = []
        
        # 如果使用者有留文字，就塞入 text 區塊
        if clean_text:
            message_contents.append({"type": "text", "text": clean_text})
            
        # 準備寫入 JSON 紀錄用的描述字串
        json_description_parts = [clean_text] if clean_text else []
            
        # 遍歷找到的檔案做處理
        for file_path in file_paths:
            ext = os.path.splitext(file_path)[1].lower()
            
            try:
                # 處理圖片 (JPG, PNG)
                if ext in ['.jpg', '.jpeg', '.png']:
                    base64_data = encode_image_base64(file_path)
                    mime_type = "image/jpeg" if ext in ['.jpg', '.jpeg'] else "image/png"
                    message_contents.append({
                        "type": "image_url",
                        "image_url": {"url": f"data:{mime_type};base64,{base64_data}"}
                    })
                    print(f" [系統] 成功讀取圖片: {file_path}")
                    json_description_parts.append(f"[附加圖片: {file_path}]")
                
                # 處理 PDF (.pdf)
                elif ext == '.pdf':
                    loader = PyPDFLoader(file_path)
                    pages = loader.load()
                    pdf_text = f"\n\n--- PDF 內容啟始 ({os.path.basename(file_path)}) ---\n"
                    pdf_text += "\n".join([page.page_content for page in pages])
                    pdf_text += "\n--- PDF 內容結束 ---\n"
                    
                    message_contents.append({"type": "text", "text": pdf_text})
                    print(f" [系統] 成功讀取 PDF: {file_path} (共 {len(pages)} 頁)")
                    json_description_parts.append(f"[附加PDF: {file_path}]")
                
                # 處理純文字 (.txt)
                elif ext == '.txt':
                    with open(file_path, 'r', encoding='utf-8') as f:
                        txt_content = f.read()
                    
                    text_block = f"\n\n--- 文字檔內容啟始 ({os.path.basename(file_path)}) ---\n{txt_content}\n--- 文字檔內容結束 ---\n"
                    message_contents.append({"type": "text", "text": text_block})
                    print(f" [系統] 成功讀取文字檔: {file_path}")
                    json_description_parts.append(f"[附加文字檔: {file_path}]")
                
                else:
                    print(f" [系統] 警告: 不支援的檔案格式 {file_path}")
                    json_description_parts.append(f"[忽略不支援檔案: {file_path}]")
            
            except Exception as e:
                print(f" [系統] 讀取檔案 {file_path} 時發生錯誤: {e}")
                json_description_parts.append(f"[檔案讀取失敗: {file_path}]")

        # 若使用者什麼都沒打也沒附檔，則跳過
        if not message_contents:
            continue

        # 紀錄使用者的對話 (準備存入 JSON)
        # 用空白兜在一起當成最終顯示的文字
        final_user_record = " ".join(json_description_parts).strip()
        structured_history.append({
            "timestamp": get_current_timestamp(),
            "role": "user",
            "content": final_user_record
        })
        
        # 紀錄使用者的對話 (加進上下文餵給模型)
        # 當傳入 List[dict] 時，LangChain 會將之視為多模態輸入
        langchain_history.append(HumanMessage(content=message_contents))

        # 呼叫 LLM 進行回覆
        response = llm.invoke(langchain_history)
        ai_content = response.content

        print(f"AI: {ai_content}")

        # 紀錄 AI 的回覆 (準備存入 JSON)
        structured_history.append({
            "timestamp": get_current_timestamp(),
            "role": "ai",
            "content": ai_content
        })
        
        # 紀錄 AI 的對話 (加進上下文餵給模型)
        langchain_history.append(AIMessage(content=ai_content))

except KeyboardInterrupt:
    # 捕捉到 Ctrl+C 強制結束
    print("\n[系統] 偵測到強制中斷 (Ctrl+C)...")
finally:
    # 當程式結束時將資料持久化成 JSON
    if structured_history:
        filename = datetime.now().strftime("chat_%Y%m%d_%H%M%S.json")
        with open(filename, 'w', encoding='utf-8') as f:
            json.dump(structured_history, f, ensure_ascii=False, indent=4)
        
        print(f"\n[系統] 對話紀錄已成功儲存至檔案：{filename}")
