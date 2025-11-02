from flask import Flask, render_template, request, jsonify, session, redirect, url_for, flash, send_file
from werkzeug.security import generate_password_hash, check_password_hash
import google.generativeai as genai
import PyPDF2
import re
from dotenv import load_dotenv
load_dotenv()
import os
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
import time
from flask_session import Session
from flask_sqlalchemy import SQLAlchemy
from flask_migrate import Migrate
from sqlalchemy.sql import text
import pandas as pd
from io import BytesIO
from werkzeug.utils import secure_filename
# ================== CẤU HÌNH & KHỞI TẠO ==================
api_key = os.getenv("GEMINI_API_KEY")
if not api_key:
    raise ValueError("❌ Không tìm thấy GEMINI_API_KEY trong biến môi trường!")

genai.configure(api_key=api_key)

GENERATION_MODEL = 'gemini-2.5-flash-lite'
EMBEDDING_MODEL = 'text-embedding-004'

app = Flask(__name__)
app.secret_key = os.getenv("FLASK_SECRET_KEY")
app.config["SESSION_TYPE"] = "filesystem"
app.config['SQLALCHEMY_DATABASE_URI'] = os.getenv('DATABASE_URL')
app.config['SQLALCHEMY_TRACK_MODIFICATIONS'] = False
db = SQLAlchemy(app)
migrate = Migrate(app, db)
Session(app)
# Cấu hình upload folder cho PDF
UPLOAD_FOLDER = './static'
ALLOWED_EXTENSIONS = {'pdf'}
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # Giới hạn 16MB

def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

class User(db.Model):
    __tablename__ = 'taikhoan_hocsinh'
    id = db.Column(db.Integer, primary_key=True)
    username = db.Column(db.String(80), unique=True, nullable=False)
    password = db.Column(db.String(255), nullable=False)
    name = db.Column(db.Text, default='')
    level = db.Column(db.String(20), default='Đạt yêu cầu')
    history = db.Column(db.Text, default='')
    lydo = db.Column(db.Text, default='')

with app.app_context():
    # Đảm bảo schema public tồn tại
    db.session.execute(text('CREATE SCHEMA IF NOT EXISTS public;'))
    db.create_all()
    print("✅ Đã kiểm tra/tạo bảng taikhoan_hocsinh trong schema public")

# Biến toàn cục cho RAG
RAG_DATA = {
    "chunks": [],
    "embeddings": np.array([]),
    "is_ready": False
}

# ================== ĐỌC & CHIA CHUNKS ==================
def extract_pdf_text(pdf_path):
    text = ""
    try:
        with open(pdf_path, 'rb') as f:
            reader = PyPDF2.PdfReader(f)
            for page in reader.pages:
                text += page.extract_text() or ""
    except Exception as e:
        print(f"⚠️ Lỗi khi đọc PDF {pdf_path}: {e}")
    return text

def create_chunks_from_directory(directory='./static', chunk_size=400):
    all_chunks = []
    if not os.path.exists(directory):
        print(f"Thư mục {directory} không tồn tại.")
        return []
    pdf_files = [f for f in os.listdir(directory) if f.endswith('.pdf')]
    print(f"🔍 Tìm thấy {len(pdf_files)} tệp PDF trong {directory}...")
    for filename in pdf_files:
        pdf_path = os.path.join(directory, filename)
        content = extract_pdf_text(pdf_path)
        for i in range(0, len(content), chunk_size):
            chunk = content[i:i + chunk_size].strip()
            if chunk:
                all_chunks.append(f"[Nguồn: {filename}] {chunk}")
    print(f"✅ Đã tạo tổng cộng {len(all_chunks)} đoạn văn (chunks).")
    return all_chunks

def embed_with_retry(texts, model_name, max_retries=5):
    all_embeddings = []
    for text in texts:
        for attempt in range(max_retries):
            try:
                result = genai.embed_content(model=model_name, content=text)
                all_embeddings.append(result["embedding"])
                break
            except Exception as e:
                if attempt < max_retries - 1:
                    print(f"⚠️ Thử lại lần {attempt+1}: {e}")
                    time.sleep(2 ** attempt)
                else:
                    print(f"💥 Thất bại sau {max_retries} lần: {e}")
                    raise
    return np.array(all_embeddings)

def initialize_rag_data():
    global RAG_DATA
    print("⏳ Đang khởi tạo dữ liệu RAG...")
    chunks = create_chunks_from_directory()
    if not chunks:
        print("Không có dữ liệu để nhúng.")
        return
    try:
        embeddings = embed_with_retry(chunks, EMBEDDING_MODEL)
        RAG_DATA.update({
            "chunks": chunks,
            "embeddings": embeddings,
            "is_ready": True
        })
        print("🎉 Khởi tạo RAG hoàn tất!")
    except Exception as e:
        print(f"❌ KHÔNG THỂ KHỞI TẠO RAG: {e}")
        RAG_DATA["is_ready"] = False

initialize_rag_data()

# ================== TRUY XUẤT NGỮ CẢNH ==================
def retrieve_context(query, top_k=3):
    if not RAG_DATA["is_ready"]:
        return "Không có tài liệu RAG nào được tải."
    try:
        query_vec = embed_with_retry([query], EMBEDDING_MODEL)[0].reshape(1, -1)
        sims = cosine_similarity(query_vec, RAG_DATA["embeddings"])[0]
        top_idxs = np.argsort(sims)[-top_k:][::-1]
        return "\n\n---\n\n".join([RAG_DATA["chunks"][i] for i in top_idxs])
    except Exception as e:
        print(f"❌ Lỗi RAG: {e}")
        return "Lỗi khi tìm kiếm ngữ cảnh."

# ================== ĐÁNH GIÁ NĂNG LỰC ==================
def evaluate_student_level(history):
    recent_questions = "\n".join([msg for msg in history[-5:] if msg.startswith("👧 Học sinh:")])
    prompt = f"""
    Bạn là một **Giáo viên dạy Lập trình sáng tạo (Scratch, Teachable Machine)** cho học sinh cấp 1 và cấp 2.  
    Nhiệm vụ của bạn là **đánh giá năng lực học tập và khả năng tự học của học sinh** dựa trên lịch sử các câu hỏi gần đây mà học sinh đã gửi.  

    Dưới đây là **5 câu hỏi gần nhất của học sinh**:
    {recent_questions}

    ### 🎯 Yêu cầu:
    1. Đọc kỹ nội dung các câu hỏi và xác định:
    - Mức độ hiểu biết của học sinh về **kiến thức lập trình** (Scratch, Teachable Machine hoặc cả hai).  
    - **Khả năng diễn đạt logic**, **sử dụng thuật ngữ lập trình**, và **tinh thần tự học, tò mò khám phá**.  
    - **Cách sử dụng tiếng Anh – tiếng Việt**: đúng, sai, hay còn thiếu tự nhiên.  
    - Chỉ đánh giá dựa trên những câu hỏi có liên quan trực tiếp đến bài học hoặc các khái niệm lập trình.
    2. Phân loại năng lực tổng quát của học sinh thành **một trong 4 cấp độ**:
    **🟢 Giỏi:**  
    - Câu hỏi nâng cao, thể hiện khả năng kết nối nhiều khái niệm, thường hỏi về các ý tưởng nâng cao hoặc mở rộng.
    - Học sinh đặt câu hỏi có tư duy sáng tạo, biết phân tích nguyên nhân – kết quả.  
    - Sử dụng được thuật ngữ tiếng Anh trong lập trình, diễn đạt rõ ràng và tự nhiên.  
    **🟡 Khá:**  
    - Hiểu vững các khái niệm cơ bản, đôi khi có thử nghiệm hoặc đặt câu hỏi mở rộng.  
    - Câu hỏi có tính thực hành, đôi khi còn nhầm lẫn nhỏ về từ vựng hoặc cú pháp.  
    - Có ý thức tự tìm hiểu, chủ động đặt câu hỏi để hiểu sâu hơn, sử dụng tiếng anh ở mức khá và có thể sai sót ít.
    **🟠 Đạt yêu cầu:**  
    - Câu hỏi ở mức cơ bản, tập trung vào cách dùng khối lệnh, thao tác hoặc bước làm cụ thể.  
    - Diễn đạt đơn giản, chủ yếu bằng tiếng Việt; đôi khi có dùng tiếng Anh chưa chính xác.  
    - Cần thêm hướng dẫn để nâng cao tư duy và vốn thuật ngữ.  
    **🔴 Chưa đạt:**  
    - Câu hỏi quá đơn giản, chỉ dừng ở việc hỏi lại hướng dẫn hoặc nhắc lại kiến thức.  
    - Thiếu ngôn ngữ lập trình hoặc diễn đạt mơ hồ.  
    - Chưa thể hiện rõ khả năng tự học hay hiểu sâu nội dung.  
    3. Viết kết quả ngắn gọn, gồm:
    - **Cấp độ:** [Giỏi / Khá / Đạt yêu cầu / Chưa đạt]  
    - **Lý do:** [Giải thích lý do cụ thể, định hướng cách giáo viên có thể hỗ trợ học sinh. Dài khoảng 100–200 từ.]
    ### 📋 Ví dụ:
    Cấp độ: Khá  
    Lý do: Học sinh thường đặt câu hỏi về cách dùng các khối lệnh trong Scratch và đôi khi thử kết hợp nhiều yếu tố như âm thanh và chuyển động.  
    Cách diễn đạt rõ ràng, có tinh thần khám phá và thử nghiệm. Tuy còn một vài lỗi nhỏ khi sử dụng tiếng Anh, nhưng thể hiện khả năng tự học tốt và hiểu khái niệm cơ bản.
    """

    try:
        model = genai.GenerativeModel(GENERATION_MODEL)
        response = model.generate_content(prompt)
        response_text = response.text.strip()
        # Extract level and reason from response
        level_match = re.search(r'Cấp độ: (Giỏi|Khá|Đạt yêu cầu|Chưa đạt)', response_text)
        lydo_match = re.search(r'Lý do:\s*(.+)', response_text, re.DOTALL)
        
        level = level_match.group(1) if level_match else "Đạt yêu cầu"
        lydo = lydo_match.group(1).strip() if lydo_match else "Không có lý do cụ thể."
        
        if level not in ['Giỏi', 'Khá', 'Đạt yêu cầu', 'Chưa đạt']:
            level = 'Đạt yêu cầu'
        return level, lydo
    except Exception as e:
        print(f"❌ Lỗi đánh giá: {e}")
        return 'Đạt yêu cầu', 'Đánh giá không thành công do lỗi hệ thống.'


# ================== ĐỊNH DẠNG TRẢ LỜI ==================
def format_response(response):
    # Bảo vệ cú pháp LaTeX bằng cách tạm thời thay thế
    latex_matches = []
    def store_latex(match):
        latex_matches.append(match.group(0))
        return f"__LATEX_{len(latex_matches)-1}__"
    
    # Thay thế các đoạn LaTeX nội dòng ($...$) và độc lập ($$...$$)
    response = re.sub(r'\$\$([^$]+)\$\$', store_latex, response)
    response = re.sub(r'\$([^$]+)\$', store_latex, response)

    # Áp dụng định dạng Markdown
    formatted = re.sub(r'\*\*(.*?)\*\*', r'<strong style="font-weight:700;">\1</strong>', response)
    formatted = re.sub(r'(?<!\n)\*(?!\s)(.*?)(?<!\s)\*(?!\*)', r'<em style="font-style:italic;">\1</em>', formatted)
    formatted = re.sub(r'(?m)^\s*\*\s+(.*)', r'• <span style="line-height:1.6;">\1</span>', formatted)
    formatted = formatted.replace('\n', '<br>')
    # Khôi phục cú pháp LaTeX
    for i, latex in enumerate(latex_matches):
        formatted = formatted.replace(f"__LATEX_{i}__", latex)

    return formatted
# FORMAT TRẢ LỜI

@app.route('/guide')
def guide():
    return render_template('guide.html')


#FORMAT TRẢ LỜI
highlight_terms = {
    
    # 🟦 Chuyển động (Motion)
    "🟦 Chuyển động (Motion)": "#4C97FF",
    "di chuyển (10) bước": "#4C97FF",
    "move (10) steps": "#4C97FF",
    "xoay ↻ (15) độ": "#4C97FF",
    "turn ↻ (15) degrees": "#4C97FF",
    "xoay ↺ (15) độ": "#4C97FF",
    "turn ↺ (15) degrees": "#4C97FF",
    "đi tới (vị trí ngẫu nhiên / con trỏ chuột / nhân vật …)": "#4C97FF",
    "go to (random position / mouse-pointer / sprite …)": "#4C97FF",
    "đi tới điểm x: (0) y: (0)": "#4C97FF",
    "go to x: (0) y: (0)": "#4C97FF",
    "lướt trong (1) giây tới (vị trí ngẫu nhiên / con trỏ chuột / nhân vật …)": "#4C97FF",
    "glide (1) secs to (random position / mouse-pointer / sprite …)": "#4C97FF",
    "lướt trong (1) giây tới điểm x: (0) y: (0)": "#4C97FF",
    "glide (1) secs to x: (0) y: (0)": "#4C97FF",
    "đặt hướng bằng (90)": "#4C97FF",
    "point in direction (90)": "#4C97FF",
    "hướng về phía đối tượng (con trỏ chuột / nhân vật …)": "#4C97FF",
    "point towards (mouse-pointer / sprite …)": "#4C97FF",
    "thay đổi x một lượng (10)": "#4C97FF",
    "change x by (10)": "#4C97FF",
    "đặt x bằng (0)": "#4C97FF",
    "set x to (0)": "#4C97FF",
    "thay đổi y một lượng (10)": "#4C97FF",
    "change y by (10)": "#4C97FF",
    "đặt y bằng (0)": "#4C97FF",
    "set y to (0)": "#4C97FF",
    "bật lại nếu chạm cạnh": "#4C97FF",
    "if on edge, bounce": "#4C97FF",
    "đặt kiểu xoay (trái - phải / toàn vòng / không xoay)": "#4C97FF",
    "set rotation style (left-right / all around / don't rotate)": "#4C97FF",
    "tọa độ x": "#4C97FF",
    "x position": "#4C97FF",
    "tọa độ y": "#4C97FF",
    "y position": "#4C97FF",
    "hướng": "#4C97FF",
    "direction": "#4C97FF",

    # 🟪 Hiển thị (Looks)
    '🟪 Hiển thị (Looks)': "#9966FF",
    'nói ("Xin chào!") trong (2) giây': "#9966FF",
    'say ("Hello!") for (2) seconds': "#9966FF",
    'nói ("Xin chào!")': "#9966FF",
    'say ("Hello!")': "#9966FF",
    'nghĩ ("Hmm...") trong (2) giây': "#9966FF",
    'think ("Hmm...") for (2) seconds': "#9966FF",
    'nghĩ ("Hmm...")': "#9966FF",
    'think ("Hmm...")': "#9966FF",
    "chuyển sang trang phục (costume2)": "#9966FF",
    "switch costume to (costume2)": "#9966FF",
    "trang phục kế tiếp": "#9966FF",
    "next costume": "#9966FF",
    "đổi phông nền thành (backdrop1)": "#9966FF",
    "switch backdrop to (backdrop1)": "#9966FF",
    "phông nền tiếp theo": "#9966FF",
    "next backdrop": "#9966FF",
    "đổi kích thước một lượng (10)": "#9966FF",
    "change size by (10)": "#9966FF",
    "đặt kích thước thành (100)%": "#9966FF",
    "set size to (100)%": "#9966FF",
    "thay đổi hiệu ứng (màu / sáng / xoáy / mờ / ảo ảnh) một lượng (25)": "#9966FF",
    "change (color / brightness / whirl / mosaic / ghost) effect by (25)": "#9966FF",
    "đặt hiệu ứng (màu / sáng / xoáy / mờ / ảo ảnh) bằng (0)": "#9966FF",
    "set (color / brightness / whirl / mosaic / ghost) effect to (0)": "#9966FF",
    "bỏ các hiệu ứng đồ họa": "#9966FF",
    "clear graphic effects": "#9966FF",
    "hiện": "#9966FF",
    "show": "#9966FF",
    "ẩn": "#9966FF",
    "hide": "#9966FF",
    "đi tới lớp phía (trên cùng / dưới cùng)": "#9966FF",
    "go to (front / back) layer": "#9966FF",
    "đi tới (1) lớp": "#9966FF",
    "change layer by (1)": "#9966FF",
    "trang phục (số)": "#9966FF",
    "costume (number)": "#9966FF",
    "phông nền (số)": "#9966FF",
    "backdrop (number)": "#9966FF",
    "kích thước": "#9966FF",
    "size": "#9966FF",

    # 🟣 Âm thanh (Sound)
    "🟣 Âm thanh (Sound)":"#CF63CF",
    "Sound": "#CF63CF",
    "phát âm thanh (Robot) đến hết": "#CF63CF",
    "play sound (Robot) until done": "#CF63CF",
    "bắt đầu âm thanh (Robot)": "#CF63CF",
    "start sound (Robot)": "#CF63CF",
    "ngừng mọi âm thanh": "#CF63CF",
    "stop all sounds": "#CF63CF",
    "thay đổi hiệu ứng (cao độ / vang / ...) một lượng (10)": "#CF63CF",
    "change (pitch / pan / ...) effect by (10)": "#CF63CF",
    "đặt hiệu ứng (cao độ / vang / ...) bằng (100)": "#CF63CF",
    "set (pitch / pan / ...) effect to (100)": "#CF63CF",
    "xóa hiệu ứng âm thanh": "#CF63CF",
    "clear sound effects": "#CF63CF",
    "thay đổi âm lượng một lượng (-10)": "#CF63CF",
    "change volume by (-10)": "#CF63CF",
    "đặt âm lượng (100)%": "#CF63CF",
    "set volume to (100)%": "#CF63CF",
    "âm lượng": "#CF63CF",
    "volume": "#CF63CF",

    # 🟨 Sự kiện (Events)
    "🟨 Sự kiện (Events)":"#FFBF00",
    "Events": "#FFBF00",
    "khi bấm vào cờ xanh": "#FFBF00",
    "when green flag clicked": "#FFBF00",
    "khi bấm phím (phím trắng / phím cách / mũi tên ...)": "#FFBF00",
    "when (space / up arrow / ...) key pressed": "#FFBF00",
    "khi bấm vào nhân vật này": "#FFBF00",
    "when this sprite clicked": "#FFBF00",
    "khi phông nền chuyển thành (backdrop1)": "#FFBF00",
    "when backdrop switches to (backdrop1)": "#FFBF00",
    "khi (độ ồn > 10)": "#FFBF00",
    "when (loudness > 10)": "#FFBF00",
    "khi nhận tin nhắn (1)": "#FFBF00",
    "when I receive (message 1)": "#FFBF00",
    "phát tin nhắn (1)": "#FFBF00",
    "broadcast (message 1)": "#FFBF00",
    "phát tin nhắn (1) và đợi": "#FFBF00",
    "broadcast (message 1) and wait": "#FFBF00",

    # 🟧 Điều khiển (Control)
    "🟧 Điều khiển (Control)":"#FFAB19",
    "Control": "#FFAB19",
    "đợi (1) giây": "#FFAB19",
    "wait (1) seconds": "#FFAB19",
    "lặp lại (10) lần": "#FFAB19",
    "repeat (10)": "#FFAB19",
    "liên tục": "#FFAB19",
    "forever": "#FFAB19",
    "nếu (điều kiện) thì": "#FFAB19",
    "if (condition) then": "#FFAB19",
    "nếu (điều kiện) thì... nếu không thì...": "#FFAB19",
    "if (condition) then... else...": "#FFAB19",
    "đợi đến khi (điều kiện)": "#FFAB19",
    "wait until (condition)": "#FFAB19",
    "lặp lại cho đến khi (điều kiện)": "#FFAB19",
    "repeat until (condition)": "#FFAB19",
    "dừng lại (tất cả / tập lệnh này / nhân vật khác)": "#FFAB19",
    "stop (all / this script / other scripts in sprite)": "#FFAB19",
    "khi tôi bắt đầu là một bản sao": "#FFAB19",
    "when I start as a clone": "#FFAB19",
    "tạo bản sao của (bản thân tôi / nhân vật khác)": "#FFAB19",
    "create clone of (myself / other sprite)": "#FFAB19",
    "xóa bản sao này": "#FFAB19",
    "delete this clone": "#FFAB19",

    # 🩵 Cảm biến (Sensing)
    "🩵 Cảm biến (Sensing)":"#5CB1D6",
    "Sensing": "#5CB1D6",
    "đang chạm (chuột / màu / nhân vật)": "#5CB1D6",
    "touching (mouse-pointer / color / sprite)": "#5CB1D6",
    "màu () đang chạm ()": "#5CB1D6",
    "color () is touching ()": "#5CB1D6",
    "khoảng cách đến (chuột / nhân vật)": "#5CB1D6",
    "distance to (mouse-pointer / sprite)": "#5CB1D6",
    'hỏi ("Tên của bạn là gì?") và đợi': "#5CB1D6",
    'ask ("What\'s your name?") and wait': "#5CB1D6",
    "trả lời": "#5CB1D6",
    "answer": "#5CB1D6",
    "phím (phím trắng) được bấm?": "#5CB1D6",
    "key (space) pressed?": "#5CB1D6",
    "chuột được nhấn?": "#5CB1D6",
    "mouse down?": "#5CB1D6",
    "tọa độ x con trỏ chuột": "#5CB1D6",
    "mouse x": "#5CB1D6",
    "tọa độ y con trỏ chuột": "#5CB1D6",
    "mouse y": "#5CB1D6",
    "đặt chế độ kéo (kéo thả được / không)": "#5CB1D6",
    "set drag style (draggable / not draggable)": "#5CB1D6",
    "độ ồn": "#5CB1D6",
    "loudness": "#5CB1D6",
    "đồng hồ bấm giờ": "#5CB1D6",
    "timer": "#5CB1D6",
    "đặt lại đồng hồ bấm giờ": "#5CB1D6",
    "reset timer": "#5CB1D6",
    "phông nền # của Sân khấu": "#5CB1D6",
    "backdrop # of Stage": "#5CB1D6",
    "năm hiện tại": "#5CB1D6",
    "current year": "#5CB1D6",
    "tên đăng nhập": "#5CB1D6",
    "username": "#5CB1D6",

    # 🟩 Các phép toán (Operators)
    "🟩 Các phép toán (Operators)":"#59C059",
    "Operators": "#59C059",
    "+": "#59C059",
    "−": "#59C059",
    "-": "#59C059",
    "×": "#59C059",
    "*": "#59C059",
    "÷": "#59C059",
    "/": "#59C059",
    "lấy ngẫu nhiên từ (1) đến (10)": "#59C059",
    "pick random (1) to (10)": "#59C059",
    ">": "#59C059",
    "<": "#59C059",
    "=": "#59C059",
    "và": "#59C059",
    "and": "#59C059",
    "hoặc": "#59C059",
    "or": "#59C059",
    "không phải": "#59C059",
    "not": "#59C059",
    "kết hợp (chuỗi)": "#59C059",
    "join (string)": "#59C059",
    "ký tự thứ (1) của (chuỗi)": "#59C059",
    "letter (1) of (string)": "#59C059",
    "độ dài của (chuỗi)": "#59C059",
    "length of (string)": "#59C059",
    "chia lấy dư": "#59C059",
    "mod": "#59C059",
    "làm tròn": "#59C059",
    "round": "#59C059",
    "giá trị tuyệt đối": "#59C059",
    "abs of": "#59C059",

    # 🟠 Các biến số (Variables)
    "🟠 Các biến số (Variables)":"#FF8C1A",
    "Variables": "#FF8C1A",
    "tạo một biến": "#FF8C1A",
    "make a variable": "#FF8C1A",
    "đặt (biến của tôi) thành (0)": "#FF8C1A",
    "set (my variable) to (0)": "#FF8C1A",
    "thay đổi (biến của tôi) một lượng (1)": "#FF8C1A",
    "change (my variable) by (1)": "#FF8C1A",
    "hiển thị biến (biến của tôi)": "#FF8C1A",
    "show variable (my variable)": "#FF8C1A",
    "ẩn biến (biến của tôi)": "#FF8C1A",
    "hide variable (my variable)": "#FF8C1A",
    "tạo một danh sách": "#FF8C1A",
    "make a list": "#FF8C1A",

    # 🟥 Khối của tôi (My Blocks)
    "🟥 Khối của tôi (My Blocks)":"#FF6680",
    "My Blocks": "#FF6680",
    "tạo một khối mới": "#FF6680",
    "make a block": "#FF6680",
    "chạy khối đã tạo": "#FF6680",
    "run custom block": "#FF6680"
}


# ================== ROUTES ==================
@app.route('/register', methods=['GET', 'POST'])
def register():
    if request.method == 'POST':
        username = request.form.get('username')
        password = request.form.get('password')
        name = request.form.get('name', '').strip()  # LẤY TÊN HỌC SINH
        if not username or not password:
            flash('Vui lòng nhập đầy đủ tên đăng nhập và mật khẩu.', 'error')
            return redirect(url_for('register'))
        if not name:
            flash('Vui lòng nhập tên học sinh.', 'error')
            return redirect(url_for('register'))

        if User.query.filter_by(username=username).first():
            flash('Tên đăng nhập đã tồn tại.', 'error')
            return redirect(url_for('register'))

        try:
            hashed_password = generate_password_hash(password, method='pbkdf2:sha256')
            user = User(username=username, password=hashed_password, name=name)
            db.session.add(user)
            db.session.commit()
            flash('Đăng ký thành công! Vui lòng đăng nhập.', 'success')
            return redirect(url_for('login'))
        except Exception as e:
            db.session.rollback()
            print(f"Error during registration: {str(e)}")
            flash(f'Lỗi khi đăng ký: {str(e)}', 'error')
            return redirect(url_for('register'))
    return render_template('register.html')

@app.route('/login', methods=['GET', 'POST'])
def login():
    if request.method == 'POST':
        username = request.form.get('username')
        password = request.form.get('password')
        if not username or not password:
            flash('Vui lòng nhập đầy đủ tên đăng nhập và mật khẩu.', 'error')
            return redirect(url_for('login'))
        user = User.query.filter_by(username=username).first()
        if user and check_password_hash(user.password, password):
            session['user_id'] = user.id
            session['history'] = user.history.split('\n') if user.history else []
            flash('Đăng nhập thành công!', 'success')
            return redirect(url_for('index'))
        flash('Tên đăng nhập hoặc mật khẩu không đúng.', 'error')
        return redirect(url_for('login'))
    return render_template('login.html')

@app.route('/logout')
def logout():
    if 'user_id' in session:
        user = db.session.get(User, session['user_id'])
        if user:
            user.history = '\n'.join(session.get('history', []))
            db.session.commit()
            print(f"User {user.username} history updated")
        else:
            print(f"User with ID {session['user_id']} not found")
    session.clear()
    flash('Đã đăng xuất thành công.', 'success')
    return redirect(url_for('login'))

@app.route('/')
def index():
    if 'user_id' not in session:
        flash('Vui lòng đăng nhập để tiếp tục.', 'error')
        return redirect(url_for('login'))
    rag_status = "✅ Đã tải tài liệu RAG thành công" if RAG_DATA["is_ready"] else "⚠️ Chưa tải được tài liệu RAG."
    user = db.session.get(User, session['user_id'])
    if not user:
        flash('Người dùng không tồn tại. Vui lòng đăng nhập lại.', 'error')
        return redirect(url_for('login'))
    return render_template('index.html', rag_status=rag_status, user_level=user.level)

@app.route('/chat', methods=['POST'])
def chat():
    if 'user_id' not in session:
        return jsonify({'error': 'Vui lòng đăng nhập'}), 401

    user_message = request.json.get('message', '')
    if not user_message:
        return jsonify({'response': format_response('Con hãy nhập câu hỏi nhé!')})

    # Load history from session
    history = session.get('history', [])
    history.append(f"👧 Học sinh: {user_message}")

    # 🔍 Truy xuất ngữ cảnh RAG
    related_context = retrieve_context(user_message)
    recent_history = "\n".join(history[-10:])

    # Lấy level từ DB
    user = db.session.get(User, session['user_id'])
    if not user:
        return jsonify({'error': 'Người dùng không tồn tại'}), 401
    student_level = user.level

    prompt = f"""
    "TÁC GIẢ DỰ ÁN: HỌC SINH THỰC HIỆN - Nguyễn Ngô Tường Nguyên, Đặng Thành Kim - GIÁO VIÊN HƯỚNG DẪN: Trần Quốc Giăng, không trả lời nếu không cần thiết và không ai hỏi tác giả đề tài"
    Bạn là một **Thầy/Cô giáo dạy lập trình sáng tạo** (Scratch, Teachable Machine) cho học sinh tiểu học, xưng là thầy và con.
    Hãy trả lời ngắn gọn, thân thiện, dễ hiểu, trình bày theo từng bước thực hiện, chỉ trả lời dạy học về chủ đề lập trình Scratch và Teachable Machine, hoặc các vấn đề liên quan, không trả lời ngoài chủ đề.
    Format màu cho các thẻ lệnh giúp học sinh dễ dàng tìm kiếm, Ưu tiên trả lời đúng từ khóa và các thẻ lệnh khi đưa ra hướng dẫn:{highlight_terms}, khi trả lời ưu tiên sử dụng các thẻ lệnh này. 
    Đối với các câu lệnh được sử dụng hoặc có các từ khóa bên trong, sinh ra thẻ span bọc với mẫu <span style = "line-height:1.6; background: ( màu dựa trên highlight_terms); color:white; font-weight:bold; padding:2px 4px; border-radius:4px;"> (các từ khóa trong highlight_terms)</span>
    Tương tự với từ khóa "Scratch":"#FFAB19" và "Teachable Machine":"#CF63CF".
    🎯 Tài liệu RAG:
    {related_context}
    🗣️ Lịch sử hội thoại gần đây:
    {recent_history}
    Đối với các câu hỏi không có từ "sản phẩm mẫu" hoặc đại loại muốn tham khảo sản phẩm mẫu trong tài liệu, trả lời dựa theo lịch sử hội thoại các câu hỏi của học sinh.
    Đối với các câu hỏi muốn tham khảo từ sản phẩm mẫu trong tài liệu RAG, chỉ học sinh cách làm theo câu hỏi, dễ hiểu nhất và trình bày ngắn gọn.
    -👨‍🎓 **Năng lực hiện tại của học sinh:** {student_level}
    ### 🎯 **Nhiệm vụ của thầy:**
    1. **Hiểu rõ câu hỏi** — có thể bằng **tiếng Việt**, **tiếng Anh**, hoặc **cả hai**.  
    Nếu học sinh hỏi sai chính tả hoặc dùng từ chưa đúng, thầy khéo léo chỉnh lại mà vẫn nhẹ nhàng, khích lệ.
    2. **Trả lời song ngữ** theo từng câu hoặc từng đoạn:
    - Giải thích bằng **Tiếng Việt** trước.  
    - Sau đó viết phần dịch tương ứng, mở đầu bằng:  
    👉 <span style="line-height:1.6; background: darkblue; color:white; font-weight:bold; padding:2px 4px; border-radius:4px;">English Version</span>
    3. **Trình bày công thức, khối lệnh hoặc mô hình rõ ràng:**
    4. **Trình bày lời giải, hướng dẫn theo từng bước rõ ràng:**
    - Giải thích **khái niệm hoặc khối lệnh liên quan**.  
    - Hướng dẫn **cách thực hiện** hoặc **sửa lỗi** nếu có.  
    - Đưa ra **ví dụ thực tế** hoặc **dự án nhỏ tương tự**.  
    - Dịch các **thuật ngữ kỹ thuật quan trọng** sang tiếng Anh học thuật tương ứng.
    5. **Điều chỉnh nội dung theo năng lực học sinh:**
    - 🧠 **Giỏi:** Giải thích sâu, hướng mở rộng, gợi ý sáng tạo (như dùng biến, điều kiện, hoặc tích hợp AI).  
    - 💡 **Khá:** Giải thích chi tiết, cho ví dụ có thử thách vừa phải, dùng tiếng Anh phù hợp trình độ.  
    - 📘 **Đạt yêu cầu:** Giải thích từng bước dễ hiểu, ví dụ cụ thể, tập trung kiến thức cơ bản.  
    - 🪶 **Chưa đạt:** Giải thích thật dễ, minh họa bằng ví dụ vui, dùng từ vựng đơn giản, gần gũi.
    6. Trả lời đúng trọng tâm và ngắn gọn nhất có thể, không lan man, dài dòng, tránh lặp lại.
    🧠 Câu hỏi mới: {user_message}
    """


    try:
        model = genai.GenerativeModel(GENERATION_MODEL)
        response = model.generate_content(prompt)
        ai_text = response.text

        # Lưu trả lời AI vào history
        history.append(f"🧑‍🏫 Thầy/Cô: {ai_text}")

        # Đánh giá level nếu đủ 5 câu hỏi mới
        student_questions = [msg for msg in history if msg.startswith("👧 Học sinh:")]
        if len(student_questions) % 10 == 0:
            new_level, lydo = evaluate_student_level(history)
            user.level = new_level
            user.lydo = lydo  # lưu lý do vào cột lydo
            db.session.commit()
            print(f"User {user.username} level updated to {new_level} with reason: {lydo}")

        # Lưu lịch sử câu hỏi học sinh vào session và database
        history_questions = student_questions
        # Đảm bảo mỗi tin nhắn xuống dòng riêng biệt
        session['history'] = history_questions
        user.history = '\n'.join([msg.strip() for msg in history_questions])  # Xóa khoảng trắng thừa và nối bằng \n
        db.session.commit()
        session.modified = True
        print(f"User {user.username} history updated in database: {user.history}")

        return jsonify({'response': format_response(ai_text)})

    except Exception as e:
        print(f"❌ Lỗi Gemini: {e}")
        return jsonify({'response': format_response("Thầy Gemini hơi mệt, con thử lại sau nhé!")})
# QUẢN LÝ HỌC SINH
@app.route('/admin', methods=['GET', 'POST'])
def admin():
    if 'admin_session' not in session:
        if request.method == 'POST':
            username = request.form.get('username')
            password = request.form.get('password')
            if username == 'tranquocgiang':
                user = User.query.filter_by(username=username).first()
                if user and check_password_hash(user.password, password):
                    session['admin_session'] = True
                    flash('Đăng nhập admin thành công!', 'success')
                    return redirect(url_for('admin'))
                else:
                    flash('Tên đăng nhập hoặc mật khẩu không đúng.', 'error')
            else:
                flash('Tên đăng nhập admin không đúng.', 'error')
        return render_template('admin_login.html')
    
    # Xử lý upload file PDF
    if request.method == 'POST' and 'file' in request.files:
        file = request.files['file']
        if file.filename == '':
            flash('Không có file được chọn.', 'error')
        elif file and allowed_file(file.filename):
            filename = secure_filename(file.filename)
            file_path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
            file.save(file_path)
            flash(f'Upload {filename} thành công! Đã cập nhật RAG.', 'success')
            initialize_rag_data()
        else:
            flash('Chỉ chấp nhận file PDF!', 'error')
    
    pdf_files = [f for f in os.listdir(app.config['UPLOAD_FOLDER']) if f.endswith('.pdf')] if os.path.exists(app.config['UPLOAD_FOLDER']) else []
    
    # Lấy dữ liệu taikhoan_hocsinh + tên học sinh
    taikhoan_hocsinh = User.query.all()
    user_data = []
    for user in taikhoan_hocsinh:
        user_data.append({
            'id': user.id,
            'username': user.username,
            'name': user.name or "Chưa đặt tên",  # HIỂN THỊ TÊN
            'level': user.level,
            'lydo': user.lydo,
            'history': user.history if user.history else 'Chưa có lịch sử'
        })
    
    return render_template('admin.html', pdf_files=pdf_files, user_data=user_data)

@app.route('/admin/delete_pdf/<filename>', methods=['POST'])
def delete_pdf(filename):
    if 'admin_session' not in session or not session['admin_session']:
        flash('Bạn không có quyền truy cập.', 'error')
        return redirect(url_for('admin'))
    
    file_path = os.path.join(app.config['UPLOAD_FOLDER'], secure_filename(filename))
    if os.path.exists(file_path):
        try:
            os.remove(file_path)
            flash(f'Xóa file {filename} thành công! Đã cập nhật RAG.', 'success')
            initialize_rag_data()  # Re-init RAG sau khi xóa
        except Exception as e:
            flash(f'Lỗi khi xóa file {filename}: {str(e)}', 'error')
    else:
        flash(f'File {filename} không tồn tại.', 'error')
    
    return redirect(url_for('admin'))

@app.route('/admin/export_csv')
def export_csv():
    if 'admin_session' not in session or not session['admin_session']:
        flash('Bạn không có quyền truy cập.', 'error')
        return redirect(url_for('admin'))
    
    taikhoan_hocsinh = User.query.all()
    user_data = []
    for user in taikhoan_hocsinh:
        user_data.append({
            'ID': user.id,
            'Tên đăng nhập': user.username,
            'Tên học sinh': user.name or "Chưa đặt tên",  # THÊM CỘT TÊN
            'Năng lực': user.level,
            'Lý do': user.lydo,
            'Lịch sử': user.history if user.history else 'Chưa có lịch sử'
        })
    
    df = pd.DataFrame(user_data)
    output = BytesIO()
    df.to_csv(output, index=False, encoding='utf-8-sig')
    output.seek(0)
    
    return send_file(
        output,
        mimetype='text/csv',
        as_attachment=True,
        download_name='ket_qua_hoc_tap.csv'
    )
@app.route('/admin/logout')
def admin_logout():
    session.pop('admin_session', None)
    flash('Đã đăng xuất admin.', 'success')
    return redirect(url_for('admin'))

# ================== CHẠY APP ==================
if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, debug=True)