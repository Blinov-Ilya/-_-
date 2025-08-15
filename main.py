import os
import json
import logging
import requests
import pdfplumber
from bs4 import BeautifulSoup
from urllib.parse import urljoin

from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint
from langchain_core.prompts import ChatPromptTemplate
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings

from telegram import Update
from telegram.ext import ApplicationBuilder, CommandHandler, MessageHandler, filters, ContextTypes

logging.basicConfig(level=logging.INFO)

TELEGRAM_TOKEN = "7438931577:AAFDzMirRwt49xcFE8J-lBO1NWvKhzjvR-o"
HF_TOKEN = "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"
HEADERS = {"User-Agent": "Mozilla/5.0"}

# ---------- 1. Сбор данных ----------
def get_html(url):
    r = requests.get(url, headers=HEADERS)
    r.raise_for_status()
    return r.text

def extract_text_content(html):
    soup = BeautifulSoup(html, "html.parser")
    for tag in soup(["script", "style"]):
        tag.decompose()
    return soup.get_text(" ", strip=True)

def find_plan_link(html, base_url):
    soup = BeautifulSoup(html, "html.parser")
    for a in soup.find_all("a", href=True):
        if "учебный план" in a.get_text(strip=True).lower():
            return urljoin(base_url, a["href"])
    return None

def parse_pdf_plan(pdf_path):
    text_data = []
    with pdfplumber.open(pdf_path) as pdf:
        for page in pdf.pages:
            txt = page.extract_text()
            if txt:
                text_data.append(txt)
    return "\n".join(text_data)

def download_file(url, folder="plans"):
    os.makedirs(folder, exist_ok=True)
    filename = url.split("/")[-1].split("?")[0]
    path = os.path.join(folder, filename)
    r = requests.get(url, headers=HEADERS)
    r.raise_for_status()
    with open(path, "wb") as f:
        f.write(r.content)
    return path

def collect_program_data():
    programs = {
        "AI": "https://abit.itmo.ru/program/master/ai",
        "AI Product": "https://abit.itmo.ru/program/master/ai_product"
    }
    
    dataset = {}
    for name, url in programs.items():
        html = get_html(url)
        page_text = extract_text_content(html)
        
        plan_url = find_plan_link(html, url)
        plan_text = ""
        if plan_url:
            pdf_path = download_file(plan_url)
            plan_text = parse_pdf_plan(pdf_path)
        
        dataset[name] = {
            "page_text": page_text,
            "study_plan": plan_text
        }
    
    with open("programs_data.json", "w", encoding="utf-8") as f:
        json.dump(dataset, f, ensure_ascii=False, indent=2)
    
    return dataset

# ---------- 2. Векторизация ----------
def build_vectorstore(dataset):
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    
    documents = []
    for prog_name, content in dataset.items():
        combined_text = f"{prog_name}\n\nОписание:\n{content['page_text']}\n\nУчебный план:\n{content['study_plan']}"
        for chunk in text_splitter.split_text(combined_text):
            documents.append({"text": chunk, "metadata": {"program": prog_name}})
    
    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    faiss_store = FAISS.from_texts(
        [d["text"] for d in documents],
        embeddings,
        metadatas=[d["metadata"] for d in documents]
    )
    faiss_store.save_local("programs_index")
    return faiss_store

# ---------- 3. LLM цепочка ----------
def create_bot_chain():
    llm = HuggingFaceEndpoint(
        repo_id="mistralai/Mistral-7B-Instruct-v0.3",
        huggingfacehub_api_token=HF_TOKEN,
    )
    chat_model = ChatHuggingFace(llm=llm)
    
    prompt = ChatPromptTemplate.from_messages([
        ("system", "Ты консультант для абитуриентов. Отвечай только на основе предоставленных данных об этих магистратурах: {context}"),
        ("human", "{question}")
    ])
    
    return prompt | chat_model

def ask_question(chain, retriever, question):
    docs = retriever.get_relevant_documents(question)
    context = "\n\n".join(d.page_content for d in docs)
    response = chain.invoke({"context": context, "question": question})
    return response.content

# ---------- 4. Telegram-бот ----------
async def start(update: Update, context: ContextTypes.DEFAULT_TYPE):
    await update.message.reply_text("Привет! Я помогу тебе разобраться с магистратурами ITMO AI и AI Product. Задай свой вопрос!")

async def handle_message(update: Update, context: ContextTypes.DEFAULT_TYPE):
    user_question = update.message.text
    answer = ask_question(context.bot_data["chain"], context.bot_data["retriever"], user_question)
    await update.message.reply_text(answer)

def main():
    # Если нет готового индекса — парсим и строим
    if not os.path.exists("programs_index"):
        data = collect_program_data()
        build_vectorstore(data)
    
    retriever = FAISS.load_local(
        "programs_index",
        HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2"),
        allow_dangerous_deserialization=True
    ).as_retriever()
    
    chain = create_bot_chain()

    print("Starting bot with token:", TELEGRAM_TOKEN[:5] + "...")
    app = ApplicationBuilder().token(TELEGRAM_TOKEN).build()
    app.bot_data["retriever"] = retriever
    app.bot_data["chain"] = chain
    
    app.add_handler(CommandHandler("start", start))
    app.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, handle_message))
    
    app.run_polling()

if __name__ == "__main__":
    main()
