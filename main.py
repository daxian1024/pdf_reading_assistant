import os
import textwrap
from typing import List
from dotenv import load_dotenv
from langchain_openai import OpenAIEmbeddings
from langchain_openai import ChatOpenAI
from langchain_chroma import Chroma
from langchain_core.messages import HumanMessage, AIMessage
from langchain_core.runnables import RunnableLambda, RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import MessagesPlaceholder
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import PyPDFLoader, DirectoryLoader

load_dotenv()

class PDFReadingAssistant:
    def __init__(self, pdf_path: str = None, pdf_dir: str = None):
        
        self.model_building()

        self.documents = self._load_document(pdf_path, pdf_dir)
        self.chunks = self._split_documents(self.documents)

        # for i, chunk in enumerate(self.chunks):
        #     print(chunk)
        #     print("-" * 50)
        #向量数据库
        self.vector_store = self._create_vector_store(self.chunks)  

        self.retriever = self._create_retriever(self.vector_store)

        self.rag_chain = self._create_rag_chain()

        self.chat_history = []

    def model_building(self):
        # 初始化embedidings模型和语言模型
        self.embeddings = OpenAIEmbeddings(
            model="text-embedding-3-small",
            openai_api_key=os.getenv("OPENAI_API_KEY"),
            base_url=os.getenv("OPENAI_BASE_URL")
        )
        self.llm = ChatOpenAI(
            model="gpt-3.5-turbo",
            openai_api_key=os.getenv("OPENAI_API_KEY"),
            base_url=os.getenv("OPENAI_BASE_URL"),
            temperature=0.3
        )
        print("已初始化嵌入模型和语言模型")

    def _load_document(self, pdf_path: str, pdf_dir: str) -> List[Document]:
        documents = []
        
        if pdf_path:
            loader = PyPDFLoader(pdf_path)
            documents.extend(loader.load())
            print(f"已加载文件: {pdf_path}")
        elif pdf_dir:
            loader = DirectoryLoader(
                pdf_dir, 
                glob="**/*.pdf", 
                show_progress=True, 
                loader_cls=PyPDFLoader
            )
            documents.extend(loader.load())
            print(f"已加载文档目录: {pdf_dir}")
        
        print(f"总共加载文档: {len(documents)} 个")
        # for page in documents:
        #     print(f"页码：{page.metadata['page']}")
        #     print(f"内容预览：{page.page_content[:200]}...\n")
        #     print("-" * 50)
        return documents
    
    def _split_documents(self, documents: List[Document]) -> list[Document]:
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=400,
            chunk_overlap=50,
            separators=["\n\n", "\n", "。", ".", " ", ""]
        )
        chunks = splitter.split_documents(self.documents)
        print(f"已分割文档: {len(chunks)} 个块")
        return chunks

    def _create_vector_store(self, chunks: List[Document]):
        vector_store = Chroma.from_documents(
            documents=chunks,
            embedding=self.embeddings,
            persist_directory="./pdf_assistant_db"
        )
        print("已创建向量数据库")
        return vector_store
    
    def _create_retriever(self, vector_store: Chroma):
        retriever = vector_store.as_retriever(
            search_type="mmr",
            search_kwargs={"k": 4, "fetch_k": 15}
        )
        print("已创建检索器")
        return retriever

    def _format_docs_with_source(self, docs: List[Document]) -> str:
        """格式化文档，包含来源信息"""
        
        # for page in docs:
        #     print(f"页码：{page.metadata['page']}")
        #     print(f"内容预览：{page.page_content[:200]}...\n")
        #     print("-" * 50)
        formatted = []
        for i, doc in enumerate(docs):
            source = doc.metadata.get("source", "未知来源")
            page = doc.metadata.get("page", "?")
            formatted.append(
                f"[片段 {i + 1} | 来源: {os.path.basename(source)} | 第 {page + 1} 页]\n"
                f"{doc.page_content}"
            )
        # print(formatted)
        return "\n\n---\n\n".join(formatted)
    
    def _create_rag_chain(self):
        prompt = ChatPromptTemplate.from_messages([
            ("system", """你是一个专业的 PDF 文档阅读助手。你的任务是根据提供的文档内容回答用户问题。

            规则：
            1. 只使用提供的文档内容回答问题
            2. 如果文档中没有相关信息，请诚实告知
            3. 在回答时，请指出信息来源（如"根据第X页..."）
            4. 回答要准确、简洁、有条理

            参考文档：
            {context}"""),
            MessagesPlaceholder(variable_name="chat_history"),
            ("human", "{question}")
        ])

        # def debug_print(text):
        #     print("\n--- 管道实时输出内容 ---")
        #     print(text["context"])
        #     print("----------------------\n")
        #     return text # 记得返回，否则下游拿不到数据
        
        chain = (
            {
                "context": self.retriever | self._format_docs_with_source,
                "question": RunnablePassthrough(),
                "chat_history": lambda x : self.chat_history
            }
            # | RunnableLambda(debug_print)
            | prompt
            | self.llm
            | StrOutputParser()
        )

        print("已创建RAG链")
        return chain
    
    def ask(self, question: str) -> str:
        answer = self.rag_chain.invoke(question)
        self.chat_history.append(HumanMessage(content=question))
        self.chat_history.append(AIMessage(content=answer))

        if len(self.chat_history) > 10:  # 保持聊天历史的长度
            self.chat_history = self.chat_history[-10:]

        return answer

    def clear_history(self):
        self.chat_history = []
        print("聊天历史已清除")

def main():
    # 示例用法
    assistant = PDFReadingAssistant(pdf_dir="./documents")
    
    print("\n💡 提示：输入问题开始对话，输入 'quit' 退出，输入 'clear' 清除历史\n")
    while True:
        question = input("请输入你的问题：").strip()
        
        if not question:
            print("请输入有效的问题！")
            continue
        elif question.lower() == "quit":
            print("退出助手，感谢使用！")
            break
        elif question.lower() == "clear":
            assistant.clear_history()
            print("聊天历史已清除！")
            continue

        response = assistant.ask(question)
        print(f"助手回答：{response}\n")
        print("-" * 50)

if __name__ == "__main__":
    main()