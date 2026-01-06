from dotenv import load_dotenv
load_dotenv()

from app.loader import load_web_content
from app.rag_chain import create_rag_chain
from app.spitter import split_documents
from app.vectorstore import create_vectorstore  

WEBSITE_URL = "https://www.cio.com/article/2150142/10-ways-to-prevent-shadow-ai-disaster.html"

def main():
    documents = load_web_content(WEBSITE_URL)
    split_docs = split_documents(documents)
    vectorstore = create_vectorstore(split_docs)
    rag_chain = create_rag_chain(vectorstore)
    
    while True:
        query = input("Enter your question (or 'exit' to quit): ")
        if query.lower() == 'exit':
            break

        answer = rag_chain.invoke(query)
        print(f"\nAnswer: {answer}\n")


if __name__ == "__main__":
    main()