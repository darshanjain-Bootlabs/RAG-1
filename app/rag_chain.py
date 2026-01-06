from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough


def create_rag_chain(vectorstore):

    retriever = vectorstore.as_retriever()

    def format_docs(docs):
        return "\n\n".join([doc.page_content for doc in docs])  
    
    prompt = ChatPromptTemplate.from_template(
        """
        Answer the question using ONLY the following context:

        {context}

        Question: {question}
        """
    )

    llm = ChatGroq(
        model="llama-3.1-8b-instant",
        temperature=0,
    )

    rag_chain = (
        {
            "context": retriever | format_docs,
            "question": RunnablePassthrough()
        }
        | prompt
        | llm
        | StrOutputParser()
    )
    return rag_chain