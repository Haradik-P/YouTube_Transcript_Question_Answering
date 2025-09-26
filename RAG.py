import streamlit as st
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from dotenv import load_dotenv
from youtube_transcript_api import YouTubeTranscriptApi, TranscriptsDisabled
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableParallel, RunnablePassthrough, RunnableLambda

load_dotenv()

# Streamlit app UI
st.title("YouTube Transcript Question Answering")

video_id = st.text_input("Enter YouTube Video ID", value="YUJC3ojZorI")
question = st.text_input("Enter your question:")

if st.button("Get Answer") and video_id and question:
    try:
        api = YouTubeTranscriptApi()  # create an instance
        transcript_list = api.fetch(video_id)  # call fetch on instance
        transcript_text = " ".join([t.text for t in transcript_list])
    except TranscriptsDisabled:
        st.error("No captions available for this video.")
        st.stop()

    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    chunks = splitter.create_documents([transcript_text])

    embedding = OpenAIEmbeddings()
    vector_store = FAISS.from_documents(chunks, embedding)

    # retriever
    retriever = vector_store.as_retriever(search="similarity", search_kwargs={"k": 4})
    llm = ChatOpenAI()

    prompt = PromptTemplate(
        template="""You are a helpful Assistant.
Answer Only from the provided transcript context.
if the context is insufficent, just say don't know.
{context}
Question:{question}
""",
        input_variables=['context', 'question']
    )

    retriever_text = retriever.invoke(question)

    def format_docs(retriever_text):
        context_text = "\n\n".join(doc.page_content for doc in retriever_text)
        return context_text

    context_text = format_docs(retriever_text)
    final_prompt = prompt.invoke({"context": context_text, "question": question})
    answer = llm.invoke(final_prompt)

    st.markdown("### Answer:")
    st.write(answer.content)