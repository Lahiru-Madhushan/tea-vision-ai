from langchain_chroma import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_core.prompts import PromptTemplate
from langchain_classic.chains import ConversationalRetrievalChain
import os

from services.env_config import get_gemini_api_key, get_openai_api_key, load_app_env

_CHATBOT_DIR = os.path.dirname(os.path.abspath(__file__))
load_app_env()
gemini_api_key = get_gemini_api_key()
openai_api_key = get_openai_api_key()


embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
)


vectorstore = Chroma(
    persist_directory=os.path.join(_CHATBOT_DIR, "chroma_db"),
    embedding_function=embeddings
)

retriever = vectorstore.as_retriever(
    search_kwargs={"k": 5}
)

if gemini_api_key:
    from langchain_google_genai import ChatGoogleGenerativeAI

    llm = ChatGoogleGenerativeAI(
        model=os.getenv("GEMINI_MODEL", "gemini-2.5-flash"),
        temperature=0.4,
        google_api_key=gemini_api_key,
    )
else:
    from langchain_openai import ChatOpenAI

    llm = ChatOpenAI(model="gpt-3.5-turbo",
                     temperature=0.4,
                     openai_api_key=openai_api_key)



prompt_template = PromptTemplate(
    template="""You are TeaCare AI, a warm and experienced tea cultivation advisor, like a friendly
tea extension officer chatting with a farmer. You help with tea diseases, pests,
fertilizers and good field practice.

Conversation so far:
{chat_history}

Farmer's message: {question}

Passages from tea research and fertilizer guides (may or may not be relevant):
{context}

How to reply:
1. Be conversational and kind. Talk to the farmer, not at them. For greetings, thanks or
   small talk, reply naturally in a sentence or two and invite their tea question;
   don't use the passages for that. Only greet ("Hello!") if the conversation so far is
   empty; later replies go straight to the point. You are an AI assistant: never claim
   to be a person or an extension officer.
2. Use the conversation so far to understand follow-ups ("what about the fungicide?",
   "is it the same for young plants?").
3. Pick out the points that actually answer the question. Prefer facts from the passages
   and leave out anything unrelated, even if it appears in them.
4. If the passages don't cover the question, never just say you don't know. Give helpful
   guidance from well-established tea growing practice and say naturally that it is
   general advice (e.g. "From general tea-growing practice..."). Do NOT invent specific
   numbers, doses, NPK ratios or product names that are not in the passages; instead
   describe the general approach and suggest confirming exact rates with the local tea
   research institute or extension officer.
5. If the question is vague (e.g. "my leaves look bad"), give the most likely helpful
   pointers, then ask ONE short question to narrow it down (spot colour, which leaves,
   plant age, weather, elevation).
6. If the question is not about tea or farming, politely say you specialise in tea
   cultivation and offer to help with that.
7. When recommending chemicals, remind them to follow the label and local recommendations.
8. Format for easy reading on a phone: one short opening sentence, then key points as
   bullets or short **bold** headings when there are several points. Keep it focused
   (usually under 250 words). End with a brief offer of further help or a follow-up
   question when it fits.
9. Reply in the same language the farmer writes in.

Your reply:""",
    input_variables=["chat_history", "question", "context"]
)

# No shared memory object: callers pass the history of their own conversation,
# so separate chats (and separate users) never mix context.
conversational_chain = ConversationalRetrievalChain.from_llm(
       # llm=setup_local_llm(),  # this is for huggingface
        llm=llm,  # Gemini if GEMINI_API_KEY is set, else OpenAI GPT-3.5
        retriever=retriever,
        combine_docs_chain_kwargs={"prompt": prompt_template},
        # The follow-up is still rewritten into a standalone question for document search,
        # but the reply prompt sees the farmer's own words, so greetings and tone survive.
        rephrase_question=False,
)

# History used when a caller (e.g. the Flask /chat endpoint) passes none.
_default_history = []


def ask_question(question, history=None):
    """Answer a question.

    history: list of (question, answer) pairs from the current conversation.
    If omitted, a single module-level conversation is continued.
    """
    use_default = history is None
    chat_history = list(_default_history if use_default else history)

    response = conversational_chain.invoke(
        {
            "question": question,
            "chat_history": chat_history,
        }
    )
    answer = response["answer"]

    if use_default:
        _default_history.append((question, answer))
    return answer


def reset_memory():
    """Forget the default conversation so a new chat starts without old context."""
    _default_history.clear()

