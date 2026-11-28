from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_groq import ChatGroq  # Ya ChatOpenAI / ChatOllama

# 1. Components banayein
prompt = ChatPromptTemplate.from_template("{topic} par ek 2-line ka joke sunao.")

llm = ChatGroq(model="llama-3.1-8b-instant")

parser = StrOutputParser()

joke_chain = prompt | llm | parser


result = joke_chain.invoke({"topic": "Programming"})
print(result)