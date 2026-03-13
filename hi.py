import os
from langchain_community.chat_models import ChatTongyi
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser


os.environ["DASHSCOPE_API_KEY"] = "sk-d84933834d374be9a7d814d79cbcad6e"

model = ChatTongyi(model="qwen-plus")
#Step1：翻译
translate_prompt = ChatPromptTemplate.from_template("把这句话翻译成英文:{text}")
translate_chain = translate_prompt | model | StrOutputParser()

#Step2: 润色
polish_prompt = ChatPromptTemplate.from_template("将这段英文润色得更地道，像母语使用者写的一样: {english_text}")
polish_chain = polish_prompt | model | StrOutputParser()

#Step3 :转回中文
callback_prompt = ChatPromptTemplate.from_template("将这段英文翻译成中文: {english_text}")
callback_chain = callback_prompt | model | StrOutputParser()
#Step3 (LCEL串联)
# full_chain = (
#     {"english_text": translate_chain}
#     | polish_chain
# )
full_chain = (
    {"english_text":translate_chain} |
     polish_chain |
    (lambda polish_result:{"english_text":polish_result}) |
     callback_chain

)
result = full_chain.invoke({"text": "我今天在图书馆看书，感觉很棒。"})
print(f"最终中文返回结果: {result}")