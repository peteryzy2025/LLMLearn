import os
from langchain_community.chat_models import ChatTongyi
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableBranch, RunnablePassthrough, RunnableLambda
from langchain_core.runnables.history import RunnableWithMessageHistory
from langchain_community.chat_message_histories import ChatMessageHistory

os.environ["DASHSCOPE_API_KEY"] = "sk-d84933834d374be9a7d814d79cbcad6e"
model = ChatTongyi(model="qwen-plus")

#创建记忆库
memory_storage = {}
def get_session_history(session_id:str):
    if session_id not in memory_storage:
        memory_storage[session_id] = ChatMessageHistory()
    return memory_storage[session_id]

#意图识别分类

classification_prompt = ChatPromptTemplate.from_template("请判断这条用户评价的意图，只输出一个单词：positive（好评）、negative（差评）或 neutral（中性）。\n评价内容：{input_text}")
classification_chain = classification_prompt | model | StrOutputParser()

#Translate Chain
translate_prompt = ChatPromptTemplate.from_template("请将这句话翻译成中文:{input_text}")
translate_chain = translate_prompt | model | StrOutputParser()

#Positive Chain
positive_prompt = ChatPromptTemplate.from_messages([
    ("system", "你是一个专业的客服助手。"),
    ("placeholder", "{chat_history}"), # 历史记录将插入这里
    ("human", "这是一条好评，请你给出回应：{text}")
])
positive_chain = positive_prompt | model | StrOutputParser()

#Negative Chain
negative_prompt = ChatPromptTemplate.from_messages([
    ("system", "你是一个专业的客服助手。"),
    ("placeholder", "{chat_history}"), # 历史记录将插入这里
    ("human", "这是一条差评，请分析用户的痛点并给出一个客服补偿建议：{text}")
])
negative_chain = negative_prompt | model | StrOutputParser()

# Neutral chain
neutral_prompt = ChatPromptTemplate.from_messages([
    ("system", "你是一个专业的客服助手。"),
    ("placeholder", "{chat_history}"), # 历史记录将插入这里
    ("human", "这是一条中性评价,请平和回复:{text}")
])
neutral_chain = neutral_prompt | model | StrOutputParser()


def check_result(x):
    if not x: return False
    return x

def get_validate_translation(x):
    if not x.get("input_text") or len(x["text"].strip()) == 0:
        return {**x, "input_text": "翻译失败"}
    else: return x


def route_logic(x):
    text = x["input_text"].lower().strip()
    if "bad" in text:
        return "Negative"
    elif "good" in text:
        return "Positive"
    else:
        return "Neutral"
#Full Chain
full_chain = (
    # "text" : translate_chain,
    # "original_data" : RunnablePassthrough() # {"original_data":{"input_text":"xxx"}},
    RunnablePassthrough.assign(
        sentiment=classification_chain,
        text=translate_chain
    )
    # Result:
    # {
    #     "text":"好",
    #     "input_text":"Good
    # }

    |
    RunnableBranch(
        # (lambda x : "bad" in x["input_text"].lower(),negative_chain), #此处传下来就可以直接访问到input_text
        # positive_chain
        (lambda x : "positive" in x['sentiment'].lower(),positive_chain),
        (lambda x : "negative" in x['sentiment'].lower(),negative_chain),
        # (lambda x : "neutral" in x['sentiment'].lower,neutral_chain) #坑点，最后一条只能传确定的chain
        neutral_chain
    )
    |
    RunnableLambda(check_result)
)

with_history_message = RunnableWithMessageHistory(
    full_chain,
    get_session_history,
    input_messages_key="input_text",
    history_messages_key="chat_history"
)
inputs = [
    {"input_text": "Good quality"},
    {"input_text": "Bad material, very disappointed"},
    {"input_text": "It's just okay"}
]
# result = full_chain.invoke({"input_text":"Good"})
result = full_chain.batch(inputs)
# print(result) batch 返回为list
i = 0
for re in result:
    i += 1
    # print(isinstance(re, RunnableBranch))
    print(f"==============这是第{i}个回答======================")
    print(re)
