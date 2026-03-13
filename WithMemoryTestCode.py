import os
from langchain_community.chat_models import ChatTongyi
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableBranch, RunnablePassthrough, RunnableLambda
from langchain_core.runnables.history import RunnableWithMessageHistory
from langchain_community.chat_message_histories import ChatMessageHistory

os.environ["DASHSCOPE_API_KEY"] = "sk-d84933834d374be9a7d814d79cbcad6e"
model = ChatTongyi(model="qwen-plus")

# 1. 记忆库管理
memory_storage = {}

def get_session_history(session_id: str):
    if session_id not in memory_storage:
        memory_storage[session_id] = ChatMessageHistory()
    return memory_storage[session_id] # 确保这里始终返回对象

# 2. 意图分类链
classification_prompt = ChatPromptTemplate.from_template(
    "请判断这条用户评价的意图，只输出一个单词：positive（好评）、negative（差评）或 neutral（中性）。\n评价内容：{input_text}"
)
classification_chain = classification_prompt | model | StrOutputParser()

# 3. 翻译链
translate_prompt = ChatPromptTemplate.from_template("请将这句话翻译成中文:{input_text}")
translate_chain = translate_prompt | model | StrOutputParser()

# 4. 业务处理链 (都加入了 {chat_history} 占位符)
def get_prompt_with_history(template_str):
    return ChatPromptTemplate.from_messages([
        ("system", "你是一个专业的客服助手。"),
        ("placeholder", "{chat_history}"),
        ("human", template_str)
    ])

positive_chain = get_prompt_with_history("这是一条好评，请你给出回应：{text}") | model | StrOutputParser()
negative_chain = get_prompt_with_history("这是一条差评，请分析用户的痛点并给出一个客服补偿建议：{text}") | model | StrOutputParser()
neutral_chain = get_prompt_with_history("这是一条中性评价，请平和回复：{text}") | model | StrOutputParser()

# 5. 全链路组装
# 注意：assign 传入的 text=translate_chain 会自动获取输入中的 input_text
full_chain = (
    RunnablePassthrough.assign(
        sentiment=classification_chain,
        text=translate_chain
    )
    | RunnableBranch(
        (lambda x: "positive" in x['sentiment'].lower(), positive_chain),
        (lambda x: "negative" in x['sentiment'].lower(), negative_chain),
        neutral_chain
    )
)

# 6. 加入记忆包装器
with_history = RunnableWithMessageHistory(
    full_chain,
    get_session_history,
    input_messages_key="input_text",
    history_messages_key="chat_history"
)

# 7. 测试多轮对话
# config = {"configurable": {"session_id": "user_001"}}
#
# print("--- 第 1 轮：输入评价 ---")
# print(with_history.invoke({"input_text": "我买的手机质量非常好！"}, config=config))
#
# print("\n--- 第 2 轮：追问细节 (AI 应该记得刚才提到手机) ---")
# print(with_history.invoke({"input_text": "那你能推荐一款配套的手机壳吗？"}, config=config))
print("客服系统已启动！输入 'exit' 即可退出。")
config = {"configurable": {"session_id": "user_001"}}

while True:
    user_input = input("\n你: ")

    # 退出条件
    if user_input.lower() in ["exit", "quit", "退出"]:
        print("客服: 再见！")
        break

    # 传入用户输入到链条中
    response = with_history.invoke({"input_text": user_input}, config=config)
    print(f"客服: {response}")