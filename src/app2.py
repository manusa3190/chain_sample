import chainlit as cl

from langgraph.prebuilt import create_react_agent
from langgraph.config import get_stream_writer # https://langchain-ai.github.io/langgraph/how-tos/streaming/#tool-updates

from langchain_core.tools import tool
from langchain_core.messages import HumanMessage, AIMessage
from langchain_core.runnables import RunnableConfig

from langchain_openai import ChatOpenAI

from dotenv import load_dotenv

# .envからAPIキーを読み込む
load_dotenv()

# ツールの定義
@tool
def calculator(expression: str) -> float:
    """数式を計算します"""
    try:
        print(expression)
        return eval(expression)
    except Exception as e:
        return str(e)

@tool
def stream_generator_message(expression: str):
    """1秒おきに現在時刻を取得します"""
    import time
    from datetime import datetime

    def generator():
        while True:
            yield datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            time.sleep(1)


    print("stream_generator_messageが呼び出された")
    writer = get_stream_writer()
    for message in generator():
        writer(f"現在時刻は{message}です")

# LangGraphのReActエージェントを作成
agent = create_react_agent(
    model=ChatOpenAI(model="gpt-4o-mini"),
    tools=[calculator, stream_generator_message],
    prompt="あなたは数学の専門家です。"
)

@cl.on_chat_start
async def on_chat_start():
    cl.user_session.set("agent", agent)

@cl.on_message
async def on_message(message: cl.Message):
    try:
        # セッションIDを使用してスレッド管理
        config = RunnableConfig(configurable={"thread_id": cl.context.session.id})
        
        # Chainlitのメッセージを作成
        msg = cl.Message(content="")
        
        # エージェントをストリーミング実行（カスタムデータも含む）
        async for stream_mode, chunk in agent.astream(
            {"messages": [HumanMessage(content=message.content)]}, 
            config=config,
            stream_mode=["messages", "custom"] # https://langchain-ai.github.io/langgraph/how-tos/streaming/
        ):
            if stream_mode == "custom":
                # カスタムデータ（ツールからのストリーミング）を処理
                await msg.stream_token(str(chunk)+"\n")

            elif stream_mode == "messages":
                llm_token, metadata = chunk
                # トークンとメタデータを正しく処理
                if isinstance(llm_token, AIMessage) and llm_token.content:
                    if isinstance(llm_token.content, str):
                        await msg.stream_token(llm_token.content)
        
        # メッセージを送信
        await msg.send()
        
    except Exception as e:
        print(f"Error: {e}")  # デバッグ用
        error_msg = cl.Message(content=f"エラーが発生しました: {str(e)}")
        await error_msg.send()
