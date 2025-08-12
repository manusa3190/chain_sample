import chainlit as cl

from langgraph.prebuilt import create_react_agent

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

# LangGraphのReActエージェントを作成
agent = create_react_agent(
    model=ChatOpenAI(model="gpt-4o-mini"),
    tools=[calculator],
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
        async for llm_token, metadata in agent.astream(
            {"messages": [HumanMessage(content=message.content)]}, 
            config=config,
            stream_mode="messages" # https://langchain-ai.github.io/langgraph/how-tos/streaming/
        ):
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
