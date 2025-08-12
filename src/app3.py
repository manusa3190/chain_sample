import os
from queue import Queue
import time
import threading

import chainlit as cl

from langgraph.prebuilt import create_react_agent
from langgraph.config import get_stream_writer # https://langchain-ai.github.io/langgraph/how-tos/streaming/#tool-updates

from langchain_core.tools import tool
from langchain_core.messages import HumanMessage, AIMessage
from langchain_core.runnables import RunnableConfig

from langchain_openai import ChatOpenAI

import paho.mqtt.client as mqtt
from dotenv import load_dotenv

# .envからAPIキーを読み込む
load_dotenv()

#################
# MQTT周りの設定  #
#################

# shiftr.io 設定
MQTT_BROKER = str(os.getenv("MQTT_BROKER"))
MQTT_PORT = int(os.getenv("MQTT_PORT") or 1883)
MQTT_USERNAME = os.getenv("MQTT_USERNAME")
MQTT_PASSWORD = os.getenv("MQTT_PASSWORD")
print(MQTT_BROKER, MQTT_PORT, MQTT_USERNAME, MQTT_PASSWORD)
if (MQTT_BROKER or MQTT_PORT or MQTT_USERNAME or MQTT_PASSWORD) is None:
    raise ValueError("MQTT_BROKER, MQTT_PORT, MQTT_USERNAME, MQTT_PASSWORD is not set")


message_queue: Queue[str] = Queue(100)
mqtt_initialized = False

client = mqtt.Client(
    callback_api_version=mqtt.CallbackAPIVersion.VERSION2, # type: ignore
    client_id="chainlit-langgraph-client"
)


def mqtt_on_connect(client: mqtt.Client, userdata, flags, reason_code, properties):
    """MQTT接続時のコールバック関数"""
    print("MQTT接続成功")
    client.subscribe("respond/+/+")

    # ここでは例として、1秒ごとに現在時刻をMQTTにパブリッシュする
    def publish_message():
        count = 0
        while True:
            client.publish("respond/device1/count", f"{count}")
            count += 1
            time.sleep(1)

    thread = threading.Thread(target=publish_message)
    thread.start()

def mqtt_on_message(client, userdata, msg):
    """MQTT メッセージ受信時のコールバック関数"""
    topic = msg.topic
    value = msg.payload.decode('utf-8')
    print(f"MQTT受信: {topic} -> {value}")
    message_queue.put(f"{topic} -> {value}")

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

@tool
def get_count():
    """カウント（count）を取得します"""
    # このツールが呼び出されるまでにQueueに蓄積されたデータを削除する
    while not message_queue.empty():
        message_queue.get_nowait()

    # このあと、Queueに蓄積されたデータを順次取得してストリーミングで返す
    writer = get_stream_writer()
    while True:
        message = message_queue.get()
        writer(message)

# LangGraphのReActエージェントを作成
agent = create_react_agent(
    model=ChatOpenAI(model="gpt-4o-mini"),
    tools=[calculator, stream_generator_message, get_count],
    prompt="あなたは数学の専門家です。"
)

@cl.on_chat_start
async def on_chat_start():
    cl.user_session.set("agent", agent)

    """Chainlit セッション開始時の処理"""
    global client, mqtt_initialized
    
    # MQTT接続が未初期化の場合のみ接続処理を実行
    if not mqtt_initialized:
        mqtt_initialized = True
        
        client.on_connect = mqtt_on_connect
        client.on_message = mqtt_on_message
        client.username_pw_set(MQTT_USERNAME, MQTT_PASSWORD)
        
        try:
            client.connect(MQTT_BROKER, MQTT_PORT, 60)
            client.loop_start()
        except Exception as e:
            print(f"MQTT接続エラー: {e}")
            mqtt_initialized = False  # エラー時はフラグをリセット
        
    welcome_msg = cl.Message(content="チャットエージェントが起動しました！\nhttps://electrium.cloud.shiftr.io/")
    await welcome_msg.send()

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
