import asyncio
import os
import tempfile

from fastapi import FastAPI, File, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware

from aiogram import Bot, Dispatcher, F
from aiogram.filters import CommandStart
from aiogram.types import (
    KeyboardButton, Message, ReplyKeyboardMarkup, Update, WebAppInfo,
)

from analyzer import AnalyzerError, analyze_image

BOT_TOKEN = os.getenv("BOT_TOKEN", "")
MINIAPP_URL = os.getenv("MINIAPP_URL", "")
WEBHOOK_URL = os.getenv("WEBHOOK_URL", "")

app = FastAPI(title="Face Analysis API")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/")
async def root():
    return {"ok": True, "service": "face-api"}


@app.post("/analyze")
async def analyze(file: UploadFile = File(...)):
    suffix = os.path.splitext(file.filename or "photo.jpg")[1] or ".jpg"
    tmp = tempfile.NamedTemporaryFile(delete=False, suffix=suffix)
    try:
        tmp.write(await file.read())
        tmp.close()
        return analyze_image(tmp.name)
    except AnalyzerError as e:
        return {"ok": False, "error": str(e)}
    except Exception:
        return {"ok": False, "error": "Не удалось обработать фото."}
    finally:
        try:
            os.remove(tmp.name)
        except Exception:
            pass


# ================= TELEGRAM BOT (webhook) =================

bot = None
dp = None

if BOT_TOKEN:
    bot = Bot(token=BOT_TOKEN)
    dp = Dispatcher()

    def get_main_keyboard() -> ReplyKeyboardMarkup:
        rating_btn = KeyboardButton(text="✨ Оценка")
        lab_btn = KeyboardButton(text="🧪 Лаборатория")
        if MINIAPP_URL.startswith("https://"):
            rating_btn = KeyboardButton(text="✨ Оценка", web_app=WebAppInfo(url=MINIAPP_URL))
            lab_btn = KeyboardButton(text="🧪 Лаборатория", web_app=WebAppInfo(url=MINIAPP_URL + "?view=lab"))
        return ReplyKeyboardMarkup(
            keyboard=[
                [rating_btn, lab_btn],
                [KeyboardButton(text="👥 Рефералы"), KeyboardButton(text="👤 Личный кабинет")],
            ],
            resize_keyboard=True,
            input_field_placeholder="Выбери действие...",
        )

    @dp.message(CommandStart())
    async def cmd_start(message: Message):
        await message.answer(
            "Привет! Я — бот анализа лица 🌌\n\n"
            "✨ Оценка — честный разбор пропорций с тиром и метриками\n"
            "🧪 Лаборатория — гайды: отёки, акне, скулы, брови и ещё 6 тем\n"
            "👥 Рефералы — приведи друга и получи бонус\n"
            "👤 Личный кабинет — твоя статистика\n\n"
            "Выбирай действие на клавиатуре ниже 👇",
            reply_markup=get_main_keyboard(),
        )

    @dp.message(F.text == "👥 Рефералы")
    async def referrals(message: Message):
        await message.answer(
            "👥 Реферальная программа\n\n"
            "Приглашай друзей и получай +3 бесплатных анализа за каждого.\n"
            "Твоя ссылка скоро появится 🔧",
        )

    @dp.message(F.text == "👤 Личный кабинет")
    async def cabinet(message: Message):
        await message.answer(
            "👤 Личный кабинет\n\n"
            "Анализов сегодня: 0/3\n"
            "История отчётов скоро появится 🔧",
        )

    @app.post("/tg/webhook")
    async def tg_webhook(request: Request):
        try:
            data = await request.json()
            update = Update(**data)
            asyncio.create_task(dp.feed_update(bot, update))
        except Exception:
            pass
        return {"ok": True}

    @app.on_event("startup")
    async def setup_webhook():
        if WEBHOOK_URL:
            try:
                await bot.set_webhook(WEBHOOK_URL, drop_pending_updates=True)
            except Exception:
                pass
