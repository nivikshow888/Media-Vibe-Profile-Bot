"""Telegram-бот «Упаковка профиля» для Mediavibe Academy.

Проводит анкету из 5 вопросов (после каждого ответа AI предлагает уточнённые
варианты), принимает скриншот Instagram-профиля и делает разбор по золотой
формуле шапки с готовыми вариантами.

Запуск: задайте переменные окружения TELEGRAM_BOT_TOKEN и ANTHROPIC_API_KEY,
затем `python bot.py`. Подробно — в README.md.
"""

import asyncio
import base64
import json
import logging
import os
import re

from aiogram import Bot, Dispatcher, F, Router
from aiogram.filters import CommandStart
from aiogram.fsm.context import FSMContext
from aiogram.fsm.state import State, StatesGroup
from aiogram.fsm.storage.memory import MemoryStorage
from aiogram.types import (
    CallbackQuery,
    InlineKeyboardButton,
    InlineKeyboardMarkup,
    KeyboardButton,
    Message,
    ReplyKeyboardMarkup,
)

import prompts

log = logging.getLogger("profile-bot")

MODEL = os.getenv("CLAUDE_MODEL", "claude-sonnet-5-5")
TELEGRAM_LIMIT = 4000  # у Telegram лимит 4096 символов на сообщение


class Survey(StatesGroup):
    answering = State()   # ждём ответ на вопрос
    choosing = State()    # ждём выбор варианта или свой текст
    screenshot = State()  # ждём скриншот профиля


# ---------------------------------------------------------------- AI ---------

def _history_text(answers: dict) -> str:
    lines = []
    for q in prompts.QUESTIONS:
        if q["key"] in answers:
            lines.append(f"- {q['label']}: {answers[q['key']]}")
    return "\n".join(lines) if lines else "(пока нет)"


def _parse_options(raw: str) -> tuple[str, list[str]]:
    """Достаёт JSON с вариантами из ответа модели."""
    match = re.search(r"\{.*\}", raw, re.S)
    if not match:
        return "", []
    try:
        data = json.loads(match.group(0))
    except json.JSONDecodeError:
        return "", []
    options = [str(o).strip() for o in data.get("options", []) if str(o).strip()]
    return str(data.get("question", "")).strip(), options[:4]


class ClaudeAI:
    def __init__(self, api_key: str, model: str = MODEL):
        from anthropic import AsyncAnthropic

        self.client = AsyncAnthropic(api_key=api_key)
        self.model = model
        self.thinking_off = True

    async def _ask(self, system: str, content, max_tokens: int, attempts: int = 2) -> str:
        """Запрос к Claude. Пустой ответ повторяем; если снова пусто — ошибка в логах."""
        for attempt in range(1, attempts + 1):
            params = dict(
                model=self.model,
                max_tokens=max_tokens,
                system=system,
                messages=[{"role": "user", "content": content}],
            )
            if self.thinking_off:
                # Без «размышлений»: иначе модель может потратить весь лимит
                # на внутренние рассуждения и не написать ответ.
                params["thinking"] = {"type": "disabled"}
            try:
                resp = await self.client.messages.create(**params)
            except Exception as e:
                if self.thinking_off and "thinking" in str(e).lower():
                    log.warning("Модель не принимает thinking=disabled, пробую без него")
                    self.thinking_off = False
                    params.pop("thinking")
                    resp = await self.client.messages.create(**params)
                else:
                    raise
            text = "".join(
                getattr(b, "text", "") for b in resp.content if getattr(b, "type", "") == "text"
            ).strip()
            if text:
                return text
            log.warning(
                "Пустой ответ Claude (попытка %s): stop_reason=%s, блоки=%s",
                attempt, resp.stop_reason, [getattr(b, "type", "?") for b in resp.content],
            )
            max_tokens *= 2  # частая причина — не хватило длины ответа
        raise RuntimeError(f"Claude вернул пустой ответ (stop_reason={resp.stop_reason})")

    async def options(self, question: dict, answer: str, answers: dict) -> tuple[str, list[str]]:
        content = (
            f"Прошлые ответы клиента:\n{_history_text(answers)}\n\n"
            f"Текущий вопрос анкеты: {question['text']}\n\n"
            f"Ответ клиента: {answer}\n\n"
            f"Что уточнить вариантами: {question['focus']}"
        )
        raw = await self._ask(prompts.OPTIONS_SYSTEM, content, 4000)
        return _parse_options(raw)

    async def audit(self, answers: dict, image: bytes | None, media_type: str = "image/jpeg") -> str:
        text = f"Анкета клиента:\n{_history_text(answers)}"
        content: list = []
        if image:
            content.append({
                "type": "image",
                "source": {
                    "type": "base64",
                    "media_type": media_type,
                    "data": base64.b64encode(image).decode(),
                },
            })
            text += "\n\nНа скриншоте — текущий профиль клиента. Сделай разбор."
        else:
            text += "\n\n" + prompts.AUDIT_NO_SCREENSHOT_NOTE
        content.append({"type": "text", "text": text})
        return await self._ask(prompts.AUDIT_SYSTEM, content, 16000)


# ------------------------------------------------------------ helpers --------

def split_message(text: str, limit: int = TELEGRAM_LIMIT) -> list[str]:
    """Режет длинный текст на части по абзацам, чтобы влезть в лимит Telegram."""
    parts, current = [], ""
    for para in text.split("\n"):
        while len(para) > limit:  # очень длинная строка
            parts.append(para[:limit])
            para = para[limit:]
        if len(current) + len(para) + 1 > limit:
            parts.append(current)
            current = para
        else:
            current = f"{current}\n{para}" if current else para
    if current.strip():
        parts.append(current)
    return parts


def options_keyboard(options: list[str]) -> InlineKeyboardMarkup:
    row = [InlineKeyboardButton(text=str(i + 1), callback_data=f"opt:{i}") for i in range(len(options))]
    return InlineKeyboardMarkup(inline_keyboard=[row])


MENU_KB = ReplyKeyboardMarkup(
    keyboard=[[KeyboardButton(text=prompts.NEW_AUDIT_BUTTON)]],
    resize_keyboard=True,
)

RESTART_KB = InlineKeyboardMarkup(inline_keyboard=[[
    InlineKeyboardButton(text=prompts.NEW_AUDIT_BUTTON, callback_data="restart")
]])

NO_PROFILE_KB = InlineKeyboardMarkup(inline_keyboard=[[
    InlineKeyboardButton(text="Профиля пока нет — собрать с нуля", callback_data="noprofile")
]])


# ------------------------------------------------------------ handlers -------

def build_router(ai) -> Router:
    router = Router()

    async def ask_question(message: Message, state: FSMContext, index: int):
        await state.update_data(q=index)
        await state.set_state(Survey.answering)
        await message.answer(prompts.QUESTIONS[index]["text"])

    async def fix_answer(message: Message, state: FSMContext, answer: str):
        data = await state.get_data()
        q = prompts.QUESTIONS[data["q"]]
        answers = dict(data.get("answers", {}))
        answers[q["key"]] = answer
        await state.update_data(answers=answers, options=[])
        await message.answer(prompts.FIXED.format(answer=answer))
        next_index = data["q"] + 1
        if next_index < len(prompts.QUESTIONS):
            await ask_question(message, state, next_index)
        else:
            await state.set_state(Survey.screenshot)
            await message.answer(prompts.ASK_SCREENSHOT, reply_markup=NO_PROFILE_KB)

    async def run_audit(message: Message, state: FSMContext, image: bytes | None, media_type: str):
        data = await state.get_data()
        await message.answer(prompts.THINKING)
        try:
            result = await ai.audit(data.get("answers", {}), image, media_type)
        except Exception:
            log.exception("audit failed")
            await message.answer(prompts.ERROR, reply_markup=RESTART_KB)
            return
        parts = split_message(result)
        if not parts:
            await message.answer(prompts.ERROR, reply_markup=RESTART_KB)
            return
        for part in parts:
            await message.answer(part)
        await message.answer(prompts.AFTER_AUDIT, reply_markup=RESTART_KB)

    @router.message(CommandStart())
    @router.message(F.text == prompts.NEW_AUDIT_BUTTON)
    async def start(message: Message, state: FSMContext):
        await state.clear()
        await state.update_data(answers={})
        await message.answer(prompts.WELCOME, reply_markup=MENU_KB)
        await ask_question(message, state, 0)

    @router.callback_query(F.data == "restart")
    async def restart_button(call: CallbackQuery, state: FSMContext):
        await call.answer()
        await call.message.edit_reply_markup(reply_markup=None)
        await start(call.message, state)

    @router.message(Survey.answering, F.text)
    async def on_answer(message: Message, state: FSMContext):
        data = await state.get_data()
        q = prompts.QUESTIONS[data["q"]]
        answer = message.text.strip()
        try:
            question, options = await ai.options(q, answer, data.get("answers", {}))
        except Exception:
            log.exception("options failed")
            question, options = "", []
        if not options:  # AI недоступен или уточнять нечего — фиксируем как есть
            await fix_answer(message, state, answer)
            return
        await state.update_data(options=options, raw=answer)
        await state.set_state(Survey.choosing)
        lines = [question] if question else []
        lines += [f"{i + 1}. {opt}" for i, opt in enumerate(options)]
        lines += ["", prompts.OPTIONS_HINT]
        await message.answer("\n".join(lines), reply_markup=options_keyboard(options))

    @router.callback_query(Survey.choosing, F.data.startswith("opt:"))
    async def on_option_button(call: CallbackQuery, state: FSMContext):
        data = await state.get_data()
        index = int(call.data.split(":")[1])
        options = data.get("options", [])
        await call.answer()
        if index < len(options):
            await call.message.edit_reply_markup(reply_markup=None)
            await fix_answer(call.message, state, options[index])

    @router.message(Survey.choosing, F.text)
    async def on_option_text(message: Message, state: FSMContext):
        data = await state.get_data()
        options = data.get("options", [])
        text = message.text.strip()
        if text.isdigit() and 1 <= int(text) <= len(options):
            await fix_answer(message, state, options[int(text) - 1])
        else:  # человек написал свой вариант
            await fix_answer(message, state, text)

    @router.message(Survey.screenshot, F.photo)
    async def on_photo(message: Message, state: FSMContext):
        file = await message.bot.get_file(message.photo[-1].file_id)
        buf = await message.bot.download_file(file.file_path)
        await run_audit(message, state, buf.read(), "image/jpeg")

    @router.message(Survey.screenshot, F.document)
    async def on_document(message: Message, state: FSMContext):
        mime = message.document.mime_type or ""
        if mime not in ("image/jpeg", "image/png", "image/webp"):
            await message.answer("Пришли, пожалуйста, скриншот картинкой (JPG или PNG).")
            return
        file = await message.bot.get_file(message.document.file_id)
        buf = await message.bot.download_file(file.file_path)
        await run_audit(message, state, buf.read(), mime)

    @router.callback_query(Survey.screenshot, F.data == "noprofile")
    async def on_no_profile(call: CallbackQuery, state: FSMContext):
        await call.answer()
        await call.message.edit_reply_markup(reply_markup=None)
        await run_audit(call.message, state, None, "")

    @router.message(Survey.screenshot)
    async def on_screenshot_other(message: Message):
        await message.answer(
            "Жду скриншот профиля картинкой 📸 Или нажми кнопку, если профиля пока нет.",
            reply_markup=NO_PROFILE_KB,
        )

    @router.message()
    async def fallback(message: Message):
        await message.answer("Чтобы начать упаковку профиля, нажми /start")

    return router


async def main():
    logging.basicConfig(level=logging.INFO)
    token = os.environ["TELEGRAM_BOT_TOKEN"]
    ai = ClaudeAI(api_key=os.environ["ANTHROPIC_API_KEY"])
    bot = Bot(token)
    dp = Dispatcher(storage=MemoryStorage())
    dp.include_router(build_router(ai))
    await dp.start_polling(bot)


if __name__ == "__main__":
    asyncio.run(main())
