"""Bots Telegram et Discord.

Ils posent des questions à l'agent et renvoient la réponse sourcée.
Ils n'ont **aucune commande d'approbation** : la validation d'un ticket
reste une action humaine dans l'interface Streamlit.
"""

from __future__ import annotations

import asyncio
import os
import sys

from maindoc.agent import ask
from maindoc.security import SecurityError, validate_question


async def answer_text(text: str) -> str:
    try:
        validate_question(text)
    except SecurityError as error:
        return f"Question refusée : {error}"

    try:
        reply, calls = await asyncio.to_thread(ask, text)
    except Exception as error:
        return f"Erreur : {error}"

    tools = ", ".join(f"`{call.name}`" for call in calls) or "aucun"
    return f"{reply}\n\nOutils utilisés : {tools}"


def run_telegram() -> None:
    from telegram import Update
    from telegram.ext import (
        ApplicationBuilder,
        CommandHandler,
        ContextTypes,
        MessageHandler,
        filters,
    )

    async def start(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        await update.message.reply_text(
            "MaintiDoc : posez une question sur le document ou l'historique "
            "des interventions. Les tickets sont validés dans l'interface web."
        )

    async def on_message(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        await update.message.reply_text(await answer_text(update.message.text))

    application = ApplicationBuilder().token(os.environ["TELEGRAM_TOKEN"]).build()
    application.add_handler(CommandHandler("start", start))
    application.add_handler(
        MessageHandler(filters.TEXT & ~filters.COMMAND, on_message)
    )
    application.run_polling()


def run_discord() -> None:
    import discord

    class Bot(discord.Client):
        async def on_ready(self) -> None:
            print(f"Discord connecté : {self.user}", flush=True)

        async def on_message(self, message: discord.Message) -> None:
            if message.author == self.user or message.content.startswith("!"):
                return
            await message.channel.send(await answer_text(message.content))

    intents = discord.Intents.default()
    intents.message_content = True
    Bot(intents=intents).run(os.environ["DISCORD_TOKEN"])


def main() -> None:
    choice = sys.argv[1] if len(sys.argv) > 1 else "auto"

    if choice in {"telegram", "auto"} and os.getenv("TELEGRAM_TOKEN"):
        run_telegram()
        return
    if choice in {"discord", "auto"} and os.getenv("DISCORD_TOKEN"):
        run_discord()
        return

    print(
        "Aucun jeton disponible. Définissez TELEGRAM_TOKEN ou DISCORD_TOKEN, "
        "puis lancez : python bots.py telegram | python bots.py discord"
    )


if __name__ == "__main__":
    main()
