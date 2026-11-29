"""
DiscordWebhookClient (detailed design Figure 8): the only class that sends notifications, and only to a Discord
webhook over HTTPS (FR-11.1, NFR-02, C-03).
"""

import discord


class DiscordWebhookClient:
    def __init__(self, webhook_url: str):
        """Raises ValueError (from discord.py) if webhook_url isn't a Discord webhook URL."""
        self.webhook = discord.SyncWebhook.from_url(webhook_url)
        # why the last send_test_message() failed, for the console to show
        self.last_error = ""

    def post(self, message):
        """Post a DiscordMessage. Raises if Discord can't be reached or rejects it, so RetryQueue retries (FR-11.2)."""
        if message.file is not None:
            self.webhook.send(embed=message.embed, file=message.file)
        else:
            self.webhook.send(embed=message.embed)

    def send_test_message(self) -> bool:
        """Post a short test message (Configure Search Session step 7). False, with last_error set, if it fails."""
        try:
            self.webhook.send(embed=discord.Embed(
                title="RAVEN test alert",
                description="The operator console can post to this channel.",
                color=discord.Color.blue(),
            ))
        except Exception as error:
            self.last_error = str(error) or type(error).__name__
            return False
        self.last_error = ""
        return True
